"""Committed queued turns must not run during a separate external drain."""
import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import GatewayConfig
from gateway.run import GatewayRunner
from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_authorities import SessionAuthorities
from gateway.session_contract import Principal, SessionRef, Submission
from hermes_state import SessionDB
from hermes_state_runtime import begin_runtime_epoch, list_session_admissions


@pytest.mark.asyncio
@pytest.mark.parametrize('retire_or_replace', ['retire', 'replace'])
async def test_drain_release_does_not_wake_retired_or_replaced_authority(tmp_path, monkeypatch, retire_or_replace):
    from gateway import session_authority, session_finite
    from hermes_state_runtime import RuntimeStoreError

    home = tmp_path / 'profile'
    home.mkdir()
    db = SessionDB(db_path=home / 'state.db')
    db.create_session('s', source='test')
    runner = GatewayRunner(GatewayConfig())
    runner._running = True
    monkeypatch.setattr(runner, '_update_runtime_status', lambda *args: None)
    registry = SessionAuthorities(tmp_path)
    runner.session_authorities = registry
    registry.add(tmp_path, None)
    authority = SessionAuthority(runner, profile_id=str(home), instance_id='owner', db=db,
                                 epoch=begin_runtime_epoch(db, instance_id='owner'))
    registry.add(home, authority)
    authority.sessions['s'] = LiveSession(SimpleNamespace(platform=None, user_id='human'), 'route')
    ref = SessionRef(str(home), 's')
    actor = Principal('human', str(home), frozenset({'session:submit'}), 'cli')
    entered, proceed, refused, finish = (threading.Event() for _ in range(4))
    original = session_authority.claim_session_input
    executions = []

    def blocked_claim(*args, **kwargs):
        entered.set()
        assert proceed.wait(10)
        try:
            return original(*args, **kwargs)
        except RuntimeStoreError:
            refused.set()
            assert finish.wait(10)
            raise

    async def execute(_authority, _ref, row):
        executions.append(row['request_id'])
        return 'done'

    monkeypatch.setattr(session_authority, 'claim_session_input', blocked_claim)
    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)
    try:
        await authority.submit(actor, Submission('retirement-race', ref, {'text': 'one'}, 'queue'))
        assert await asyncio.to_thread(entered.wait, 10)
        runner._enter_external_drain()
        proceed.set()
        assert await asyncio.to_thread(refused.wait, 10)
        runner._exit_external_drain()
        old_task = authority.sessions['s'].task
        if retire_or_replace == 'retire':
            authority.retiring = True
        else:
            assert registry.remove(home) is authority
            registry.add(home, object())
        finish.set()
        await asyncio.wait_for(old_task, 10)
        await asyncio.sleep(0)
        assert authority.sessions['s'].task is old_task
        assert executions == []
        assert list_session_admissions(db, session_id='s', pending_only=False)[0]['status'] == 'queued'
    finally:
        proceed.set()
        finish.set()
        task = authority.sessions['s'].task
        if task and not task.done():
            await task
        db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('external_released_first', [False, True])
async def test_actual_restart_abort_respects_external_drain_and_resumes_queue(tmp_path, monkeypatch,
                                                                              external_released_first):
    from gateway import session_finite
    from tests.waiting import async_wait_until

    db = SessionDB(db_path=tmp_path / 'state.db')
    db.create_session('s', source='test')
    runner = GatewayRunner(GatewayConfig())
    runner._running = True
    runner.session_runtime_descriptor = {}
    runner._restart_after_turn_timeout = 0
    runner._running_agents['agent:main:telegram:dm:1'] = MagicMock()
    runner.stop = AsyncMock()
    monkeypatch.setattr(runner, '_update_runtime_status', lambda *args: None)
    authority = SessionAuthority(runner, profile_id='owned', instance_id='owner', db=db,
                                 epoch=begin_runtime_epoch(db, instance_id='owner'))
    runner.session_authority = authority
    authority.sessions['s'] = LiveSession(SimpleNamespace(platform=None, user_id='human'), 'route')
    ref = SessionRef('owned', 's')
    actor = Principal('human', 'owned', frozenset({'session:submit'}), 'cli')
    executed = []
    entered, release = asyncio.Event(), asyncio.Event()
    original_wait = runner._await_active_work_before_restart

    async def wait_with_barrier():
        entered.set()
        await release.wait()
        return await original_wait()

    async def execute(_authority, _ref, row):
        executed.append(row['request_id'])
        return 'done'

    monkeypatch.setattr(runner, '_await_active_work_before_restart', wait_with_barrier)
    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)
    try:
        assert runner.request_restart(preserve_active=True)
        await asyncio.wait_for(entered.wait(), 5)
        await authority.submit(actor, Submission('parked-actual', ref, {'text': 'one'}, 'queue'),
                               queue_while_restarting=True)
        await asyncio.wait_for(authority.sessions['s'].task, 5)
        runner._enter_external_drain()
        if external_released_first:
            runner._exit_external_drain()
            assert executed == []
        release.set()
        await asyncio.wait_for(runner._restart_task, 5)
        runner.stop.assert_not_awaited()
        assert not runner._draining
        if not external_released_first:
            assert runner._external_drain_active and executed == []
            assert list_session_admissions(db, session_id='s', pending_only=False)[0]['status'] == 'queued'
            runner._exit_external_drain()
        await async_wait_until(lambda: executed == ['parked-actual'], timeout=5, what='queued turn to resume')
        await asyncio.wait_for(authority.sessions['s'].task, 5)
        assert list_session_admissions(db, session_id='s', pending_only=False)[0]['status'] == 'terminal'
    finally:
        release.set()
        task = authority.sessions['s'].task
        if task and not task.done():
            await task
        db.close()


@pytest.mark.asyncio
async def test_restart_abort_keeps_external_drain_fenced_and_release_resumes(tmp_path, monkeypatch):
    from gateway import session_finite

    db = SessionDB(db_path=tmp_path / 'state.db')
    db.create_session('s', source='test')
    epoch = begin_runtime_epoch(db, instance_id='owner')
    runner = GatewayRunner(GatewayConfig())
    runner._running = True
    runner._draining = True
    runner.session_runtime_descriptor = {'drain_reason': 'restart_wait'}
    monkeypatch.setattr(runner, '_update_runtime_status', lambda *args: None)
    authority = SessionAuthority(runner, profile_id='owned', instance_id='owner', db=db, epoch=epoch)
    runner.session_authority = authority
    authority.sessions['s'] = LiveSession(SimpleNamespace(platform=None, user_id='human'), 'route')
    ref = SessionRef('owned', 's')
    actor = Principal('human', 'owned', frozenset({'session:submit', 'session:control'}), 'cli')
    executed = []

    async def execute(authority, ref, row):
        executed.append(row['request_id'])
        return 'done'

    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)
    try:
        await authority.submit(actor, Submission(request_id='parked', ref=ref, payload={'text': 'one'}, intent='queue'),
                               queue_while_restarting=True)
        await asyncio.wait_for(authority.sessions['s'].task, 5)
        assert list_session_admissions(db, session_id='s', pending_only=False)[0]['status'] == 'queued'
        runner._enter_external_drain()
        runner._draining = False  # failed restart rolls back while the external drain remains active
        authority._schedule(ref)  # a competing wake races that rollback
        await asyncio.wait_for(authority.sessions['s'].task, 5)
        assert executed == [], 'a committed turn ran while external drain remained active'
        runner._exit_external_drain()
        from tests.waiting import async_wait_until
        await async_wait_until(lambda: executed == ['parked'], timeout=5, what='parked turn to resume')
        await asyncio.wait_for(authority.sessions['s'].task, 5)
        assert list_session_admissions(db, session_id='s', pending_only=False)[0]['status'] == 'terminal'
    finally:
        task = authority.sessions['s'].task
        if task and not task.done():
            await task
        db.close()


@pytest.mark.asyncio
async def test_release_while_refused_claim_is_unwinding_reschedules(tmp_path, monkeypatch):
    from gateway import session_authority, session_finite
    from hermes_state_runtime import RuntimeStoreError
    from tests.waiting import async_wait_until

    db = SessionDB(db_path=tmp_path / 'state.db')
    db.create_session('s', source='test')
    runner = GatewayRunner(GatewayConfig())
    runner._running = True
    monkeypatch.setattr(runner, '_update_runtime_status', lambda *args: None)
    authority = SessionAuthority(runner, profile_id='owned', instance_id='owner', db=db,
                                 epoch=begin_runtime_epoch(db, instance_id='owner'))
    runner.session_authority = authority
    authority.sessions['s'] = LiveSession(SimpleNamespace(platform=None, user_id='human'), 'route')
    ref = SessionRef('owned', 's')
    actor = Principal('human', 'owned', frozenset({'session:submit'}), 'cli')
    entered, proceed, refused, finish = (threading.Event() for _ in range(4))
    claim = session_authority.claim_session_input
    executed = []

    def racing_claim(*args, **kwargs):
        if not entered.is_set():
            entered.set()
            assert proceed.wait(10)
            try:
                return claim(*args, **kwargs)
            except RuntimeStoreError:
                refused.set()
                assert finish.wait(10)
                raise
        return claim(*args, **kwargs)

    async def execute(authority, ref, row):
        executed.append(row['request_id'])
        return 'done'

    monkeypatch.setattr(session_authority, 'claim_session_input', racing_claim)
    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)
    try:
        await authority.submit(actor, Submission('race', ref, {'text': 'one'}, 'queue'))
        assert await asyncio.to_thread(entered.wait, 10)
        runner._enter_external_drain()
        proceed.set()
        assert await asyncio.to_thread(refused.wait, 10)
        runner._exit_external_drain()
        finish.set()
        await async_wait_until(lambda: executed == ['race'], timeout=10, what='refused claim to resume')
        await asyncio.wait_for(authority.sessions['s'].task, 10)
        assert list_session_admissions(db, session_id='s', pending_only=False)[0]['status'] == 'terminal'
    finally:
        proceed.set()
        finish.set()
        task = authority.sessions['s'].task
        if task and not task.done():
            await task
        db.close()
