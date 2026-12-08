"""Re-entry, cancellation and viewer races across local startup preparation."""
import asyncio
from contextlib import asynccontextmanager
import json
import sqlite3
import threading

import pytest

from tests.gateway.test_local_session_orphan_end import _attach, _create, _owner
from tests.waiting import DEFAULT_TIMEOUT, async_wait_until
from tests.fixtures.storage_seed import seed_session, seed_messages


def _pause_prepared(monkeypatch):
    from gateway import session_local_startup as startup
    entered, release = threading.Event(), threading.Event()
    original = startup._prepare

    def prepare(*args):
        result = original(*args)
        entered.set()
        assert release.wait(10), 'test did not release preparation'
        return result

    monkeypatch.setattr(startup, '_prepare', prepare)
    return entered, release


@pytest.mark.asyncio
@pytest.mark.parametrize('race', ['attach', 'close', 'retire', 'adapter', 'route', 'activity'])
async def test_suspended_prepare_rechecks_live_state(tmp_path, monkeypatch, race):
    from gateway.config import Platform
    from gateway.session_local_startup import recover_local_sessions_async
    from gateway.session_viewer_close import _PendingClose, _persist_close
    from gateway.session_runtime_workers import mutation_tasks

    from datetime import timedelta
    authority, _ = await _owner(tmp_path, monkeypatch)
    sid = _create(authority).session_id
    other = _create(authority, 'unrelated orphan').session_id
    route = authority.sessions[sid].route
    original_live = authority.sessions[sid]
    close = _PendingClose('cli_close')
    _persist_close(authority, sid, close.record)
    # Recover an unrestored receipt; an attaching client is allowed to create the adapter.
    authority.sessions.clear()
    authority.runner.adapters.pop(Platform.LOCAL)
    entered, release = _pause_prepared(monkeypatch)
    scheduled = []
    monkeypatch.setattr(authority, '_schedule', lambda ref: scheduled.append(ref.session_id))
    task = asyncio.create_task(recover_local_sessions_async(authority, schedule=True))
    viewer = None
    try:
        await async_wait_until(entered.is_set)
        newer = _PendingClose('new_session')

        async def attach():
            nonlocal viewer
            viewer, _ = await _attach(authority, sid)

        def close_new():
            authority.pending_closes[sid] = newer
            _persist_close(authority, sid, newer.record)

        def replace_route():
            seed_session(authority.persistence, 'foreign', source='cli')
            seed_messages(authority.persistence, 'foreign', {'role': 'user', 'content': 'not a stray'})
            authority.runner.session_store._entries[route].session_id = 'foreign'

        def activity():
            authority.runner.session_store._entries[route].yolo = True
            authority.runner.session_store._entries[route].updated_at += timedelta(seconds=1)

        action = {
            'attach': attach, 'close': close_new, 'route': replace_route, 'activity': activity,
            'retire': lambda: setattr(authority, 'retiring', True),
            'adapter': lambda: authority.runner.adapters.__setitem__(Platform.LOCAL, object()),
        }[race]()
        if asyncio.iscoroutine(action):
            await action
        release.set()
        await asyncio.wait_for(task, 10)
        await asyncio.gather(*mutation_tasks(authority))
        if race == 'attach':
            assert authority.sessions[sid].subscribers
            assert other in authority.sessions and other in authority.orphan_closes
            assert authority.persistence.runtime.viewer_close(sid) is None
            assert sid not in authority.pending_closes and sid not in authority.orphan_closes
        elif race == 'close':
            assert authority.pending_closes[sid] is newer
        elif race in ('retire', 'adapter', 'route'):
            assert sid not in authority.sessions and scheduled == []
        else:
            assert sid in authority.sessions
            assert authority.runner.session_store._entries[route].yolo is True
            assert authority.sessions[sid] is not original_live
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        for handle in authority.orphan_closes.values():
            handle.cancel()
        if viewer:
            await viewer.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('initial', [False, True])
async def test_cancelled_compression_preparation_retains_ownership_until_worker_finishes(tmp_path, monkeypatch, initial):
    from gateway.session_local_startup import recover_local_sessions_async
    from gateway.session_runtime_workers import mutation_tasks, join_authority_work
    from tests.gateway.test_local_receipt_untracked_compression import _compact_like_0_22_2
    from persistence.sqlite.authority import _local as lineage

    authority, _ = await _owner(tmp_path, monkeypatch)
    sid = _create(authority).session_id
    _compact_like_0_22_2(authority.persistence, sid, 'child')
    authority.sessions.clear()
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    original = lineage.adopt_untracked_compression

    def held(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        try:
            return original(*args, **kwargs)
        finally:
            finished.set()

    monkeypatch.setattr(lineage, 'adopt_untracked_compression', held)
    task = asyncio.create_task(recover_local_sessions_async(authority, initial=initial))
    try:
        await async_wait_until(entered.is_set)
        task.cancel()
        await asyncio.sleep(0)
        if initial:
            assert not task.done()
            task.cancel()  # repeated cancellation must not free the unpublished owner's DB
            for _ in range(4):
                await asyncio.sleep(0)
            assert not task.done()
        else:
            with pytest.raises(asyncio.CancelledError):
                await task
            assert mutation_tasks(authority)
            with pytest.raises(TimeoutError, match='ownership retained'):
                await join_authority_work(authority, timeout=0)
        release.set()
        await async_wait_until(finished.is_set)
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.gather(*mutation_tasks(authority))
        assert task.cancelled()
        assert authority.persistence.bindings.receipt(sid).current_target == 'child'
        assert sid not in authority.sessions
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.gather(*mutation_tasks(authority))


@pytest.mark.asyncio
async def test_compression_committed_between_adoption_scan_and_prepare_is_caught_up(tmp_path, monkeypatch):
    from gateway import session_local_startup as startup
    from tests.gateway.test_local_receipt_untracked_compression import _compact_like_0_22_2

    authority, _ = await _owner(tmp_path, monkeypatch)
    sid = _create(authority).session_id
    original, calls = startup._prepare, []

    def intervening(*args):
        if not calls:
            _compact_like_0_22_2(authority.persistence, sid, 'late-child')
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(startup, '_prepare', intervening)
    await startup.recover_local_sessions_async(authority)
    assert sid in authority.sessions
    assert authority.persistence.bindings.receipt(sid).current_target == 'late-child'


@pytest.mark.asyncio
async def test_reattach_then_live_handoff_does_not_resurrect_prepared_close(tmp_path, monkeypatch):
    from gateway.session_local_startup import recover_local_sessions_async
    from gateway.session_viewer_close import _PendingClose, _persist_close
    authority, _ = await _owner(tmp_path, monkeypatch)
    sid = _create(authority).session_id
    _persist_close(authority, sid, _PendingClose('cli_close').record)
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)
    entered, release = _pause_prepared(monkeypatch)
    task = asyncio.create_task(recover_local_sessions_async(authority, schedule=True))
    try:
        await async_wait_until(entered.is_set)
        viewer, resumed = await _attach(authority, sid)
        reply = await viewer.dispatch({'id': 2, 'method': 'session.detach', 'params': {
            'session_id': sid, 'subscription_id': resumed['subscription_id']}})
        assert 'result' in reply
        assert not authority.sessions[sid].subscribers
        assert authority.persistence.runtime.viewer_close(sid) is None
        release.set()
        await task
        assert sid not in authority.pending_closes
        assert sid not in authority.orphan_closes
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        for handle in authority.orphan_closes.values():
            handle.cancel()


@pytest.mark.asyncio
async def test_async_startup_rearms_persisted_close_on_a_legacy_adopted_session(tmp_path, monkeypatch):
    from gateway.session_local_startup import recover_local_sessions_async

    from tests.gateway.test_viewer_close_lifecycle import _call, _open, _owner as native_owner, _restarted_owner

    db, authority, _ = await native_owner(tmp_path, monkeypatch)
    viewer, subscription = await _open(db, authority, tmp_path)
    row, _ = db.admissions.admit(epoch=authority.epoch, principal_id='native', session_id='chat',
                              request_id='r1', payload={'text': 'mid-turn'})
    await _call(viewer, 'session.detach', session_id='chat', subscription_id=subscription, end_reason='cli_close')
    db.admissions.cancel(epoch=authority.epoch, admission_id=row.admission_id)
    db2, restarted, calls = await _restarted_owner(tmp_path, monkeypatch, db)
    await recover_local_sessions_async(restarted, schedule=True)
    await async_wait_until(lambda: len(calls) == 2, timeout=3)
    assert db2.sessions.get('chat').end_reason == 'cli_close'


@pytest.mark.asyncio
async def test_refused_publication_reprepares_with_paced_backoff_and_one_warning(tmp_path, monkeypatch, caplog):
    import logging
    from types import SimpleNamespace

    from gateway import session_local_startup as startup
    authority, _ = await _owner(tmp_path, monkeypatch)
    sid = _create(authority).session_id
    authority.sessions.clear()
    real_publish, refusals, slept = startup._publish, [], []

    def churn(*args):
        if len(refusals) < 6:  # routes keep moving under the preparation
            refusals.append(True)
            return False
        return real_publish(*args)

    async def sleep(delay):
        slept.append(delay)

    monkeypatch.setattr(startup, '_publish', churn)
    monkeypatch.setattr(startup, 'asyncio', SimpleNamespace(
        **{name: getattr(asyncio, name) for name in dir(asyncio) if not name.startswith('_') and name != 'sleep'},
        sleep=sleep))
    with caplog.at_level(logging.WARNING, logger=startup.__name__):
        await startup.recover_local_sessions_async(authority)
    assert sid in authority.sessions, 'recovery gave up instead of retrying'
    # First retry is immediate; later ones back off and the last delay repeats.
    assert slept == [0.5, 2, 5, 5, 5]
    warnings = [r for r in caplog.records if 're-prepared' in r.getMessage()]
    assert len(warnings) == 1, warnings



@asynccontextmanager
async def _pending_marker(store, route, database, monkeypatch):
    """Hold the temporary database writer until the loop has attempted its competing operation."""
    loop = asyncio.get_running_loop()
    locked, saving, attempted = asyncio.Event(), asyncio.Event(), asyncio.Event()
    release = threading.Event()
    gate = store._candidate_gate
    routing = store._routing_persistence.routing
    upsert = routing.upsert_routing_entry
    entry = store._entries[route]

    def writer():
        with sqlite3.connect(database.as_uri() + '?mode=rw', uri=True) as conn:
            conn.execute('BEGIN IMMEDIATE')
            loop.call_soon_threadsafe(locked.set)
            # The suite's hang deadline releases the database even when a regression stalls the loop.
            progressed = release.wait(DEFAULT_TIMEOUT)
            conn.rollback()
            return progressed

    def saving_marker(*args, **kwargs):
        loop.call_soon_threadsafe(saving.set)
        return upsert(*args, **kwargs)

    class ObservedGate:
        def acquire(self, *args, **kwargs):
            loop.call_soon_threadsafe(attempted.set)
            return gate.acquire(*args, **kwargs)

        def release(self):
            gate.release()

        def __enter__(self):
            self.acquire()
            return self

        def __exit__(self, *exc):
            self.release()

    monkeypatch.setattr(routing, 'upsert_routing_entry', saving_marker)
    blocker = asyncio.create_task(asyncio.to_thread(writer))
    marker = None
    try:
        await asyncio.wait_for(locked.wait(), DEFAULT_TIMEOUT)
        marker = asyncio.create_task(asyncio.to_thread(store.mark_turn_active, route))
        await asyncio.wait_for(saving.wait(), DEFAULT_TIMEOUT)
        # The writer has already acquired its gate and is inside the single-row upsert.
        monkeypatch.setattr(store, '_candidate_write_lock', ObservedGate())
        yield attempted
    finally:
        release.set()
        progressed = await blocker
        token = await marker if marker is not None else None
    assert progressed, 'owner loop stalled until the database watchdog fired'
    assert token and store._entries[route] is entry and entry.active_turn_token == token
    rows = routing.load_routing_entries(routing_scope=store._routing_scope())
    assert json.loads(rows[route])['active_turn_token'] == token


@pytest.mark.asyncio
async def test_startup_preserves_in_flight_turn_marker(tmp_path, monkeypatch):
    from gateway import session_local_startup as startup
    authority, _ = await _owner(tmp_path, monkeypatch)
    ref = _create(authority)
    store = authority.runner.session_store
    route = authority.sessions.pop(ref.session_id).route
    entry = store._entries[route]
    bundle = await asyncio.to_thread(startup._prepare, authority, False)
    async with _pending_marker(store, route, tmp_path / 'state.db', monkeypatch):
        assert not startup._publish(authority, bundle, {}, startup._adapter(authority), {}, {}, False)
    await startup.recover_local_sessions_async(authority)
    assert ref.session_id in authority.sessions
    assert store._entries[route] is entry and entry.active_turn_token


@pytest.mark.asyncio
@pytest.mark.parametrize('operation', ['retire', 'api', 'transcript'])
async def test_candidate_wait_leaves_owner_loop_responsive(tmp_path, monkeypatch, operation):
    from gateway import session_local_recovery as recovery
    from gateway.session_api import bind_api_session
    from gateway.session_mutations import retire_live_sessions
    from tests.gateway.test_local_session_orphan_end import _viewer

    authority, _ = await _owner(tmp_path, monkeypatch)
    store = authority.runner.session_store
    marker = _create(authority)
    route = authority.sessions[marker.session_id].route
    reader_threads = {}

    def observe(read):
        def checked(*args, **kwargs):
            reader_threads[read.__name__] = threading.get_ident()
            return read(*args, **kwargs)
        return checked

    if operation == 'api':
        ref = bind_api_session(authority, 'api-candidate-test')
        del authority.sessions[ref.session_id]
        work = authority.authorize_async(_viewer(authority).actor, ref, 'session:read')
    else:
        ref = _create(authority, 'unrelated session')
        if operation == 'retire':
            work = retire_live_sessions(authority, [ref.session_id])
        else:
            store._entries[authority.sessions[ref.session_id].route].session_id = 'empty-replacement'
            for read in (recovery.prepare_local_session, recovery._stray_route_target):
                monkeypatch.setattr(recovery, read.__name__, observe(read))
            work = recovery.transcript_target_async(authority, ref)

    async with _pending_marker(store, route, tmp_path / 'state.db', monkeypatch) as attempted:
        task = asyncio.create_task(work)
        await asyncio.wait_for(attempted.wait(), DEFAULT_TIMEOUT)
        assert not task.done()
    result = await task
    if operation == 'retire':
        assert ref.session_id not in authority.sessions
    elif operation == 'api':
        assert ref.session_id in authority.sessions
    else:
        assert result == ref.session_id
        assert set(reader_threads) == {'prepare_local_session', '_stray_route_target'}
        assert threading.get_ident() not in reader_threads.values()


@pytest.mark.asyncio
async def test_attach_rechecks_route_after_history_read(tmp_path, monkeypatch):
    from gateway import session_local_recovery as recovery
    from persistence.core.errors import AuthorityRefusal
    from tests.gateway.test_local_session_orphan_end import _viewer

    authority, _ = await _owner(tmp_path, monkeypatch)
    ref = _create(authority)
    store = authority.runner.session_store
    live = authority.sessions[ref.session_id]
    foreign = 'foreign-with-history'
    seed_session(authority.persistence, foreign, source='cli')
    seed_messages(authority.persistence, foreign, {'role': 'user', 'content': 'foreign'})
    read = recovery.display_rows

    def read_then_switch(*args):
        rows = read(*args)
        with store._candidate_gate, store._lock:
            store._entries[live.route].session_id = foreign
        return rows

    monkeypatch.setattr(recovery, 'display_rows', read_then_switch)
    with pytest.raises(AuthorityRefusal, match='admission_conflict'):
        await authority.attach(_viewer(authority).actor, ref)
    assert not live.subscribers
    assert store._entries[live.route].session_id == foreign
