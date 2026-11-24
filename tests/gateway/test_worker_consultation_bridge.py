"""Consultation requests use the authenticated worker owner and retain exact retries."""
import asyncio
import json
import subprocess
import sys
from types import SimpleNamespace

import psutil
import pytest

from gateway.session_contract import SessionRef
from gateway.session_worker import _claim, worker_request
from hermes_state import SessionDB
from hermes_state_runtime import RuntimeStoreError, begin_runtime_epoch, register_worker_execution


@pytest.mark.asyncio
async def test_logical_caller_survives_rotation_and_receipt_retry(tmp_path, monkeypatch):
    from gateway.session_worker_reservation import reserve_admission_worker
    from gateway.session_worker_consultation import admit_consultation_return
    from hermes_cli.process_identity import process_birth
    from hermes_state_runtime import admit_session_input, claim_session_input
    from tests.gateway.test_local_resume_compression_child import _compressed, _compress
    from agent.side_question import TerminalConsultationStore
    import os

    fixture = await _compressed(tmp_path, monkeypatch)
    authority = fixture.warm
    db = authority.db
    worker = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'], stdin=subprocess.PIPE)
    try:
        db.create_session('subject', source='cli')
        admitted = admit_session_input(db, epoch=authority.epoch, principal_id='owner',
                                       session_id=fixture.owner, request_id='rotation', payload={})
        claim_session_input(db, epoch=authority.epoch, session_id=fixture.owner)
        scope = reserve_admission_worker(authority, admission_id=admitted['admission_id'], process=worker,
                                        principal_id='owner', hello={'type': 'hello', 'pid': worker.pid,
                                        'birth': process_birth(psutil.Process(worker.pid)), 'ancestors': []})
        connection = SimpleNamespace(authority=authority, actor=SimpleNamespace(
            profile_id='fixture', subject=f'uid:{os.getuid()}', capabilities={'worker:adopt'}))
        ref = SessionRef('fixture', scope['session_id'])
        params = scope | {'sequence': 1, 'operation': 'consultation.admit',
                          'payload': {'request_id': 'rotation-q', 'subject_session_id': 'subject', 'question': 'question'}}
        scheduled = []
        monkeypatch.setattr('gateway.session_worker_consultation.schedule_consultations',
                            lambda _authority, caller: scheduled.append(caller))
        first = await worker_request(connection, ref, params, operation='persist')
        row = db._read_one('SELECT caller_id,destination FROM terminal_consultations WHERE request_id=?', ('rotation-q',))
        assert tuple(row) == (fixture.owner, fixture.owner)
        store = TerminalConsultationStore(db)
        store.put_result(fixture.owner, 'rotation-q', {'request_id': 'rotation-q', 'subject_session_id': 'subject', 'answer': 'answer'})
        assert store.pending_returns(fixture.owner)
        live = authority.sessions[fixture.owner]
        authority.runner.session_store._record_gateway_session_peer('child-2', live.route, live.source)
        assert db.try_acquire_compression_lock('child-2', 'fixture-worker')
        publication = scope | {'session_id': 'child-2', 'sequence': 2, 'operation': 'compression.publish',
            'payload': {'child_session_id': 'child-3', 'source': db.get_session('child-2')['source'],
                        'messages': [{'role': 'user', 'content': 'retained'}, {'role': 'assistant', 'content': 'history'}],
                        'model': None, 'model_config': None, 'system_prompt': None, 'cwd': None,
                        'profile_name': None, 'compression_lock_holder': 'fixture-worker',
                        'require_compression_lease': True, 'require_lease_refresh': False,
                        'lease_ttl_seconds': 300.0, 'watermark': None, 'watermark_ceiling': None}}
        published = await worker_request(connection, ref, publication, operation='persist')
        assert published['worker_assignment']['session_id'] == 'child-3'
        assert db._read_one('SELECT session_id FROM worker_executions WHERE execution_id=?', (scope['execution_id'],))[0] == 'child-3'
        assert await worker_request(connection, ref, publication, operation='persist') == published
        authority.runner.session_store._record_gateway_session_peer('child-3', live.route, live.source)
        assert db.try_acquire_compression_lock('child-3', 'fixture-worker')
        second = dict(publication, session_id='child-3', sequence=3,
                      payload={**publication['payload'], 'child_session_id': 'child-4',
                               'source': db.get_session('child-3')['source']})
        again = await worker_request(connection, ref, second, operation='persist')
        assert again['worker_assignment']['session_id'] == 'child-4'
        assert await worker_request(connection, ref, second, operation='persist') == again
        assert await worker_request(connection, ref, params, operation='persist') == first
        altered = dict(params, payload={**params['payload'], 'question': 'changed'})
        with pytest.raises(RuntimeStoreError, match='permission_denied'):
            await worker_request(connection, ref, altered, operation='persist')
        # A committed receipt cannot authorize a changed sequence, generation,
        # epoch, operation or physical origin after assignment moves.
        variants = [dict(params, sequence=4), dict(params, generation=params['generation'] + 1),
                    dict(params, epoch=params['epoch'] + 1),
                    dict(params, operation='compression.publish'),
                    dict(params, session_id='child-3')]
        for variant in variants:
            with pytest.raises(RuntimeStoreError):
                await worker_request(connection, ref, variant, operation='persist')
        assert db._read_one('SELECT COUNT(*) FROM terminal_consultations WHERE request_id=?', ('rotation-q',))[0] == 1
        forged = dict(scope, session_id='child-4', sequence=4, operation='consultation.admit',
                      payload={'request_id': 'foreign-q', 'subject_session_id': 'subject', 'question': 'foreign'})
        connection.actor.subject = 'uid:foreign'
        with pytest.raises(RuntimeStoreError, match='permission_denied'):
            await worker_request(connection, ref, forged, operation='persist')
        assert db._read_one('SELECT COUNT(*) FROM terminal_consultations WHERE request_id=?', ('foreign-q',))[0] == 0
        connection.actor.subject = f'uid:{os.getuid()}'
        item = store.pending_returns(fixture.owner)[0]
        assert await admit_consultation_return(authority, item) is False
        assert db._read_one('SELECT COUNT(*) FROM session_admissions WHERE target_session_id=? AND request_id LIKE ?',
                            (fixture.owner, 'consultation:%'))[0] == 1
        # Restore the logical owner from the rotated tip in a fresh authority.
        from tests.gateway.test_local_resume_compression_child import _cold, _resume
        cold = await _cold(fixture)
        resumed = await _resume(cold, 'owner', 'child-4')
        assert resumed.get('result', {}).get('session_id') == fixture.owner, resumed
        retained = TerminalConsultationStore(cold.db).pending_returns(fixture.owner)
        assert [entry['request_id'] for entry in retained] == ['rotation-q']
        assert retained[0]['destination'] == fixture.owner
    finally:
        worker.stdin.close()
        worker.wait(timeout=10)
        db.close()


def test_consultation_worker_admission_is_bound_and_idempotent(tmp_path, monkeypatch):
    from agent.side_question import TerminalConsultationConsumer
    import threading

    scanned = threading.Event()
    def consume(self, *, limit, after_rowid):
        assert self.caller_id == 'caller'
        scanned.set()
        return []
    monkeypatch.setattr(TerminalConsultationConsumer, 'consume', consume)
    db = SessionDB(tmp_path / 'state.db')
    worker = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'], stdin=subprocess.PIPE)
    try:
        db.create_session('caller', source='cli')
        db.create_session('subject', source='cli')
        epoch = begin_runtime_epoch(db, instance_id='owner')
        authority = SimpleNamespace(db=db, epoch=epoch, profile_id='profile', retiring=False, retired=False)
        actor = SimpleNamespace(profile_id='profile', subject='alice', capabilities={'worker:adopt'})
        connection = SimpleNamespace(authority=authority, actor=actor)
        ref = SessionRef('profile', 'caller')
        scope = dict(profile_id='profile', session_id='caller', execution_id='worker', generation=0,
                     pid=worker.pid, birth=psutil.Process(worker.pid).create_time(), secret='private-worker-secret')
        claim = _claim(connection, ref, scope)
        register_worker_execution(db, epoch=epoch, execution_id='worker', session_id='caller', generation=0,
                                  kind='compute', adoption_secret=claim)
        payload = {'request_id': 'q1', 'subject_session_id': 'subject', 'question': 'clarify'}
        params = scope | dict(epoch=epoch, sequence=1, operation='consultation.admit', payload=payload)
        expected = {'request_id': 'q1', 'status': 'retained_not_dispatched'}
        async def admit_and_scan():
            from tools import async_delegation_worker, kanban_tools
            from tools.registry import registry
            loop = asyncio.get_running_loop()
            class Store:
                scope = {'session_id': 'caller'}
                def _apply(self, operation, args):
                    request = params | {'operation': operation, 'payload': args}
                    return asyncio.run_coroutine_threadsafe(
                        worker_request(connection, ref, request, operation='persist'), loop).result(timeout=5)
            monkeypatch.setattr(async_delegation_worker, 'worker_ledger', lambda: SimpleNamespace(store=Store()))
            monkeypatch.setattr(kanban_tools, '_reject_delegated_child_mutation', lambda name: None)
            response = await asyncio.to_thread(registry.dispatch, 'kanban_consult', payload, session_id='caller')
            assert json.loads(response) == {'ok': True, **expected}
            assert await asyncio.to_thread(scanned.wait, 5)
            assert await worker_request(connection, ref, params, operation='persist') == expected
            await asyncio.gather(*(state['task'] for state in list(authority._consultation_scans.values())))
        asyncio.run(admit_and_scan())
        with db._read_ctx() as conn:
            rows = conn.execute('SELECT caller_id,request_id,subject_session_id,destination,question '
                                'FROM terminal_consultations').fetchall()
            assert [tuple(row) for row in rows] == [('caller', 'q1', 'subject', 'caller', 'clarify')]
        actor.subject = 'mallory'
        with pytest.raises(RuntimeStoreError, match='permission_denied'):
            asyncio.run(worker_request(connection, ref, params, operation='persist'))
    finally:
        worker.stdin.close()
        worker.wait(timeout=5)
        db.close()


def test_retirement_keeps_custody_until_cancelled_scan_thread_exits(tmp_path, monkeypatch):
    import threading
    import gateway.session_runtime_workers as workers
    from agent.side_question import TerminalConsultationConsumer
    from gateway.session_worker_consultation import schedule_consultations

    entered, release = threading.Event(), threading.Event()

    def consume(self, *, limit, after_rowid):
        entered.set()
        assert release.wait(10)
        return []

    monkeypatch.setattr(TerminalConsultationConsumer, 'consume', consume)
    monkeypatch.setattr(workers, 'stop_authority_work', lambda authority: None)
    monkeypatch.setattr(workers, 'physical_workers', lambda authority: ())
    monkeypatch.setattr(workers, 'executing_sessions', lambda authority: ())
    monkeypatch.setattr(workers, 'mutation_tasks', lambda authority: ())
    monkeypatch.setattr(workers, 'side_agents', lambda authority: ())
    db = SessionDB(tmp_path / 'state.db')
    authority = SimpleNamespace(db=db, epoch=1, retiring=False, retired=False)

    async def exercise():
        schedule_consultations(authority, 'caller')
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            authority.retiring = True
            task = authority._consultation_scans['caller']['task']
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            with pytest.raises(TimeoutError):
                await workers.join_authority_work(authority, 0)
        finally:
            release.set()
        await workers.join_authority_work(authority, 5)
        assert not authority._consultation_scans

    try:
        asyncio.run(exercise())
    finally:
        db.close()


def test_consumer_runs_in_owning_profile_scope(tmp_path, monkeypatch):
    import contextvars
    from contextlib import contextmanager
    from agent.side_question import TerminalConsultationConsumer
    from gateway.session_worker_consultation import schedule_consultations
    import gateway.session_authorities as authorities

    profile = contextvars.ContextVar('test_consultation_profile', default=None)
    seen = []

    @contextmanager
    def scope(authority, *, hydrate_secrets):
        assert hydrate_secrets is True
        token = profile.set(authority.profile_id)
        try:
            yield
        finally:
            profile.reset(token)

    monkeypatch.setattr(authorities, 'owner_scope', scope)
    monkeypatch.setattr(TerminalConsultationConsumer, 'consume',
                        lambda self, *, limit, after_rowid: seen.append(profile.get()) or [])
    db = SessionDB(tmp_path / 'state.db')
    authority = SimpleNamespace(db=db, epoch=1, profile_id='owner', retiring=False, retired=False)

    async def exercise():
        schedule_consultations(authority, 'caller')
        await authority._consultation_scans['caller']['task']

    try:
        asyncio.run(exercise())
        assert seen == ['owner']
        assert profile.get() is None
    finally:
        db.close()


@pytest.mark.asyncio
async def test_owner_startup_schedules_only_unattempted_requests(tmp_path, monkeypatch):
    from agent.side_question import TerminalConsultationStore
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    import hermes_state_runtime

    db = SessionDB(tmp_path / 'state.db')
    store = TerminalConsultationStore(db)
    store.put_request('pending', 'q1', 'subject', 'pending', 'question')
    store.put_request('uncertain', 'q2', 'subject', 'uncertain', 'question')
    assert store.claim_request('uncertain', 'q2', 'subject', execution_id='old')
    visited = []

    def no_inference(db, *, epoch, session_id, request_id):
        visited.append(request_id)
        raise RuntimeError('fixture stops before inference')

    monkeypatch.setattr(hermes_state_runtime, 'acquire_consultation_fence', no_inference)
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions'))
    runner.session_store._db = runner._session_db = db
    try:
        authority = await initialize_session_authority(runner, profile_id='default', instance_id='owner', db=db)
        tasks = [state['task'] for state in authority._consultation_scans.values()]
        await asyncio.gather(*tasks)
        assert visited == ['q1']
        assert store.uncertain_attempts('uncertain') == ['q2']
    finally:
        db.close()


@pytest.mark.asyncio
async def test_scheduled_consumers_bind_distinct_real_owner_scopes(tmp_path, monkeypatch):
    import contextvars
    from contextlib import contextmanager
    from agent.side_question import TerminalConsultationConsumer
    from gateway.session_worker_consultation import schedule_consultations
    import gateway.run

    current = contextvars.ContextVar('owner_home', default=None)
    seen = {}

    @contextmanager
    def runtime_scope(home, *, hydrate_secrets):
        assert hydrate_secrets is True
        token = current.set(home)
        try:
            yield
        finally:
            current.reset(token)

    def consume(self, *, limit, after_rowid):
        seen[self.caller_id] = current.get()
        return []

    monkeypatch.setattr(gateway.run, '_profile_runtime_scope', runtime_scope)
    monkeypatch.setattr(TerminalConsultationConsumer, 'consume', consume)
    homes = [tmp_path / 'first', tmp_path / 'second']
    for home in homes:
        home.mkdir()
    dbs = [SessionDB(home / 'state.db') for home in homes]
    runner = SimpleNamespace(config=SimpleNamespace(multiplex_profiles=True))
    authorities = [SimpleNamespace(db=db, epoch=1, profile_id=str(home), runner=runner,
                                   retiring=False, retired=False) for db, home in zip(dbs, homes)]
    try:
        for authority, caller in zip(authorities, ('one', 'two')):
            schedule_consultations(authority, caller)
        await asyncio.gather(*(a._consultation_scans[caller]['task']
                               for a, caller in zip(authorities, ('one', 'two'))))
        assert seen == {'one': homes[0], 'two': homes[1]}
        assert current.get() is None
    finally:
        for db in dbs:
            db.close()


@pytest.mark.asyncio
async def test_failed_first_page_does_not_starve_later_request(tmp_path, monkeypatch):
    from agent.side_question import TerminalConsultationStore
    from gateway.session_worker_consultation import schedule_consultations
    import hermes_state_runtime

    db = SessionDB(tmp_path / 'state.db')
    store = TerminalConsultationStore(db)
    for i in range(101):
        store.put_request('caller', str(i), 'subject', 'caller', 'question')
    visited = []

    def reject_fence(db, *, epoch, session_id, request_id):
        visited.append(request_id)
        raise RuntimeError('subject unavailable')

    monkeypatch.setattr(hermes_state_runtime, 'acquire_consultation_fence', reject_fence)
    authority = SimpleNamespace(db=db, epoch=1, profile_id='profile', retiring=False, retired=False)
    try:
        schedule_consultations(authority, 'caller')
        await authority._consultation_scans['caller']['task']
        assert visited == [str(i) for i in range(101)]
        assert len(store.pending_requests('caller')) == 101
    finally:
        db.close()
