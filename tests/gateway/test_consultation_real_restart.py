"""Retained consultation returns through a disposable real managed gateway."""
import asyncio
from contextlib import closing
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import sqlite3
import sys
import threading

import pytest

from tests.gateway.fixtures.local_recovery_probe import Model, child_env, daemon, rpc, websocket
from tests.waiting import async_wait_until


@pytest.mark.platforms('linux')
def test_reservation_refuses_pid_birth_change_after_identity_check(monkeypatch):
    import psutil
    import subprocess
    from types import SimpleNamespace
    import hermes_cli.process_identity as identity
    from gateway.session_worker_reservation import reserve_admission_worker
    from hermes_state_runtime import RuntimeStoreError
    worker = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'], stdin=subprocess.PIPE)
    try:
        process = psutil.Process(worker.pid)
        birth = identity.process_birth(process)
        hello = {'type': 'hello', 'pid': worker.pid, 'birth': birth, 'ancestors': []}
        original = identity.process_birth
        count = 0
        def changing(proc):
            nonlocal count
            if proc.pid == worker.pid:
                count += 1
                return birth if count == 1 else birth + 1
            return original(proc)
        monkeypatch.setattr(identity, 'process_birth', changing)
        authority = SimpleNamespace(_require_admission_open=lambda: None)
        with pytest.raises(RuntimeStoreError, match='permission_denied'):
            reserve_admission_worker(authority, admission_id='unused', process=worker,
                                     principal_id='fixture', hello=hello)
    finally:
        worker.stdin.close()
        worker.wait(timeout=10)


@pytest.mark.platforms('linux')
def test_reservation_refuses_child_effective_uid_mismatch(tmp_path, monkeypatch):
    import psutil
    import subprocess
    from types import SimpleNamespace
    from gateway.session_worker_reservation import reserve_admission_worker
    from hermes_cli.process_identity import process_birth
    from hermes_state_runtime import RuntimeStoreError

    worker = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'], stdin=subprocess.PIPE)
    try:
        process = psutil.Process(worker.pid)
        hello = {'type': 'hello', 'pid': worker.pid, 'birth': process_birth(process),
                 'ancestors': [p.pid for p in process.parents()[:3]]}
        original = psutil.Process.uids
        def unequal(self):
            actual = original(self)
            if self.pid == worker.pid:
                return SimpleNamespace(real=actual.real, effective=actual.real + 1, saved=actual.saved)
            return actual
        monkeypatch.setattr(psutil.Process, 'uids', unequal)
        authority = SimpleNamespace(_require_admission_open=lambda: None)
        with pytest.raises(RuntimeStoreError, match='permission_denied'):
            reserve_admission_worker(authority, admission_id='unused', process=worker,
                                     principal_id='fixture', hello=hello)
    finally:
        worker.stdin.close()
        worker.wait(timeout=10)


@pytest.mark.platforms('linux')
@pytest.mark.parametrize('admission_principal', ['uid:fixture', 'automation:fixture-route'])
def test_real_reservation_claim_requires_matching_actor(tmp_path, admission_principal):
    from types import SimpleNamespace
    import psutil
    import subprocess
    from gateway.session_worker import _claim, _verify
    from gateway.session_worker_reservation import reserve_admission_worker
    from hermes_cli.process_identity import process_birth
    from hermes_state import SessionDB
    from hermes_state_runtime import RuntimeStoreError, admit_session_input, begin_runtime_epoch, claim_session_input

    worker = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'], stdin=subprocess.PIPE)
    try:
        with closing(SessionDB(tmp_path / 'state.db')) as db:
            db.create_session('subject', 'cli')
            epoch = begin_runtime_epoch(db, instance_id='fixture')
            authority = SimpleNamespace(db=db, epoch=epoch, profile_id=str(tmp_path),
                                        _require_admission_open=lambda: None)
            admitted = admit_session_input(db, epoch=epoch, principal_id=admission_principal,
                                           session_id='subject', request_id='fixture', payload={})
            claim_session_input(db, epoch=epoch, session_id='subject')
            process = psutil.Process(worker.pid)
            hello = {'type': 'hello', 'pid': worker.pid, 'birth': process_birth(process),
                     'ancestors': [p.pid for p in process.parents()[:3]]}
            with pytest.raises(RuntimeStoreError, match='permission_denied'):
                reserve_admission_worker(authority, admission_id=admitted['admission_id'],
                                         process=worker, principal_id='foreign-admission', hello=hello)
            assert db._read_one('SELECT COUNT(*) FROM worker_executions')[0] == 0
            scope = reserve_admission_worker(authority, admission_id=admitted['admission_id'],
                                             process=worker, principal_id=admission_principal, hello=hello)
            params = {key: value for key, value in scope.items() if key != 'epoch'}
            def connection(subject):
                return SimpleNamespace(authority=authority, actor=SimpleNamespace(
                    profile_id=str(tmp_path), subject=subject, capabilities={'worker:adopt'}))
            peer_subject = f'uid:{os.getuid()}' if os.name != 'nt' else 'sid:fixture'
            matched = connection(peer_subject)
            _verify(matched, None, params, _claim(matched, None, params))
            other = connection('uid:foreign' if os.name != 'nt' else 'sid:foreign')
            with pytest.raises(RuntimeStoreError, match='permission_denied'):
                _verify(other, None, params, _claim(other, None, params))
    finally:
        worker.stdin.close()
        worker.wait(timeout=10)


@pytest.mark.platforms('linux')
@pytest.mark.parametrize('observe_adoption', [False, True, 'lost-ack', 'transport-ack', 'rotated-return', 'worker-rotated-return'], ids=['return', 'adoption-principals', 'lost-ack', 'transport-ack', 'rotated-return', 'worker-rotated-return'])
def test_retained_return_reaches_real_managed_child_after_restart(tmp_path, observe_adoption):
    from agent.side_question import TerminalConsultationStore
    from hermes_state import SessionDB

    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    peer = ThreadingHTTPServer(('127.0.0.1', 0), Model)
    peer.requests = []
    peer.blocked, peer.release = threading.Event(), threading.Event()
    thread = threading.Thread(target=peer.serve_forever, daemon=True)
    thread.start()
    url = f'http://127.0.0.1:{peer.server_port}/v1'
    config = {'gateway': {'multiplex_profiles': False, 'managed_workers': True},
              'model': {'provider': 'custom', 'default': 'managed-model', 'base_url': url},
              'auxiliary': {'title_generation': {'enabled': False}}, 'platform_toolsets': {'cli': []}}
    (home / 'config.yaml').write_text(json.dumps(config), encoding='utf-8')
    env = child_env()
    trace = home / 'fixture-adoption.jsonl'
    if observe_adoption is True:
        instrumentation = tmp_path / 'instrumentation'
        instrumentation.mkdir()
        (instrumentation / 'sitecustomize.py').write_text('''\
import json, os
from pathlib import Path
import gateway.session_worker as worker
original = worker.verified_worker_claim
async def observed(connection, ref, params):
    authority = connection.authority
    execution_id = params['execution_id']
    admission_id = execution_id.removeprefix('admission-worker:')
    with authority.db._read_ctx() as db:
        admission = db.execute('SELECT principal_id FROM session_admissions WHERE admission_id=?', (admission_id,)).fetchone()
    evidence = {'execution_id': execution_id, 'admission_principal': admission['principal_id'] if admission else None,
                'actor_subject': connection.actor.subject}
    try:
        result = await original(connection, ref, params)
    except Exception as error:
        from hermes_state_runtime import _secret_digest
        import hmac
        claim = worker._claim(connection, ref, params)
        with authority.db._read_ctx() as db:
            stored = db.execute('SELECT adoption_digest FROM worker_executions WHERE execution_id=?', (execution_id,)).fetchone()
        evidence['digest_matches'] = hmac.compare_digest(stored['adoption_digest'], _secret_digest(claim))
        evidence['outcome'] = str(error)
        with Path(os.environ['FIXTURE_ADOPTION_TRACE']).open('a', encoding='utf-8') as output:
            output.write(json.dumps(evidence) + '\\n')
        raise
    evidence['outcome'] = 'verified'
    with Path(os.environ['FIXTURE_ADOPTION_TRACE']).open('a', encoding='utf-8') as output:
        output.write(json.dumps(evidence) + '\\n')
    return result
worker.verified_worker_claim = observed
''', encoding='utf-8')
        env['FIXTURE_ADOPTION_TRACE'] = str(trace)
    elif observe_adoption == 'lost-ack':
        instrumentation = tmp_path / 'instrumentation'
        instrumentation.mkdir()
        (instrumentation / 'sitecustomize.py').write_text('''\
from agent.side_question import TerminalConsultationStore
original_ack = TerminalConsultationStore.acknowledge
def omit_first_ack(self, caller_id, request_id):
    if request_id == 'fixture-return':
        raise RuntimeError('fixture lost acknowledgement')
    return original_ack(self, caller_id, request_id)
TerminalConsultationStore.acknowledge = omit_first_ack
''', encoding='utf-8')
    elif observe_adoption == 'transport-ack':
        instrumentation = tmp_path / 'instrumentation'
        instrumentation.mkdir()
        (instrumentation / 'sitecustomize.py').write_text('''\
import os
from pathlib import Path
import gateway.session_managed_worker as managed
original_read = managed.read_frame
marker = Path(os.environ['FIXTURE_TRANSPORT_LOSS'])
def lose_finished(stream):
    frame = original_read(stream)
    if frame == {'type': 'finished'} and not marker.exists():
        marker.write_text('finished frame received and dropped', encoding='utf-8')
        raise EOFError('fixture lost finished frame')
    return frame
managed.read_frame = lose_finished
''', encoding='utf-8')
        env['FIXTURE_TRANSPORT_LOSS'] = str(home / 'transport-loss')
    elif observe_adoption == 'worker-rotated-return':
        instrumentation = tmp_path / 'instrumentation'
        instrumentation.mkdir()
        (instrumentation / 'sitecustomize.py').write_text('''\
import os
from pathlib import Path
from agent.runtime_session_store import RuntimeSessionStore
original = RuntimeSessionStore.finish
def finish(self, *args, **kwargs):
    marker = Path(os.environ['FIXTURE_WORKER_ROTATION'])
    if marker.exists():
        return original(self, *args, **kwargs)
    parent = self.scope['session_id']
    self._apply('consultation.admit', {'request_id': 'fixture-return', 'subject_session_id': parent, 'question': 'fixture question'})
    source = self.get_session(parent)['source']
    assert self.try_acquire_compression_lock(parent, 'fixture-worker')
    self.publish_compression_child(parent_session_id=parent, child_session_id='fixture-rotated-tip', source=source,
        messages=[{'role':'user','content':'retained'}, {'role':'assistant','content':'history'}],
        compression_lock_holder='fixture-worker')
    marker.write_text(self.scope['session_id'], encoding='utf-8')
    return original(self, *args, **kwargs)
RuntimeSessionStore.finish = finish
''', encoding='utf-8')
        env['FIXTURE_WORKER_ROTATION'] = str(home / 'worker-rotation')
    # The clean runner injects its locked dependencies via sys.path, not the bare interpreter.
    dependency_paths = [entry for entry in sys.path if entry and entry != str(root)]
    fixture_paths = [str(instrumentation)] if observe_adoption in (True, 'lost-ack', 'transport-ack', 'worker-rotated-return') else []
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home),
               PYTHONPATH=os.pathsep.join([*fixture_paths, str(root), *dependency_paths]),
               OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url, PYTHONUNBUFFERED='1')

    async def create(desc):
        async with websocket(home, desc) as ws:
            reply = await rpc(ws, 'session.create', request_id='consult-fixture-caller', source='cli',
                              cwd=str(home), model='managed-model', provider='custom', base_url=url,
                              toolsets=[], ignore_rules=True)
            assert 'result' in reply, reply
            return reply['result']['session_id']

    def rows(sql, args=()):
        with closing(sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True)) as db:
            return db.execute(sql, args).fetchall()

    try:
        with daemon(root, home, env, barrier=False) as (_, desc):
            caller = asyncio.run(create(desc))
            if observe_adoption == 'worker-rotated-return':
                async def start_worker():
                    async with websocket(home, desc) as ws:
                        reply = await rpc(ws, 'session.create', request_id='consult-fixture-caller', source='cli', cwd=str(home), model='managed-model', provider='custom', base_url=url, toolsets=[], ignore_rules=True)
                        assert 'result' in reply, reply
                        caller_id = reply['result']['session_id']
                        reply = await rpc(ws, 'prompt.submit', session_id=caller_id, input_id='fixture-worker-input', text='fixture worker input')
                        assert 'result' in reply, reply
                        await async_wait_until(lambda: (home / 'worker-rotation').exists(), timeout=60, interval=.05,
                                               what='authenticated worker admission and publication')
                        admission_id = reply['result']['admission_id']
                        try:
                            await async_wait_until(lambda: rows("SELECT status FROM session_admissions WHERE admission_id=?", (admission_id,)) == [('terminal',)],
                                                   timeout=30, interval=.05, what='fixture worker admission terminal')
                        except AssertionError as error:
                            raise AssertionError({'admissions': rows('SELECT request_id,status,outcome FROM session_admissions'),
                                                  'workers': rows('SELECT session_id,status FROM worker_executions'),
                                                  'gateway': (home / 'restart.log').read_text(encoding='utf-8', errors='replace'),
                                                  'worker': (home / 'logs' / 'managed-worker.log').read_text(encoding='utf-8', errors='replace')}) from error
                asyncio.run(start_worker())
        with closing(SessionDB(home / 'state.db')) as db:
            if observe_adoption == 'rotated-return':
                from tests.gateway.test_local_resume_compression_child import _compress
                _compress(db, caller, 'fixture-rotated-tip', db.get_session(caller)['source'])
                from hermes_state_local_lineage import local_physical_target
                with db._read_ctx() as conn:
                    assert local_physical_target(conn, caller) == 'fixture-rotated-tip'
            store = TerminalConsultationStore(db)
            if observe_adoption == 'worker-rotated-return':
                assert (home / 'worker-rotation').read_text(encoding='utf-8') == 'fixture-rotated-tip'
                assert tuple(db._read_one('SELECT caller_id,destination,subject_session_id FROM terminal_consultations WHERE request_id=?', ('fixture-return',))) == (caller, caller, caller)
            else:
                store.put_request(caller, 'fixture-return', 'fixture-subject', caller, 'fixture question')
            store.put_result(caller, 'fixture-return', {'request_id': 'fixture-return',
                             'subject_session_id': caller if observe_adoption == 'worker-rotated-return' else 'fixture-subject', 'answer': 'fixture retained answer'})
            if observe_adoption in ('lost-ack', 'transport-ack'):
                store.put_request(caller, 'later-return', 'fixture-subject', caller, 'later question')
                store.put_result(caller, 'later-return', {'request_id': 'later-return',
                                 'subject_session_id': 'fixture-subject', 'answer': 'later retained answer'})
            assert len(store.pending_returns(caller)) == (2 if observe_adoption in ('lost-ack', 'transport-ack') else 1)
        async def verify():
            if observe_adoption is True:
                await async_wait_until(lambda: trace.exists() and trace.stat().st_size > 0,
                                       timeout=45, interval=.05, what='worker adoption evidence')
                records = [json.loads(line) for line in trace.read_text(encoding='utf-8').splitlines()]
                assert len(records) == 1, records
                record = records[0]
                assert record['admission_principal'].startswith('automation:'), record
                assert record['actor_subject'] == f'uid:{os.getuid()}', record
                assert record['admission_principal'] != record['actor_subject'], record
                assert record['outcome'] == 'verified', record
                print('FIXTURE_ADOPTION_EVIDENCE', json.dumps(record), flush=True)
                return
            if observe_adoption == 'transport-ack':
                await async_wait_until(lambda: (home / 'transport-loss').exists(), timeout=45, interval=.05,
                                       what='discarded finished transport frame')
                def last_user(request):
                    return next((message.get('content', '') for message in reversed(request.get('messages', []))
                                 if message.get('role') == 'user'), '')
                await async_wait_until(lambda: any('later retained answer' in str(last_user(r)) for r in peer.requests),
                                       timeout=45, interval=.05, what='later return after lost finished frame')
                await async_wait_until(lambda: sum('fixture retained answer' in str(last_user(r)) for r in peer.requests) >= 2,
                                       timeout=45, interval=.05, what='duplicate earlier return after lost frame')
                earlier = [last_user(r) for r in peer.requests if 'fixture retained answer' in str(last_user(r))]
                assert len(earlier) >= 2 and earlier[0] == earlier[1]
                assert 'fixture retained answer' in str(last_user(peer.requests[0]))
                await async_wait_until(lambda: rows('SELECT acknowledged FROM terminal_consultations WHERE caller_id=? ORDER BY request_id',
                                                   (caller,)) == [(1,), (1,)],
                                       timeout=45, interval=.05, what='both durable acknowledgements')
                return
            try:
                await async_wait_until(lambda: any('fixture retained answer' in json.dumps(r) for r in peer.requests),
                                       timeout=90, interval=.05, what='retained return at fake provider')
            except AssertionError as error:
                evidence = {'requests': peer.requests,
                            'consultations': rows('SELECT caller_id,request_id,acknowledged FROM terminal_consultations'),
                            'admissions': rows('SELECT target_session_id,request_id,status,outcome FROM session_admissions'),
                            'workers': rows('SELECT session_id,status FROM worker_executions'),
                            'gateway_log': (home / 'restart.log').read_text(encoding='utf-8', errors='replace'),
                            'worker_log': ((home / 'logs' / 'managed-worker.log').read_text(encoding='utf-8', errors='replace')
                                           if (home / 'logs' / 'managed-worker.log').exists() else None)}
                raise AssertionError(f'fixture return did not reach provider: {evidence!r}') from error
            worker_session = 'fixture-rotated-tip' if observe_adoption in ('rotated-return', 'worker-rotated-return') else caller
            await async_wait_until(lambda: rows('SELECT status FROM worker_executions WHERE session_id=?', (worker_session,))
                                   and all(r[0] == 'terminal' for r in rows(
                                       'SELECT status FROM worker_executions WHERE session_id=?', (worker_session,))),
                                   timeout=90, interval=.05, what='managed worker terminal')
            assert rows('SELECT COUNT(*) FROM worker_executions WHERE session_id=?', (worker_session,))[0][0] >= 1
            if observe_adoption == 'lost-ack':
                await async_wait_until(lambda: any('later retained answer' in json.dumps(r) for r in peer.requests),
                                       timeout=45, interval=.05, what='later return at fake provider')
                await async_wait_until(lambda: rows('SELECT acknowledged FROM terminal_consultations WHERE caller_id=? AND request_id=?',
                                                   (caller, 'later-return')) == [(1,)],
                                       timeout=45, interval=.05, what='later durable acknowledgement')
                assert rows('SELECT acknowledged FROM terminal_consultations WHERE caller_id=? AND request_id=?',
                            (caller, 'fixture-return')) == [(0,)]
                return
            if observe_adoption == 'worker-rotated-return':
                def last_user(request):
                    return next((message.get('content', '') for message in reversed(request.get('messages', []))
                                 if message.get('role') == 'user'), '')
                assert any('fixture retained answer' in str(last_user(request)) for request in peer.requests)
                await async_wait_until(lambda: rows("SELECT status,outcome FROM session_admissions WHERE target_session_id=? AND request_id LIKE 'consultation:%'", (caller,)) == [('terminal', 'completed')],
                                       timeout=30, interval=.05, what='logical return admission terminal')
            await async_wait_until(lambda: rows('SELECT acknowledged FROM terminal_consultations WHERE caller_id=? AND request_id=?',
                                               (caller, 'fixture-return')) == [(1,)],
                                   timeout=30, interval=.05, what='durable consultation acknowledgement')
        with daemon(root, home, env, barrier=False):
            asyncio.run(verify())
    finally:
        peer.release.set()
        peer.shutdown()
        peer.server_close()
        thread.join(timeout=10)
