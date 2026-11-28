"""Worker identity is verified by the owner through launcher chains, never asserted by the worker.

On Windows the uv venv ``python.exe`` is a trampoline: ``Popen.pid`` is the launcher and the
real interpreter is its child. The owner reserves with the handle pid, the worker reports its
own pid/birth, and the OWNER proves that pid is alive, has that birth, and descends from the
reserved handle before binding the adoption digest to the real worker.
"""
import asyncio
from contextlib import closing, suppress
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from types import SimpleNamespace

import psutil
import pytest
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

from hermes_cli.process_identity import worker_birth
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.local_recovery_probe import child_env, daemon, rpc, websocket
from tests.waiting import async_wait_until

LAUNCHER = ('import subprocess, sys\n'
            'child = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=sys.stdin)\n'
            'print(child.pid, flush=True)\n'
            'sys.exit(child.wait())\n')


def _hello(pid):
    proc = psutil.Process(pid)
    return {'type': 'hello', 'pid': pid, 'birth': worker_birth(proc),
            'ancestors': [p.pid for p in proc.parents()[:4]]}


def test_owner_binds_reservation_to_verified_descendant_of_the_handle_only(tmp_path):
    from gateway.session_worker_reservation import reserve_admission_worker
    launcher = subprocess.Popen([sys.executable, '-c', LAUNCHER], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    stranger = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'], stdin=subprocess.PIPE,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        real = int(launcher.stdout.readline())
        # One hop on POSIX; a venv trampoline (Windows) nests a second launcher in the chain.
        assert real != launcher.pid and launcher.pid in [p.pid for p in psutil.Process(real).parents()]
        with closing(open_persistence(profile_scope(home=tmp_path))) as db:
            seed_session(db, 'owned', 'cli')
            epoch = db.runtime.begin_epoch(instance_id='owner')
            authority = SimpleNamespace(epoch=epoch, profile_id=str(tmp_path), _require_admission_open=lambda: None,
                                        persistence=storage_handle(tmp_path))
            admitted, _ = db.admissions.admit(epoch=epoch, principal_id='human', session_id='owned', request_id='input', payload={})
            db.admissions.claim(epoch=epoch, session_id='owned')
            kwargs = dict(admission_id=admitted.admission_id, process=launcher, principal_id='human')
            # Alive, truthful birth, same user — but a sibling, not a descendant of the reserved handle.
            with pytest.raises(Exception, match='permission_denied'):
                reserve_admission_worker(authority, hello=_hello(stranger.pid), **kwargs)
            # The right pid with a forged birth is a recycled-pid claim.
            with pytest.raises(Exception, match='permission_denied'):
                reserve_admission_worker(authority, hello={**_hello(real), 'birth': _hello(real)['birth'] + 1}, **kwargs)
            # A worker claiming the owner's own pid never adopts.
            with pytest.raises(Exception, match='permission_denied'):
                reserve_admission_worker(authority, hello=_hello(os.getpid()), **kwargs)
            with raw_holder(db)._read_ctx() as conn:
                assert conn.execute('SELECT COUNT(*) FROM worker_executions').fetchone()[0] == 0
            scope = reserve_admission_worker(authority, hello=_hello(real), **kwargs)
            assert (scope['pid'], scope['birth']) == (real, worker_birth(psutil.Process(real)))
            assert scope['pid'] != launcher.pid
    finally:
        # The real interpreter first, while it is still the launcher's child: killing the launcher
        # first reparents it outside the test subtree, where the conftest kill guard refuses it.
        if psutil.pid_exists(real):
            psutil.Process(real).kill()
        for proc in (launcher, stranger):
            proc.stdin.close()
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=10)


@pytest.mark.platforms("linux")
def test_managed_worker_completes_through_interpreter_trampoline(tmp_path):
    """A real turn completes through an interpreter trampoline and its children are reaped."""
    _exercise_managed_worker_trampoline(tmp_path)


@pytest.mark.platforms("linux")
def test_managed_worker_completes_through_packaged_wrapper(tmp_path):
    """Exercise a generated Nix worker wrapper through the real owner and loopback model."""
    wrapper = os.environ.get('HERMES_TEST_MANAGED_WORKER_WRAPPER')
    if not wrapper:
        pytest.skip('requires a generated Nix managed-worker wrapper')
    _exercise_managed_worker_trampoline(tmp_path, wrapper=wrapper)


@pytest.mark.platforms("linux")
def test_managed_worker_completes_through_selected_packaged_wrapper(tmp_path):
    """The real owner selects a packaged worker from its process configuration."""
    wrapper = os.environ.get('HERMES_TEST_MANAGED_WORKER_WRAPPER')
    if not wrapper:
        pytest.skip('requires a generated Nix managed-worker wrapper')
    _exercise_managed_worker_trampoline(tmp_path, wrapper=wrapper, selected=True)


def _exercise_managed_worker_trampoline(tmp_path, wrapper=None, selected=False):
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    project = tmp_path / 'requested-cwd'
    project.mkdir()
    from http.server import ThreadingHTTPServer
    import threading
    from tests.gateway.fixtures.local_recovery_probe import Model
    class WorkspaceModel(Model):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            messages = body.get('messages', [])
            if messages and messages[-1]['role'] == 'user':
                message = {'role': 'assistant', 'content': None, 'tool_calls': [{
                    'index': 0, 'id': 'write-cwd', 'type': 'function', 'function': {
                        'name': 'write_file', 'arguments': json.dumps({'path': 'cwd-proof.txt', 'content': 'selected turn'})}}]}
                finish = 'tool_calls'
            else:
                message, finish = {'role': 'assistant', 'content': 'RECOVERY_ACK_TRAMPOLINE_PROBE'}, 'stop'
            choice = {'index': 0, 'delta': message, 'finish_reason': finish}
            frame = {'id': 'cwd', 'choices': [choice], 'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2}}
            if body.get('stream'):
                payload, kind = ('data: ' + json.dumps(frame) + '\n\ndata: [DONE]\n\n').encode(), 'text/event-stream'
            else:
                choice['message'] = choice.pop('delta')
                payload, kind = json.dumps(frame).encode(), 'application/json'
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    peer = ThreadingHTTPServer(('127.0.0.1', 0), WorkspaceModel if selected else Model)
    peer.requests = []
    peer.blocked, peer.release = threading.Event(), threading.Event()
    threading.Thread(target=peer.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{peer.server_port}/v1'
    launches = tmp_path / 'launches.jsonl'
    trampoline = tmp_path / 'python-launcher'
    trampoline.write_text(f'#!{sys.executable}\n'
        'import json, os, subprocess, sys\n'
        f'wrapper = {wrapper!r}\n'
        f'python = {sys.executable!r}\n'
        'if wrapper and sys.argv[1:3] != ["-m", "agent.managed_worker"]:\n'
        '    raise RuntimeError("unexpected worker invocation")\n'
        'command = [wrapper, *sys.argv[3:]] if wrapper else [python, *sys.argv[1:]]\n'
        'child = subprocess.Popen(command)\n'
        f'with open({str(launches)!r}, "a", encoding="utf-8") as f:\n'
        '    f.write(json.dumps({"launcher": os.getpid(), "child": child.pid, "argv": sys.argv[1:]}) + "\\n")\n'
        'sys.exit(child.wait())\n', encoding='utf-8')
    trampoline.chmod(0o755)
    gateway_config = {'multiplex_profiles': selected, 'managed_workers': True}
    if selected:
        gateway_config['managed_worker_launcher'] = wrapper
    config = {
        'gateway': gateway_config,
        'model': {'provider': 'custom', 'default': 'managed-model', 'base_url': url},
        'auxiliary': {'title_generation': {'enabled': False}}, 'platform_toolsets': {'cli': ['file'] if selected else []}}
    (home / 'config.yaml').write_text(json.dumps(config), encoding='utf-8')
    profile_home = home / 'profiles' / 'work' if selected else home
    if selected:
        profile_home.mkdir(parents=True)
        routed_config = {**config, 'gateway': {'managed_workers': True, 'managed_worker_launcher': '/bin/false'}}
        (profile_home / 'config.yaml').write_text(json.dumps(routed_config), encoding='utf-8')
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url, PYTHONUNBUFFERED='1', UGW_TRAMPOLINE=str(trampoline))

    def query(sql, args=()):
        with closing(sqlite3.connect(f'file:{profile_home / "state.db"}?mode=ro', uri=True)) as db:
            return db.execute(sql, args).fetchall()

    async def exercise(desc, owner):
        if selected:
            from tests.gateway.test_normal_runtime_boot import control
            from websockets.asyncio.client import connect
            grant = control(home, 'session-ticket', {'profile_id': str(profile_home),
                            'instance_id': desc['instance_id'], 'purpose': 'interactive'})
            connection = connect(desc['api_origin'].replace('http:', 'ws:') + '/api/ws',
                                 subprotocols=['hermes-gateway-v1', 'hermes-gateway-ticket.' + grant['ticket']])
        else:
            connection = websocket(home, desc)
        async with connection as ws:
            created = await rpc(ws, 'session.create', request_id='tramp', source='cli', cwd=str(project),
                                model='managed-model', provider='custom', base_url=url, api_key='loopback-only',
                                toolsets=['file'] if selected else [], ignore_rules=True)
            assert 'result' in created, created
            sid = created['result']['session_id']
            submitted = await rpc(ws, 'prompt.submit', session_id=sid, input_id='tramp-input', text='TRAMPOLINE_PROBE')
            assert 'result' in submitted, submitted
            await async_wait_until(
                lambda: query('SELECT status FROM session_admissions WHERE request_id=?', ('tramp-input',))
                not in ([('queued',)], [('started',)]), timeout=90, interval=.05, what='the trampoline admission to leave queued/started')
            evidence = {'admissions': query('SELECT request_id,status FROM session_admissions'),
                        'workers': query('SELECT execution_id,status FROM worker_executions'),
                        'launches': launches.read_text(encoding='utf-8') if launches.exists() else None,
                        'gateway_log': (home / 'logs' / 'gateway.log').read_text(encoding='utf-8', errors='replace')[-3000:]}
            assert query('SELECT status FROM session_admissions WHERE request_id=?', ('tramp-input',)) == [('terminal',)], evidence
            restored = await rpc(ws, 'session.resume', session_id=sid)
            assert 'RECOVERY_ACK_TRAMPOLINE_PROBE' in json.dumps(restored['result']['messages']), json.dumps(evidence)
            assert query('SELECT status FROM worker_executions WHERE session_id=?', (sid,)) == [('terminal',)], evidence
            if selected:
                identity = query('SELECT w.execution_id,w.session_id,w.owner_epoch,w.generation,a.owner_epoch,a.generation '
                                 'FROM worker_executions w JOIN session_admissions a ON w.session_id=a.target_session_id '
                                 'WHERE w.session_id=? AND a.request_id=?', (sid, 'tramp-input'))
                assert len(identity) == 1, identity
                execution, worker_sid, worker_epoch, worker_generation, admission_epoch, admission_generation = identity[0]
                assert execution and worker_sid == sid and worker_epoch == admission_epoch
                assert worker_generation == admission_generation
                assert (project / 'cwd-proof.txt').read_text(encoding='utf-8') == 'selected turn'
            workers = [json.loads(l) for l in launches.read_text(encoding='utf-8').splitlines()
                       if json.loads(l)['argv'][-2:] == ['-m', 'agent.managed_worker']] if launches.exists() else []
            if selected:
                assert workers == [], evidence
            else:
                assert len(workers) == 1 and workers[0]['launcher'] != workers[0]['child'], evidence
            # The launcher chain is fully reaped: neither the launcher nor the real worker (nor
            # anything under them) survives the owner's close, which runs after the admission
            # commits terminal and has the process dead within its terminate/kill waits (5s + 5s).
            # Only the chain counts: the owner legitimately runs other children meanwhile (the
            # passive update check's git probes), which can outlive any budget on a slow runner.
            # A selected launcher bypasses the trampoline, so its worker is the chain.
            chain = {pid for w in workers for pid in (w['launcher'], w['child'])}

            def leftovers():
                alive = []
                for p in psutil.Process(owner.pid).children(recursive=True):
                    with suppress(psutil.NoSuchProcess):
                        if (({p.pid, *(a.pid for a in p.parents())} & chain
                                or selected and p.cmdline()[-2:] == ['-m', 'agent.managed_worker'])
                                and p.status() != psutil.STATUS_ZOMBIE):
                            alive.append((p.pid, p.cmdline()))
                # A chain member reparented out of the owner's subtree still counts as a survivor.
                for pid in chain - {pid for pid, _ in alive}:
                    with suppress(psutil.NoSuchProcess):
                        p = psutil.Process(pid)
                        if p.status() != psutil.STATUS_ZOMBIE and p.cmdline()[-2:] == ['-m', 'agent.managed_worker']:
                            alive.append((pid, p.cmdline()))
                return alive
            await async_wait_until(lambda: not leftovers(), timeout=15, interval=.1, what='the launcher chain to be reaped')
            assert leftovers() == []
            print(json.dumps({'owner_pid': owner.pid, 'workers': workers}))

    try:
        with daemon(root, home, env, barrier=True, fixture='trampoline_daemon.py') as (owner, desc):
            asyncio.run(exercise(desc, owner))
    finally:
        peer.release.set()
        peer.shutdown()
        peer.server_close()
