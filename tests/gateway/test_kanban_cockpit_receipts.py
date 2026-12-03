"""Kanban cockpit custody follows the bound execution through process and owner exits."""
import asyncio
from contextlib import chdir
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, Mock, patch

import psutil

from agent.delegation_context import COCKPIT_OWNER_ENV
from gateway import session_kanban, session_kanban_cockpits as custody
from hermes_cli.process_identity import worker_birth


async def close_in_process(assignment):
    await asyncio.to_thread(custody._close, assignment)


@unittest.skipUnless(hasattr(os, 'pidfd_open'), 'Linux cockpit runner')
class CockpitReceipts(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name)
        self.context = {'db': str(self.home / 'board.db'), 'task_id': 'task/1', 'run_id': 7}

    def prepare(self):
        return custody.prepare(self.home, SimpleNamespace(kanban_json=json.dumps(self.context)))

    def worker(self):
        proc = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'], stdin=subprocess.PIPE)
        self.addCleanup(proc.stdin.close)
        self.addCleanup(proc.wait)
        self.addCleanup(proc.kill)
        return proc

    def frame(self, proc):
        return {'scope': {'pid': proc.pid, 'birth': worker_birth(psutil.Process(proc.pid)),
                          'execution_id': f'execution-{proc.pid}'},
                'policy': {'source': 'kanban', 'kanban_json': json.dumps(self.context)}}

    @patch.object(custody, "_run_close_job", close_in_process, create=True)
    async def test_owner_restart_reattaches_to_live_interpreters_and_closes_only_the_exited_attempt(self):
        first, next_worker = self.worker(), self.worker()
        frames = [self.frame(first), self.frame(next_worker)]
        # Simulate a gateway lost after bootstrap; the successor has only the durable journal.
        with patch.object(custody, "_watch"):
            for frame in frames:
                await custody.before_bootstrap(self.prepare(), frame)
        paths = [Path(json.loads(frame['policy']['kanban_json'])['cockpit_owner_receipt_dir']) for frame in frames]
        self.assertNotEqual(paths[0], paths[1])
        registrations = custody._pending(self.home / 'kanban-cockpits')
        self.assertEqual({r.receipts for r in registrations}, set(paths))
        running = {}
        def watch(registration):
            running[registration.receipts] = asyncio.create_task(custody.on_exit(registration))
        with patch.object(custody, '_watch', side_effect=watch), patch.object(custody.subprocess, 'run') as close:
            await custody.recover(self.home)
            # Abrupt death also triggers closure; the separate attempt still owns its receipt.
            first.kill()
            await running[paths[0]]
            close.assert_called_once_with(['cockpit', 'close-owned', '--receipt-dir', str(paths[0])], stdout=ANY, stderr=subprocess.STDOUT, check=True)
            self.assertFalse(running[paths[1]].done())
            self.assertEqual([r.receipts for r in custody._pending(registrations[0].root)], [paths[1]])
            next_worker.stdin.close()
            await running[paths[1]]
        self.assertEqual(custody._pending(registrations[0].root), [])

    @patch.object(custody, "_run_close_job", close_in_process, create=True)
    async def test_transient_failure_survives_recovery_and_retries_the_same_receipt(self):
        worker = self.worker()
        assignment = self.prepare()
        custody._bind(assignment, self.frame(worker)["scope"], self.context)
        worker.stdin.close()
        worker.wait()
        with patch.object(custody.subprocess, 'run', side_effect=subprocess.CalledProcessError(1, 'cockpit')):
            with self.assertLogs(custody.logger, 'ERROR'):
                await custody.on_exit(assignment)
        self.assertEqual(custody._pending(assignment.root), [assignment])
        with patch.object(custody.subprocess, 'run') as close:
            await custody.recover(self.home)
            await asyncio.gather(*custody._active)
            close.assert_called_once_with(['cockpit', 'close-owned', '--receipt-dir', str(assignment.receipts)], stdout=ANY, stderr=subprocess.STDOUT, check=True)
        self.assertEqual(custody._pending(assignment.root), [])

    @patch.object(custody, "_run_close_job", close_in_process, create=True)
    async def test_spawn_failure_closes_the_receipt_registered_before_launch(self):
        from gateway import session_managed_worker as managed
        async def spawn(authority, ref, row, policy, assignment):
            self.assertEqual(custody._pending(assignment.root), [assignment])
            self.assertFalse(assignment.receipts.exists())
            raise OSError("spawn failed")
        with patch.object(managed, "_execute_managed", side_effect=spawn), patch.object(custody.subprocess, "run") as close:
            with self.assertRaisesRegex(OSError, "spawn failed"):
                await managed.execute_managed(SimpleNamespace(profile_id=self.home), None, {},
                                              SimpleNamespace(kanban_json=json.dumps(self.context)))
            await asyncio.gather(*custody._active)
        self.assertEqual(close.call_count, 1)
        self.assertEqual(custody._pending(self.home / "kanban-cockpits"), [])

    def test_another_run_cannot_bind_a_prepared_receipt(self):
        assignment = self.prepare()
        with self.assertRaisesRegex(RuntimeError, "fenced"):
            custody._bind(assignment, self.frame(self.worker())["scope"], dict(self.context, run_id=8))

    @patch.object(custody, "_run_close_job", close_in_process, create=True)
    async def test_recovered_empty_launch_fences_late_bootstrap(self):
        assignment = self.prepare()
        frame = self.frame(self.worker())
        self.assertFalse(assignment.receipts.exists())
        with patch.object(custody.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "cockpit")) as close:
            with self.assertLogs(custody.logger, "ERROR"):
                await custody.on_exit(assignment, starting_only=True)
            close.assert_called_once_with(["cockpit", "close-owned", "--receipt-dir", str(assignment.receipts)], stdout=ANY, stderr=subprocess.STDOUT, check=True)
        with self.assertRaisesRegex(RuntimeError, "fenced"):
            await custody.before_bootstrap(assignment, frame)
        self.assertNotIn("cockpit_owner_receipt_dir", json.loads(frame["policy"]["kanban_json"]))

    def test_reused_pid_is_not_the_registered_interpreter(self):
        scope = self.frame(self.worker())['scope']
        scope['birth'] += 1
        assignment = self.prepare()
        custody._bind(assignment, scope, self.context)
        self.assertIsNone(custody._pidfd(custody._boot(), scope["pid"], scope["birth"]))

    def test_only_a_current_claim_supplies_the_receipt_to_the_terminal(self):
        from hermes_cli import kanban_db as kb
        from hermes_cli.kanban_db_connect import connect_closing
        from tools.environments.local import _make_run_env
        from persistence.core.errors import AuthorityRefusal
        path = Path(self.context['db'])
        with patch.dict(os.environ, HERMES_HOME=str(self.home)), chdir(self.home):
            kb.init_db(path)
            with connect_closing(path) as conn:
                task_id = kb.create_task(conn, title='fixture', assignee='default')
                task = kb.claim_task(conn, task_id, claimer='fixture')
            receipt = str(self.home / 'one-attempt')
            context = dict(db=str(path), task_id=task_id, run_id=task.current_run_id, board='default',
                           claim_lock=task.claim_lock, workspace=str(self.home), workspaces_root=str(self.home),
                           profile='default', branch=None, tenant=None, goal_mode=False, max_runtime_seconds=None,
                           cockpit_owner_receipt_dir=receipt)
            def bind():
                session_kanban.bind_worker_context({'policy': {'source': 'kanban', 'kanban_json': json.dumps(context)}})
            from gateway import session_kanban_placement as placement
            with (patch.object(session_kanban, '_watch_submitter'),
                  patch.object(placement, 'worker_env', return_value={placement.ROOT_ENV: placement.NATIVE})):
                bind()
                self.assertEqual(_make_run_env({})[COCKPIT_OWNER_ENV], receipt)
                self.assertEqual(_make_run_env({})[placement.ROOT_ENV], placement.NATIVE)
                self.assertEqual(os.getcwd(), str(self.home))
            pre_custody_help = 'Commands:\n  create  Create a cockpit\n  add  Add a member\n\nOptions:\n'
            with (patch.object(session_kanban, '_watch_submitter'),
                  patch.object(placement, '_read', return_value=pre_custody_help)):
                bind()
                shell_env = _make_run_env({})
                self.assertNotIn(placement.ROOT_ENV, shell_env)
                self.assertIn('close-owned', shell_env[placement.ERROR_ENV])
                self.assertEqual(shell_env[COCKPIT_OWNER_ENV], receipt)
                self.assertEqual(shell_env['HERMES_KANBAN_WORKSPACE'], str(self.home))
                self.assertEqual(os.getcwd(), str(self.home))
                context['claim_lock'] = 'expired'
                with self.assertRaises(AuthorityRefusal):
                    bind()
                self.assertNotIn(COCKPIT_OWNER_ENV, os.environ)
                self.assertNotIn(placement.ROOT_ENV, os.environ)

    def test_placement_uses_only_the_advertised_cockpit_cli_contract(self):
        from gateway import session_kanban_placement as placement
        help_text = 'Commands:\n  create  Create a cockpit\n  add  Add a member\n'
        cli = self.home / 'cockpit'
        cli.write_text(f'#!{sys.executable}\n' + """
import sys
from pathlib import Path
root = Path(__file__).parent
key = sys.argv[1]
with (root / 'calls').open('a') as calls:
    print(sys.argv[1:], file=calls)
if (root / 'fail').read_text() == key:
    print('probe failure', file=sys.stderr)
    sys.exit(2)
print((root / key).read_text())
""")
        cli.chmod(0o700)
        ordinary = {'root': placement.ORDINARY, 'backend': 'ordinary'}
        native = {'root': placement.NATIVE, 'backend': 'native-zfs'}
        options = '\nOptions:\n  -h, --help  Print help\n'
        custody_help = help_text + '  close-owned  Close the assigned members\n'
        placement_help = '  placement  Print the available root\n'
        modern = custody_help + placement_help + options
        for help_output, answer, fail, root, calls in (
                (custody_help + options, '', '', placement.ORDINARY, ['--help']),
                (help_text + options, '', '', None, ['--help']),
                (help_text + placement_help + options, json.dumps(native), '', None, ['--help']),
                (help_text, '', '', None, ['--help']),
                (modern, json.dumps(ordinary), '', placement.ORDINARY, ['--help', 'placement']),
                (modern, json.dumps(native), '', placement.NATIVE, ['--help', 'placement']),
                (modern, json.dumps(dict(native, root=placement.ORDINARY)), '', None, ['--help', 'placement']),
                (modern, '{', '', None, ['--help', 'placement']),
                (modern, json.dumps(native), 'placement', None, ['--help', 'placement']),
                (modern, '', '--help', None, ['--help']),
                ('unreadable help', '', '', None, ['--help'])):
            with self.subTest(help=help_output, answer=answer, fail=fail):
                (self.home / '--help').write_text(help_output)
                (self.home / 'placement').write_text(answer)
                (self.home / 'fail').write_text(fail)
                (self.home / 'calls').write_text('')
                with patch.dict(os.environ, PATH=str(self.home) + os.pathsep + os.environ['PATH']):
                    env = placement.worker_env()
                if root is None:
                    self.assertEqual(set(env), {placement.ERROR_ENV})
                    self.assertTrue(env[placement.ERROR_ENV])
                else:
                    self.assertEqual(env, {placement.ROOT_ENV: root})
                self.assertEqual((self.home / 'calls').read_text().splitlines(), [repr([c]) for c in calls])

    def test_worker_context_preserves_supplied_paths_when_a_new_root_is_available_or_fails(self):
        from gateway import session_kanban_placement as placement
        context = {'context': 'Workspace: dir @ /home/eric/cockpits/existing/muninn',
                   'skills': [], 'task_id': 'fixture', 'goal_mode': False, 'cockpit_owner_receipt_dir': '/fixture'}
        brief = 'Use /home/eric/cockpits/existing//muninn exactly.'
        agent = Mock(session_id='fixture')
        agent.run_conversation.return_value = {'final_response': 'ok'}
        for env, expected in (({placement.ROOT_ENV: placement.NATIVE}, placement.NATIVE),
                              ({placement.ERROR_ENV: 'probe failure'}, 'unavailable (probe failure)')):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True), (
                    patch('agent.skill_commands.build_preloaded_skills_prompt', return_value=('', [], []))):
                session_kanban._run_task_turns(agent, {'text': brief}, [], context)
                self.assertEqual(agent.run_conversation.call_args.args[0],
                                 context['context'] + '\n\nRoot for a newly chosen muninnai/muninn cockpit: ' + expected
                                 + '\nRoot for newly chosen cockpits in other repositories: /home/eric/cockpits'
                                 + '\n\n' + brief)

    def test_direct_shell_inherits_receipt_but_delegated_shell_does_not(self):
        from agent.delegation_context import delegated_child_context
        from tools.environments.local import _make_run_env
        def shell_receipt():
            return subprocess.check_output(['/bin/sh', '-c', 'printf %s "${COCKPIT_OWNER_RECEIPT_DIR-unset}"'],
                                           env=_make_run_env({}), text=True)
        receipt = str(self.home / 'owned')
        with patch.dict(os.environ, HERMES_KANBAN_TASK='worker', COCKPIT_OWNER_RECEIPT_DIR=receipt):
            self.assertEqual(shell_receipt(), receipt)
            with delegated_child_context():
                self.assertEqual(shell_receipt(), 'unset')
            self.assertEqual(shell_receipt(), receipt)

    def test_restarted_owner_waits_for_direct_and_delegated_persistent_shells(self):
        self.check_recovered_shells(foreground=False)

    def test_unscoped_foreground_shell_returns_while_its_orphan_uses_the_checkout_across_recovery(self):
        self.check_recovered_shells(foreground=True)

    def check_recovered_shells(self, *, foreground):
        import shlex
        import socket
        from contextlib import ExitStack
        worker_code = """
import json, os, sys
from agent.delegation_context import delegated_child_context
from tools.process_registry import ProcessRegistry
registry = ProcessRegistry()
command = sys.stdin.readline().strip()
registry.spawn_local(command + ' direct', cwd=os.environ['HOME'], persist_on_release=True)
with delegated_child_context():
    registry.spawn_local(command + ' delegated', cwd=os.environ['HOME'], persist_on_release=True)
sys.stdin.read()
"""
        if foreground:
            worker_code = """
import os, sys
from tools.environments.local import LocalEnvironment
command = sys.stdin.readline().strip().removeprefix('exec ')
terminal = LocalEnvironment(cwd=os.environ['HOME'], persistent=False)
shell = terminal._run_bash(command + ' orphan </dev/null >child.log 2>&1 & exit 7')
print(terminal._wait_for_process(shell)['returncode'], flush=True)
sys.stdin.read()
"""
        owner_code = """
import asyncio, sys
from pathlib import Path
from gateway import session_kanban_cockpits as custody
import select
pidfd = custody._pidfd
def observed(boot, pid, birth):
    fd = pidfd(boot, pid, birth)
    if fd is not None and not select.select([fd], [], [], 0)[0]:
        print(pid, flush=True)
    return fd
custody._pidfd = observed
async def run():
    await custody.recover(Path(sys.argv[1]))
    await asyncio.gather(*custody._active)
asyncio.run(run())
"""
        job_code = """
import os, socket, sys
from pathlib import Path
with socket.socket(socket.AF_UNIX) as sock:
    sock.connect(sys.argv[1])
    if sys.argv[2] == 'orphan':
        os.setsid()
        # The test releases this byte only after the foreground shell has returned.
        if not sock.recv(1):
            sys.exit(1)
    sock.sendall(f'{sys.argv[2]} {os.getppid()} {os.environ.get("COCKPIT_OWNER_RECEIPT_DIR", "-")}\\n'.encode())
    if sock.recv(1):
        sock.sendall(Path('kept').read_bytes())
"""
        assignment = self.prepare()
        script = self.home / 'job.py'
        script.write_text(job_code)
        (self.home / 'kept').write_bytes(b'still here')
        cockpit = self.home / 'cockpit'
        cockpit.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$HOME/closed"\n')
        cockpit.chmod(0o700)
        env = dict(os.environ, HOME=str(self.home), HERMES_HOME=str(self.home), HERMES_KANBAN_TASK='test',
                   PATH=str(self.home) + os.pathsep + os.environ['PATH'], SHELL='/bin/sh',
                   COCKPIT_OWNER_RECEIPT_DIR=str(assignment.receipts))
        env.pop('INVOCATION_ID', None)  # Use only subprocesses owned by this fixture.
        with ExitStack() as stack:
            def spawn(code, *args):
                proc = subprocess.Popen([sys.executable, '-c', code, *args], env=env, stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, text=True)
                stack.callback(proc.stdin.close)
                stack.callback(proc.stdout.close)
                stack.callback(proc.wait)
                stack.callback(proc.kill)
                return proc
            listener = stack.enter_context(socket.socket(socket.AF_UNIX))
            listener.bind(str(self.home / 'ready'))
            listener.listen()
            listener.settimeout(15)
            worker = spawn(worker_code)
            custody._bind(assignment, self.frame(worker)['scope'], self.context)
            worker.stdin.write('exec ' + shlex.join([sys.executable, str(script), str(self.home / 'ready')]) + '\n')
            worker.stdin.flush()
            jobs = {}
            if foreground:
                self.assertEqual(worker.stdout.readline().strip(), '7')
            for _ in range(1 if foreground else 2):
                sock = stack.enter_context(listener.accept()[0])
                sock.settimeout(15)
                if foreground:
                    sock.sendall(b'r')
                with sock.makefile('rb') as reader:
                    label, pid, receipt = reader.readline().decode().split()
                jobs[label] = int(pid), receipt, sock
            first = spawn(owner_code, str(self.home))
            self.assertEqual(first.stdout.readline().strip(), str(worker.pid))
            worker.kill()
            worker.wait()
            job_pids = {job[0] for job in jobs.values()}
            self.assertIn(first.stdout.readline().strip(), {str(pid) for pid in job_pids},
                          'the owner must wait for a persistent shell before closing')
            first.kill()
            first.wait()
            successor = spawn(owner_code, str(self.home))
            # A new owner reopens the durable sealed job set after the interpreter is gone.
            pid = int(successor.stdout.readline())
            self.assertIn(pid, job_pids)
            job_sockets = {value[0]: value[2] for value in jobs.values()}
            for position in range(len(jobs)):
                if position:
                    pid = int(successor.stdout.readline())
                self.assertFalse((self.home / 'closed').exists())
                sock = job_sockets.pop(pid)
                sock.sendall(b'x')
                self.assertEqual(sock.recv(128), b'still here')
                sock.close()
            self.assertEqual(successor.wait(timeout=15), 0)
            if foreground:
                self.assertEqual(jobs['orphan'][1], str(assignment.receipts))
            else:
                self.assertEqual(jobs['direct'][1], str(assignment.receipts))
                self.assertEqual(jobs['delegated'][1], '-')
            self.assertEqual((self.home / 'closed').read_text().splitlines(),
                             ['close-owned', '--receipt-dir', str(assignment.receipts)])

    async def test_managed_gateway_dispatches_closer_in_an_independent_user_scope(self):
        from tools import process_registry as registry
        assignment = self.prepare()
        with (patch.dict(os.environ, INVOCATION_ID='fixture'),
              patch.object(registry, '_is_supervised_gateway_process', return_value=True),
              patch.object(registry, '_systemd_run_user_scope_available', return_value=True),
              patch('shutil.which', return_value='/fixture/systemd-run'),
              patch.object(asyncio, 'create_subprocess_exec', new_callable=AsyncMock) as spawn):
            spawn.return_value.wait.return_value = 0
            await custody._run_close_job(assignment)
        argv = spawn.await_args.args
        self.assertEqual(argv[:3], ('/fixture/systemd-run', '--user', '--scope'))
        self.assertTrue(argv[argv.index('--unit') + 1].startswith('hermes-worker-close-'))
        self.assertEqual(argv[argv.index('--') + 1:],
                         (sys.executable, '-m', 'gateway.session_kanban_cockpits', str(assignment.receipts)))

    def test_busy_closer_outlives_gateway_and_exit_three_is_kept_for_the_owner(self):
        self.check_recovered_closer(interrupt_closer=False)

    def test_killed_closer_and_cli_recover_the_same_receipt_and_keep_the_owner_refusal(self):
        self.check_recovered_closer(interrupt_closer=True)

    def check_recovered_closer(self, *, interrupt_closer):
        from contextlib import ExitStack
        import socket
        from contextlib import closing

        assignment = self.prepare()
        cli = self.home / 'cockpit'
        cli.write_text(f'#!{sys.executable}\n' + """
import os, socket, sys
from pathlib import Path
home = Path(os.environ['HOME'])
with (home / 'calls').open('a') as calls:
    print(sys.argv[1:], file=calls)
if (home / 'calls').read_text().count('close-owned') == 1:
    with socket.socket(socket.AF_UNIX) as sock:
        sock.connect(str(home / 'busy'))
        sock.sendall(str(os.getpgrp()).encode() + b'\\n')
        sock.recv(1)
print('member retained: unpublished work', flush=True)
sys.exit(3)
""")
        cli.chmod(0o700)
        env = dict(os.environ, HOME=str(self.home), PATH=str(self.home) + os.pathsep + os.environ['PATH'])
        owner = """
import asyncio, sys
from gateway import session_kanban_cockpits as custody
async def run():
    await custody.recover(sys.argv[1])
    await asyncio.gather(*custody._active)
asyncio.run(run())
"""
        env.pop('INVOCATION_ID', None)  # Use only subprocesses owned by this fixture.
        with ExitStack() as stack:
            listener = stack.enter_context(socket.socket(socket.AF_UNIX))
            listener.bind(str(self.home / 'busy'))
            listener.listen()
            listener.settimeout(15)
            def start():
                proc = subprocess.Popen([sys.executable, '-c', owner, str(self.home)], env=env)
                stack.callback(proc.wait)
                stack.callback(proc.kill)
                return proc
            previous = start()
            sock = stack.enter_context(listener.accept()[0])
            with sock.makefile('rb') as ready:
                close_group = int(ready.readline())
            previous.kill()
            previous.wait()
            if interrupt_closer:
                import signal
                self.assertNotEqual(close_group, os.getpgrp())
                os.killpg(close_group, signal.SIGKILL)
                self.assertEqual(sock.recv(1), b'')
                self.assertEqual(custody._pending(assignment.root), [assignment])
            successor = start()
            if not interrupt_closer:
                sock.sendall(b'x')
            self.assertEqual(successor.wait(timeout=15), 0)
            self.assertEqual(start().wait(timeout=15), 0)
        expected = repr(['close-owned', '--receipt-dir', str(assignment.receipts)])
        self.assertEqual((self.home / 'calls').read_text().splitlines(), [expected] * (2 if interrupt_closer else 1))
        self.assertEqual(custody._pending(assignment.root), [])
        with closing(assignment.connect()) as conn:
            self.assertEqual(conn.execute('SELECT nonce FROM refused').fetchall(), [(assignment.nonce,)])
        self.assertIn('member retained: unpublished work',
                      (assignment.root / (assignment.nonce + '.close-report')).read_text())

    def guard_restart(self, timing):
        import sqlite3
        import time
        import shlex
        from hermes_cli.kanban_db_connect import init_db
        from tools.process_registry import ProcessRegistry, _checkpoint_path
        from tools.process_registry_output_log import recorded_exit_code

        board = self.home / 'board.db'
        init_db(board)
        with sqlite3.connect(board) as conn:
            conn.execute("INSERT INTO task_runs(id,task_id,status,started_at) VALUES(7,'landing','running',0)")
        fifo = self.home / 'release'
        os.mkfifo(fifo)
        # O_RDWR lets the fixture release a surviving child, even on an assertion failure.
        gate = os.open(fifo, os.O_RDWR)
        self.addCleanup(os.close, gate)
        self.addCleanup(os.write, gate, b'go\n')
        code = """
import json, os, sys
from tools.process_registry import ProcessRegistry
registry = ProcessRegistry()
if sys.argv[2] in ('before-spawn', 'after-spawn'):
    import signal
    spawn = registry._spawn_job
    def interrupt(session, argv, *args, **kw):
        if sys.argv[2] == 'after-spawn':
            # Hold the exec chain inside its scope, immediately before its own confirmation.
            at = argv.index('confirm') - 4
            gate = ['sh', '-c', ': > "$1"; read ack < "$2"; shift 2; exec "$@"', 'admission',
                    sys.argv[3], sys.argv[4]]
            spawn(session, argv[:at] + ['/bin/sh', *gate[1:]] + argv[at:], *args, **kw)
        print('boundary', flush=True)
        signal.pause()
    registry._spawn_job = interrupt
guard = registry.spawn_local(sys.argv[1], persist_on_release=True, owner_task_id='guard')
ordinary = registry.spawn_local(sys.argv[1], owner_task_id='ordinary')
from agent.delegation_context import delegated_child_context
with delegated_child_context():
    delegated = registry.spawn_local(sys.argv[1], persist_on_release=True, owner_task_id='delegate')
guard.notify_on_complete = True
from tools.terminal_tool_background import _register_completion_watcher
_register_completion_watcher(registry, guard, guard.session_key)
killed = registry.kill_all(source='gateway_shutdown')
print(json.dumps([guard.id, [ordinary.pid, delegated.pid], killed]), flush=True)
os._exit(0)
"""
        env = dict(os.environ, HERMES_HOME=str(self.home), HOME=str(self.home),
                   HERMES_SESSION_SOURCE='kanban', HERMES_KANBAN_TASK='landing',
                   HERMES_KANBAN_RUN_ID='7', HERMES_KANBAN_DB=str(board))
        ready = self.home / "ready"
        command = f""": > {shlex.quote(str(ready))}; read reply < {shlex.quote(str(fifo))}; echo finished; exec /bin/sh -c 'exit 17'"""
        with patch.dict(os.environ, env):
            checkpoint = _checkpoint_path()
            args = [sys.executable, '-c', code, command, timing, str(ready), str(fifo)]
            if timing in ('before-spawn', 'after-spawn'):
                with subprocess.Popen(args, env=env, stdout=subprocess.PIPE, text=True) as owner:
                    try:
                        self.assertEqual(owner.stdout.readline().strip(), "boundary")
                        if timing == 'after-spawn':
                            deadline = time.monotonic() + 15
                            while not ready.exists():
                                self.assertLess(time.monotonic(), deadline)
                                time.sleep(0.02)
                    finally:
                        owner.kill()
                    owner.wait(timeout=15)
                [entry] = json.loads(checkpoint.read_text())
                guard = entry['session_id']
                self.assertEqual(entry['guard_launch'], 'identified' if timing == 'after-spawn' else 'prepared')
            else:
                proc = subprocess.run(args, env=env, check=True, stdout=subprocess.PIPE, text=True, timeout=40)
                guard, stopped, killed = json.loads(proc.stdout)
                self.assertEqual(killed, len(stopped))
                for pid in stopped:
                    self.assertFalse(ProcessRegistry._is_host_pid_alive(pid))
                deadline = time.monotonic() + 15
                while True:
                    [entry] = json.loads(checkpoint.read_text())
                    if entry.get('guard_launch') == 'confirmed':
                        break
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.02)
            self.assertEqual((entry['session_id'], entry['guard_owner']['run']), (guard, 7))
            self.assertEqual(ProcessRegistry._is_host_pid_alive(entry['pid']), timing != 'before-spawn')
            if timing in ('downtime', 'killed'):
                if timing == 'killed':
                    import signal
                    os.kill(entry['pid'], signal.SIGKILL)
                else:
                    os.write(gate, b'done\n')
                limit = time.monotonic() + 10
                while ProcessRegistry._is_host_pid_alive(entry['pid']):
                    self.assertLess(time.monotonic(), limit)
                    time.sleep(0.02)
                self.assertEqual(recorded_exit_code(entry['output_log']), None if timing == 'killed' else 17)
            if timing in ('reused', 'wrong-scope'):
                if timing == 'reused':
                    entry['host_start_time'] += 1
                else:
                    entry['systemd_unit'] = 'hermes-test-another.scope'
                checkpoint.write_text(json.dumps([entry]))
            registry = ProcessRegistry()
            adopted = registry.recover_from_checkpoint()
            self.assertEqual(adopted, int(timing in ('live', 'after-spawn')))
            if timing not in ('before-spawn', 'after-spawn'):
                self.assertEqual(registry.pending_watchers[0]['session_id'], guard)
            if timing == 'after-spawn':
                os.write(gate, b'admit\n')
            if timing in ('live', 'after-spawn'):
                os.write(gate, b'done\n')
            session = registry.get(guard)
            self.assertTrue(session._completion_event.wait(15))
            if timing in ('reused', 'wrong-scope'):
                self.assertIsNone(session.pid)
                os.kill(entry['pid'], 0)
            self.assertEqual(session.exit_code, -1 if timing in ('reused', 'killed', 'wrong-scope', 'before-spawn') else 17)
            self.assertEqual(session.completion_reason, 'lost' if timing in ('reused', 'killed', 'wrong-scope', 'before-spawn') else 'exited')
            ProcessRegistry().recover_from_checkpoint()
            with sqlite3.connect(board) as conn:
                events = conn.execute("SELECT task_id,run_id,payload FROM task_events WHERE kind='terminal_finished'").fetchall()
            self.assertEqual([(card, run, json.loads(payload)['exit_code']) for card, run, payload in events],
                             [('landing', 7, session.exit_code)])
            self.assertEqual(json.loads(events[0][2])['process'], guard)

    def test_registered_guard_survives_shutdown_and_reports_to_its_run(self):
        self.guard_restart('live')

    def test_guard_finishing_during_downtime_keeps_its_nonzero_exit(self):
        self.guard_restart('downtime')

    def test_recycled_guard_pid_is_never_adopted_or_signalled(self):
        self.guard_restart('reused')

    def test_guard_killed_without_an_exit_file_is_reported_lost(self):
        self.guard_restart('killed')

    def test_matching_pid_outside_the_registered_scope_is_not_adopted(self):
        self.guard_restart('wrong-scope')

    def test_owner_killed_after_spawn_before_registry_tracking(self):
        self.guard_restart('after-spawn')

    def test_owner_killed_after_intent_before_spawn_records_loss(self):
        self.guard_restart('before-spawn')
