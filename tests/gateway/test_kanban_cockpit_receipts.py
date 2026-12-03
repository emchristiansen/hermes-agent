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
from unittest.mock import patch

import psutil

from agent.delegation_context import COCKPIT_OWNER_ENV
from gateway import session_kanban, session_kanban_cockpits as custody
from hermes_cli.process_identity import worker_birth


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
            close.assert_called_once_with(['cockpit', 'close-owned', '--receipt-dir', str(paths[0])], check=True)
            self.assertFalse(running[paths[1]].done())
            self.assertEqual([r.receipts for r in custody._pending(registrations[0].root)], [paths[1]])
            next_worker.stdin.close()
            await running[paths[1]]
        self.assertEqual(custody._pending(registrations[0].root), [])

    async def test_refusal_survives_recovery_and_retries_the_same_receipt(self):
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
            close.assert_called_once_with(['cockpit', 'close-owned', '--receipt-dir', str(assignment.receipts)], check=True)
        self.assertEqual(custody._pending(assignment.root), [])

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
        self.assertEqual(close.call_count, 1)
        self.assertEqual(custody._pending(self.home / "kanban-cockpits"), [])

    def test_another_run_cannot_bind_a_prepared_receipt(self):
        assignment = self.prepare()
        with self.assertRaisesRegex(RuntimeError, "fenced"):
            custody._bind(assignment, self.frame(self.worker())["scope"], dict(self.context, run_id=8))

    async def test_recovered_empty_launch_fences_late_bootstrap(self):
        assignment = self.prepare()
        frame = self.frame(self.worker())
        self.assertFalse(assignment.receipts.exists())
        with patch.object(custody.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "cockpit")) as close:
            with self.assertLogs(custody.logger, "ERROR"):
                await custody.on_exit(assignment, starting_only=True)
            close.assert_called_once_with(["cockpit", "close-owned", "--receipt-dir", str(assignment.receipts)], check=True)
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
            with patch.object(session_kanban, '_watch_submitter'):
                bind()
                self.assertEqual(_make_run_env({})[COCKPIT_OWNER_ENV], receipt)
                context['claim_lock'] = 'expired'
                with self.assertRaises(AuthorityRefusal):
                    bind()
                self.assertNotIn(COCKPIT_OWNER_ENV, os.environ)
