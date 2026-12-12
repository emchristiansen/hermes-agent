"""Keep each Kanban execution's cockpit receipt until the tool confirms closure."""
import asyncio
import errno
from contextlib import closing
from dataclasses import dataclass
import json
import logging
import os
import select
from pathlib import Path
import sqlite3
import subprocess
import sys
import uuid

import psutil

from hermes_cli.process_identity import worker_birth
from tools.environments.cockpit_job import JOBS_TABLE, TREES_TABLE


logger = logging.getLogger(__name__)
_active = set()
_SCHEMA = """CREATE TABLE IF NOT EXISTS pending (
    nonce TEXT PRIMARY KEY, board_db TEXT NOT NULL, task TEXT NOT NULL, run INTEGER NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('starting','bound','closing')),
    execution TEXT, boot TEXT, pid INTEGER, birth REAL
)"""


@dataclass(frozen=True)
class Assignment:
    root: Path
    nonce: str

    @property
    def receipts(self):
        return self.root / self.nonce

    def connect(self):
        return sqlite3.connect(self.root / 'pending.sqlite3')


def _boot():
    return Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def prepare(home, policy):
    if not hasattr(os, 'pidfd_open'):
        return None
    context = json.loads(policy.kanban_json)
    home = Path(home)
    root = (home / "kanban-cockpits").resolve()
    if not home.is_absolute() or root.is_relative_to((Path.home() / "cockpits").resolve()):
        raise ValueError("Kanban cockpit receipts require an absolute profile home outside the cockpit tree")
    root.mkdir(mode=0o700, exist_ok=True)
    assignment = Assignment(root, uuid.uuid4().hex)
    with closing(assignment.connect()) as conn, conn:
        conn.execute(_SCHEMA)
        conn.execute(JOBS_TABLE)
        conn.execute(TREES_TABLE)
        conn.execute("INSERT INTO pending (nonce,board_db,task,run,state) VALUES (?,?,?,?,'starting')",
                     (assignment.nonce, context['db'], context['task_id'], context['run_id']))
    return assignment


def _bind(assignment, scope, context):
    with closing(assignment.connect()) as conn, conn:
        updated = conn.execute("UPDATE pending SET state='bound', execution=?,boot=?,pid=?,birth=? "
                               "WHERE nonce=? AND state='starting' AND board_db=? AND task=? AND run=?",
                               (scope['execution_id'], _boot(), scope['pid'], scope['birth'], assignment.nonce,
                                context['db'], context['task_id'], context['run_id']))
        if updated.rowcount != 1:
            raise RuntimeError('Kanban cockpit registration was fenced before bootstrap')


def _pending(root):
    journal = root / 'pending.sqlite3'
    if not journal.exists():
        return []
    with closing(sqlite3.connect(journal)) as conn:
        conn.execute(_SCHEMA)
        return [Assignment(root, nonce) for nonce, in conn.execute('SELECT nonce FROM pending')]


def _fence_or_identity(assignment, starting_only):
    # Recovery must win this compare-and-set before closing an attempt that might still bootstrap.
    with closing(assignment.connect()) as conn, conn:
        updated = conn.execute("UPDATE pending SET state='closing' WHERE nonce=? AND state='starting'", (assignment.nonce,))
        if starting_only and not updated.rowcount:
            return None
        return conn.execute("SELECT state,boot,pid,birth FROM pending WHERE nonce=?", (assignment.nonce,)).fetchone()


def _pidfd(boot, pid, birth):
    if _boot() != boot:
        return None
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        return None
    try:
        if worker_birth(psutil.Process(pid)) == birth:
            return fd
    except psutil.NoSuchProcess:
        pass
    except BaseException:
        os.close(fd)
        raise
    os.close(fd)
    return None


async def _wait_for_exit(boot, pid, birth):
    fd = _pidfd(boot, pid, birth)
    if fd is None:
        return
    loop = asyncio.get_running_loop()
    ended = asyncio.Event()
    try:
        loop.add_reader(fd, ended.set)
        await ended.wait()
    finally:
        loop.remove_reader(fd)
        os.close(fd)


def _seal_and_jobs(assignment):
    with closing(assignment.connect()) as conn, conn:
        conn.execute("UPDATE pending SET state='closing' WHERE nonce=?", (assignment.nonce,))
        conn.execute(JOBS_TABLE)
        return conn.execute("SELECT boot,pid,birth,scope_events,scope_inode FROM terminal_jobs WHERE nonce=?",
                            (assignment.nonce,)).fetchall()


async def _wait_for_scope(path, inode):
    # A scoped shell can exit before its last background child.
    try:
        events = open(path, 'rb', buffering=0)
    except FileNotFoundError:
        return
    with events, select.epoll() as poll:
        if os.fstat(events.fileno()).st_ino != inode:
            return
        poll.register(events, select.EPOLLPRI)
        loop = asyncio.get_running_loop()
        changed = asyncio.Event()
        loop.add_reader(poll.fileno(), changed.set)
        try:
            while True:
                poll.poll(0)
                changed.clear()
                try:
                    data = os.pread(events.fileno(), 4096, 0)
                except OSError as exc:
                    if exc.errno == errno.ENODEV:
                        return
                    raise
                fields = dict(line.split() for line in data.splitlines())
                if fields[b'populated'] == b'0':
                    return
                await changed.wait()
        finally:
            loop.remove_reader(poll.fileno())


def _close(assignment):
    import fcntl
    report = assignment.root / (assignment.nonce + '.close-report')
    with report.open('ab') as output, closing(assignment.connect()) as conn:
        # Only duplicate Hermes closers share this lock; cockpit owns both checkout locks.
        fcntl.flock(output, fcntl.LOCK_EX)
        if not conn.execute("SELECT 1 FROM pending WHERE nonce=? AND state='closing'", (assignment.nonce,)).fetchone():
            return
        conn.execute(TREES_TABLE)
        if conn.execute("SELECT 1 FROM outstanding_trees WHERE nonce=? AND boot=?",
                        (assignment.nonce, _boot())).fetchone():
            raise RuntimeError(f'Terminal subreaper lost before its descendants exited for {assignment.receipts}')
        try:
            subprocess.run(['cockpit', 'close-owned', '--receipt-dir', str(assignment.receipts)],
                           stdout=output, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as exc:
            if exc.returncode != 3:
                logger.error("Cockpit close failed; retry is pending for %s (see %s)", assignment.receipts, report)
                raise
            output.flush()
            os.fsync(output.fileno())
            with conn:
                conn.execute('CREATE TABLE IF NOT EXISTS refused AS SELECT * FROM pending WHERE 0')
                conn.execute('INSERT INTO refused SELECT * FROM pending WHERE nonce=?', (assignment.nonce,))
                conn.execute('DELETE FROM terminal_jobs WHERE nonce=?', (assignment.nonce,))
                conn.execute('DELETE FROM outstanding_trees WHERE nonce=?', (assignment.nonce,))
                conn.execute('DELETE FROM pending WHERE nonce=?', (assignment.nonce,))
            logger.warning("Cockpit requires owner action for %s (see %s)", assignment.receipts, report)
            return
        with conn:
            conn.execute('DELETE FROM terminal_jobs WHERE nonce=?', (assignment.nonce,))
            conn.execute('DELETE FROM outstanding_trees WHERE nonce=?', (assignment.nonce,))
            conn.execute('DELETE FROM pending WHERE nonce=?', (assignment.nonce,))
        report.unlink(missing_ok=True)


async def _run_close_job(assignment):
    from tools.process_registry import restart_safe_gateway_child_argv, systemd_user_bus_env
    command = [sys.executable, '-m', 'gateway.session_kanban_cockpits', str(assignment.receipts)]
    dispatch = await asyncio.to_thread(restart_safe_gateway_child_argv, command,
                                       unit_suffix='close-' + uuid.uuid4().hex,
                                       require_restart_safe_scope=True, outlives_parent=True)
    if dispatch.mode == 'degraded':
        raise RuntimeError(f'A restart-safe cockpit closer scope is unavailable for {assignment.receipts}')
    proc = await asyncio.create_subprocess_exec(
        *dispatch.argv, env=systemd_user_bus_env() if dispatch.mode == 'scoped' else None,
        stdin=subprocess.DEVNULL, start_new_session=True)
    if await proc.wait():
        raise RuntimeError(f'Cockpit closer exited {proc.returncode} for {assignment.receipts}')


async def on_exit(assignment, *, starting_only=False):
    try:
        row = await asyncio.to_thread(_fence_or_identity, assignment, starting_only)
        if row is None:
            return
        state, boot, pid, birth = row
        if state == 'bound':
            await _wait_for_exit(boot, pid, birth)
        for boot, pid, birth, events, inode in await asyncio.to_thread(_seal_and_jobs, assignment):
            await _wait_for_exit(boot, pid, birth)
            if events and boot == _boot():
                await _wait_for_scope(events, inode)
        await _run_close_job(assignment)
    except Exception:
        logger.exception('Kanban cockpit closure remains pending for %s', assignment.receipts)


def _watch(assignment, *, starting_only=False):
    task = asyncio.create_task(on_exit(assignment, starting_only=starting_only))
    _active.add(task)
    task.add_done_callback(_active.discard)


async def before_bootstrap(assignment, frame):
    policy = frame["policy"]
    context = json.loads(policy["kanban_json"])
    await asyncio.to_thread(_bind, assignment, frame["scope"], context)
    _watch(assignment)
    context['cockpit_owner_receipt_dir'] = str(assignment.receipts)
    policy['kanban_json'] = json.dumps(context)


async def recover(home, *, deferred=None):
    if not Path(home).is_absolute():
        return
    # Snapshot before any new assignments can be issued. Their own bootstrap starts a watcher.
    assignments = await asyncio.to_thread(_pending, Path(home) / 'kanban-cockpits')
    if deferred is None:
        watch_pending(assignments)
    else:
        deferred.extend(assignments)


def watch_pending(assignments):
    for assignment in assignments:
        _watch(assignment)


if __name__ == '__main__':
    receipts = Path(sys.argv[1])
    _close(Assignment(receipts.parent, receipts.name))
