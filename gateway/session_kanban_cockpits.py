"""Keep each Kanban execution's cockpit receipt until the tool confirms closure."""
import asyncio
from contextlib import closing
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import sqlite3
import subprocess
import uuid

import psutil

from hermes_cli.process_identity import worker_birth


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
        conn.execute("UPDATE pending SET state='closing' WHERE nonce=? AND state='starting'", (assignment.nonce,))
        return conn.execute("SELECT state,boot,pid,birth FROM pending WHERE nonce=? AND (state='closing' OR ?)",
                            (assignment.nonce, not starting_only)).fetchone()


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


def _close(assignment):
    subprocess.run(['cockpit', 'close-owned', '--receipt-dir', str(assignment.receipts)], check=True)
    with closing(assignment.connect()) as conn, conn:
        conn.execute('DELETE FROM pending WHERE nonce=?', (assignment.nonce,))


async def on_exit(assignment, *, starting_only=False):
    try:
        row = await asyncio.to_thread(_fence_or_identity, assignment, starting_only)
        if row is None:
            return
        state, boot, pid, birth = row
        if state == 'bound':
            await _wait_for_exit(boot, pid, birth)
        await asyncio.to_thread(_close, assignment)
    except Exception:
        logger.exception('Kanban cockpit closure remains pending for %s', assignment.receipts)


def _watch(assignment):
    task = asyncio.create_task(on_exit(assignment))
    _active.add(task)
    task.add_done_callback(_active.discard)


async def before_bootstrap(assignment, frame):
    policy = frame["policy"]
    context = json.loads(policy["kanban_json"])
    await asyncio.to_thread(_bind, assignment, frame["scope"], context)
    _watch(assignment)
    context['cockpit_owner_receipt_dir'] = str(assignment.receipts)
    policy['kanban_json'] = json.dumps(context)


async def recover(home):
    if Path(home).is_absolute():
        for assignment in await asyncio.to_thread(_pending, Path(home) / 'kanban-cockpits'):
            _watch(assignment)
