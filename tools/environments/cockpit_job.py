"""Register the actual local terminal process before it executes the shell."""
import os
from pathlib import Path
import sqlite3
import sys
from contextlib import closing

JOBS_TABLE = """CREATE TABLE IF NOT EXISTS terminal_jobs (
    nonce TEXT NOT NULL, boot TEXT NOT NULL, pid INTEGER NOT NULL, birth REAL NOT NULL,
    scope_events TEXT, scope_inode INTEGER, PRIMARY KEY(nonce, boot, pid, birth)
)"""


def job_argv(argv, scope=''):
    # An in-process delegate can use its worker's files without owning its receipt.
    from agent.delegation_context import COCKPIT_OWNER_ENV
    receipt = os.environ.get(COCKPIT_OWNER_ENV)
    if not receipt or not os.environ.get('HERMES_KANBAN_TASK'):
        return argv
    return [sys.executable, __file__, receipt, scope, *argv]


def _scope_events(scope):
    if scope:
        for row in Path('/proc/self/cgroup').read_text().splitlines():
            if row.startswith('0::'):
                group = Path(row[3:])
                if group.name == scope and '..' not in group.parts:
                    events = Path('/sys/fs/cgroup') / group.relative_to('/') / 'cgroup.events'
                    return str(events), events.stat().st_ino
        raise RuntimeError(f'Kanban terminal did not enter its assigned scope {scope}')
    return None, None


def exec_registered(receipt, scope, argv):
    from hermes_cli.process_identity import worker_birth
    import psutil
    path = Path(receipt)
    pid = os.getpid()
    birth = worker_birth(psutil.Process(pid))
    events, inode = _scope_events(scope)
    # Starting user code and sealing the job set are ordered by one SQLite write lock.
    with closing(sqlite3.connect((path.parent / 'pending.sqlite3').as_uri() + '?mode=rw', uri=True)) as conn, conn:
        result = conn.execute("INSERT INTO terminal_jobs SELECT nonce,boot,?,?,?,? FROM pending "
                              "WHERE nonce=? AND state='bound'", (pid, birth, events, inode, path.name))
        if result.rowcount != 1:
            raise RuntimeError('Kanban terminal launch was fenced before exec')
    os.execv(argv[0], argv)


if __name__ == '__main__':
    exec_registered(sys.argv[1], sys.argv[2], sys.argv[3:])
