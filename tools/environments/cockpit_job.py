"""Register the actual local terminal process before it executes the shell."""
import os
from pathlib import Path
import sqlite3
import signal
import struct
import sys
from contextlib import closing

JOBS_TABLE = """CREATE TABLE IF NOT EXISTS terminal_jobs (
    nonce TEXT NOT NULL, boot TEXT NOT NULL, pid INTEGER NOT NULL, birth REAL NOT NULL,
    scope_events TEXT, scope_inode INTEGER, PRIMARY KEY(nonce, boot, pid, birth)
)"""

TREES_TABLE = """CREATE TABLE IF NOT EXISTS outstanding_trees (
    nonce TEXT NOT NULL, boot TEXT NOT NULL, pid INTEGER NOT NULL, birth REAL NOT NULL,
    PRIMARY KEY(nonce,boot,pid,birth)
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


def _connect(path):
    return sqlite3.connect((path.parent / 'pending.sqlite3').as_uri() + '?mode=rw', uri=True)


def _register(path, scope):
    from hermes_cli.process_identity import worker_birth
    import psutil
    pid = os.getpid()
    birth = worker_birth(psutil.Process(pid))
    events, inode = _scope_events(scope)
    # Starting user code and sealing the job set are ordered by one SQLite write lock.
    with closing(_connect(path)) as conn, conn:
        result = conn.execute("INSERT INTO terminal_jobs SELECT nonce,boot,?,?,?,? FROM pending "
                              "WHERE nonce=? AND state='bound'", (pid, birth, events, inode, path.name))
        if result.rowcount != 1:
            raise RuntimeError('Kanban terminal launch was fenced before exec')
        if not scope:
            conn.execute(TREES_TABLE)
            conn.execute("INSERT INTO outstanding_trees SELECT nonce,boot,pid,birth FROM terminal_jobs "
                         "WHERE nonce=? AND pid=? AND birth=?", (path.name, pid, birth))
    return pid, birth


def _run_tree(path, argv, group, status_fd):
    """Adopt orphaned descendants without making the caller wait for them at shell exit."""
    import ctypes
    os.setpgid(0, 0)
    # PR_SET_CHILD_SUBREAPER makes even a double fork in a new session observable by waitpid.
    if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0):
        raise OSError(ctypes.get_errno(), 'could not become a terminal child subreaper')
    pid, birth = _register(path, '')
    shell = os.fork()
    if shell == 0:
        os.setpgid(0, group)
        os.close(status_fd)
        os.execv(argv[0], argv)
    # Only the shell inherits terminal IO and the foreground secret handoff descriptors.
    os.closerange(0, status_fd)
    os.closerange(status_fd + 1, os.sysconf('SC_OPEN_MAX'))
    status = os.waitpid(shell, 0)[1]
    try:
        os.write(status_fd, struct.pack('i', status))
    except BrokenPipeError:
        pass  # The caller exited; the subreaper still owes the whole descendant tree.
    os.close(status_fd)
    while True:
        try:
            os.waitpid(-1, 0)
        except ChildProcessError:
            break
    with closing(_connect(path)) as conn, conn:
        conn.execute('DELETE FROM outstanding_trees WHERE nonce=? AND pid=? AND birth=?', (path.name, pid, birth))
    os._exit(0)


def exec_registered(receipt, scope, argv):
    path = Path(receipt)
    if scope:
        _register(path, scope)
        os.execv(argv[0], argv)
    group = os.getpgrp()
    reader, writer = os.pipe()
    if os.fork() == 0:
        os.close(reader)
        _run_tree(path, argv, group, writer)
    os.close(writer)
    data = os.read(reader, struct.calcsize('i'))
    if not data:
        raise RuntimeError('terminal subreaper exited before reporting shell status')
    code = os.waitstatus_to_exitcode(struct.unpack('i', data)[0])
    if code < 0:
        sig = -code
        if sig != signal.SIGKILL:
            signal.signal(sig, signal.SIG_DFL)
        os.kill(os.getpid(), sig)
    os._exit(code & 255)


if __name__ == '__main__':
    exec_registered(sys.argv[1], sys.argv[2], sys.argv[3:])
