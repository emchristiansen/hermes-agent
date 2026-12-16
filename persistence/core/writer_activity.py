"""Process-local writer activity observed by the gateway liveness watchdog."""

import threading
import time
from contextlib import contextmanager

# In-process active writer registry: lets the gateway liveness watchdog tell a busy,
# progressing state.db writer apart from a genuinely wedged event loop without touching SQLite.
_active_writers_lock = threading.Lock()
_active_writers: dict[int, tuple[str, str, str, float]] = {}
_writer_activity_seq = 0
# A waiter exists only for the duration of a contended acquisition.
_waiters = {}


@contextmanager
def waiting_for_writer(lock):
    ident = threading.get_ident()
    with _active_writers_lock:
        _waiters[ident] = (lock, object(), 0)
    try:
        yield
    finally:
        with _active_writers_lock:
            del _waiters[ident]


def writer_wait_progress(ident):
    with _active_writers_lock:
        wait = _waiters.get(ident)
        return wait[1:] if wait else None


def writer_status() -> tuple[int, bool]:
    """Return the acquisition/release sequence and whether any mutex is held."""
    with _active_writers_lock:
        return _writer_activity_seq, bool(_active_writers)


def active_writer_snapshot() -> list[dict[str, object]]:
    """Currently held in-process state.db writer mutexes (code locations and elapsed time only)."""
    now = time.monotonic()
    with _active_writers_lock:
        items = list(_active_writers.values())
    return [
        {"thread": thread_name, "db": db_name, "site": site_desc, "held_s": round(max(0.0, now - since), 3)}
        for thread_name, db_name, site_desc, since in items
    ]


@contextmanager
def record_writer(lock, thread_name, db_name, site, acquired_at):
    global _writer_activity_seq
    with _active_writers_lock:
        _active_writers[id(lock)] = (thread_name, db_name, site, acquired_at)
        _writer_activity_seq += 1
    try:
        yield
    finally:
        with _active_writers_lock:
            for ident, (wanted, attempt, releases) in _waiters.items():
                if wanted is lock:
                    _waiters[ident] = (wanted, attempt, releases + 1)
            del _active_writers[id(lock)]
            _writer_activity_seq += 1
