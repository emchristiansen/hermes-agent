"""SessionDB write phases: local mutex patience and post-commit maintenance."""
from contextlib import contextmanager
from dataclasses import dataclass
import asyncio
import weakref
import logging
import sqlite3
import sys
import threading
import time
from persistence.core.writer_activity import record_writer, waiting_for_writer

logger = logging.getLogger("hermes_state")

# One holder line per database per window: under a real stall every queued writer times out at
# once, and N identical lines would bury the one that names the holder.
_OWNER_LOG_INTERVAL_S = 30.0
_owner_log_lock = threading.Lock()
_owner_logged_at: dict[str, float] = {}

class WriterMutexTimeout(sqlite3.OperationalError):
    """The local writer is busy, not a damaged database or a provider failure.

    Carries SQLITE_BUSY so every caller that retries or defers on lock contention
    (``is_sqlite_lock_error``, ``classify_persistence_error`` -> ``"locked"``) treats it the same
    way; the type and the ``in-process`` wording tell it apart from a foreign SQLite writer, which
    surfaces as the ``another Hermes process held the state.db write lock`` error instead."""

    def __init__(self, message: str):
        super().__init__(message)
        self.sqlite_errorcode = sqlite3.SQLITE_BUSY
        self.sqlite_errorname = "SQLITE_BUSY"


_WRAPPER_NAMES = frozenset({"_write_sql", "_write_rowcount"})


def write_site(fn):
    """Where this write comes from, as code objects (no frame: locals are never retained): the
    caller of ``_execute_write`` (or of the generic ``_write_sql``/``_write_rowcount`` wrappers)
    and the write callback. Formatted only when a waiter has to name the holder."""
    caller = None
    try:
        frame = sys._getframe(2)  # 0: here, 1: _execute_write, 2: its caller
        if frame.f_code.co_name in _WRAPPER_NAMES and frame.f_back is not None:
            frame = frame.f_back
        caller = frame.f_code
    except ValueError:  # call stack shallower than expected: the callback alone names the write
        frame = None
    finally:
        frame = None
    return caller, getattr(fn, "__code__", None)


def _describe_code(code) -> str:
    module = (getattr(code, "co_filename", "") or "?").rsplit("/", 1)[-1].removesuffix(".py")
    return f"{module}:{getattr(code, 'co_qualname', None) or getattr(code, 'co_name', '?')}"


def describe_site(site) -> str:
    """``module:qualname`` of the recorded caller (and callback): code locations, never arguments."""
    if isinstance(site, str):
        return site or "?"
    if not isinstance(site, tuple):
        return "?"
    caller, callback = site
    parts = [_describe_code(code) for code in (caller, callback) if code is not None]
    return " -> ".join(parts) or "?"


class GatewayLoopWrite(AssertionError):
    """A gateway test attempted synchronous state persistence on its event loop."""


_gateway_thread = threading.local()
_gateway_loop_violations: list[str] = []


def register_gateway_loop(loop):
    from .guard import _in_test_context
    if _in_test_context():
        _gateway_thread.loop = weakref.ref(loop)


class WriterMutexReentered(RuntimeError):
    """The thread that holds the writer mutex asked for it again: a programming error that would
    otherwise wait forever on itself. Raised at once; it is not contention and never retried."""


# A waiter with no deadline (``math.inf``: a write that must land) logs where it stands this often,
# naming the holder, so a long stall is visible while it lasts instead of only when it fails.
# Provenance: chosen 2026-12-07 by the inference engineer, equal to ``_OWNER_LOG_INTERVAL_S`` (the
# refused-waiter holder line) so both kinds of line arrive at the same cadence. Measured then: the
# writer mutex was held 25-94 s by ``apply_worker_receipt`` on a 38 GB state.db, so 30 s gives one
# to three lines per waiter for such a hold, and none for the sub-second holds of a healthy store.
# Reconsider if holds shrink below 30 s (lines would vanish) or many waiters queue at once (one line
# each per slice): count the warning's rate in the gateway journal over a day before changing it.
WRITE_PROGRESS_LOG_S = 30.0


@contextmanager
def track_writer_mutex(lock, *, db=None, site=None):
    """Acquire ``lock`` (unbounded) and register the holder in ``db._writer_owner`` and the
    in-process active-writer registry so reads served on the writer connection, WAL checkpoints,
    and maintenance are visible to both lock-contention logs and the liveness watchdog."""
    if db is not None:
        refuse_reentry(db, site)
    if not lock.acquire(blocking=False):
        with waiting_for_writer(lock):
            lock.acquire()
    try:
        with _record_writer(lock, db, site):
            yield
    finally:
        lock.release()


@contextmanager
def writer_mutex_until(lock, deadline, *, db=None, site=None, reading=False):
    """Take the writer mutex, waiting until ``deadline`` (``math.inf``: until it is free).

    A finite deadline is an observation's or a lease renewal's budget: it refuses with
    ``WriterMutexTimeout`` when it passes. An infinite one never refuses: it waits in
    ``WRITE_PROGRESS_LOG_S`` slices and logs each slice it is still waiting, naming the holder.
    With ``db``, the holder (thread name, write callback, acquire time) is recorded on
    ``db._writer_owner`` while held, so a waiter can name it. Only code locations are
    recorded: no SQL, parameters or frame locals."""
    registered = getattr(_gateway_thread, "loop", None)
    if not reading and registered is not None and (loop := registered()) is not None and loop.is_running():
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            message = f"synchronous state.db write on gateway loop from {describe_site(site)}"
            _gateway_loop_violations.append(message)
            raise GatewayLoopWrite(message)
    if db is not None:
        refuse_reentry(db, site)
    if not lock.acquire(blocking=False):
        with waiting_for_writer(lock):
            started = time.monotonic()
            while True:
                # A spent deadline still tries once without waiting, as a free mutex must never be refused.
                remaining = max(0.0, deadline - time.monotonic())
                if lock.acquire(timeout=min(remaining, WRITE_PROGRESS_LOG_S)):
                    break
                if deadline - time.monotonic() <= 0:
                    if db is not None:
                        _log_writer_owner(db, site)
                    raise WriterMutexTimeout(
                        "database is locked (in-process state.db writer mutex exceeded write patience)"
                    )
                if db is not None:
                    _log_writer_wait(db, site, time.monotonic() - started)
    try:
        with _record_writer(lock, db, site):
            yield
    finally:
        lock.release()


@contextmanager
def _record_writer(lock, db, site):
    acquired_at = time.monotonic()
    thread = threading.current_thread()
    path = getattr(db, "db_path", "state.db")
    db_name = getattr(path, "name", str(path))
    if db is not None:
        db._writer_owner = (thread.name, site, acquired_at)
        db._writer_owner_ident = thread.ident
    try:
        with record_writer(lock, thread.name, db_name, describe_site(site), acquired_at):
            yield
    finally:
        if db is not None:
            db._writer_owner = None
            db._writer_owner_ident = None


@dataclass(slots=True)
class _WriteTiming:
    began: float | None = None
    called: float | None = None
    committed: float | None = None
    rollback: float | None = None


@contextmanager
def measured_writer_mutex(db, deadline, site):
    """Attribute a slow transaction even when BEGIN, its callback or COMMIT fails."""
    timing = _WriteTiming()
    started = None
    try:
        with writer_mutex_until(db._lock, deadline, db=db, site=site):
            started = time.monotonic()
            try:
                yield timing
            finally:
                ended = time.monotonic()
    finally:
        if started is not None and ended - started >= db._SLOW_WRITE_LOG_S:
            # Close an interrupted phase at the start of rollback (or at release for a failed BEGIN).
            transaction_end = timing.committed or timing.rollback or ended
            called = timing.called or transaction_end
            began = timing.began or called
            logger.warning(
                "%s: slow write held the writer mutex %.1fs in %s: begin %.1fs, callback %.1fs, "
                "commit %.1fs, rollback %.1fs (%s)", db.db_path, ended - started, describe_site(site),
                began - started, called - began, transaction_end - called,
                ended - timing.rollback if timing.rollback is not None else 0.0,
                "committed" if timing.committed is not None else "failed",
            )


def refuse_reentry(db, site) -> None:
    """Raise ``WriterMutexReentered`` when this thread already holds *db*'s writer mutex (a write, or a
    read served on the writer connection): ``threading.Lock`` is not re-entrant, so the request would
    wait on itself for ever."""
    if getattr(db, "_writer_owner_ident", None) == threading.get_ident():
        raise WriterMutexReentered(
            f"writer mutex re-entered on its holder thread {threading.current_thread().name!r} "
            f"from {describe_site(site)}"
        )


def _log_writer_wait(db, waiter_site, waited_s) -> None:
    """One WARNING per slice for a write that waits without a deadline: still waiting, for how long,
    and who holds the mutex. Not rate-limited across waiters: each waiter's line is its own progress."""
    owner = getattr(db, "_writer_owner", None)
    if owner is None:
        holder = "an untracked holder (a checkpoint or maintenance)"
    else:
        name, site, since = owner
        holder = f"thread {name!r} in {describe_site(site)} (held for {time.monotonic() - since:.1f}s)"
    logger.warning(
        "%s: write %s on thread %r still waiting for the in-process writer mutex after %.0fs; held by %s. "
        "It waits until the mutex is free; nothing is refused.",
        getattr(getattr(db, "db_path", None), "name", "?"), describe_site(waiter_site),
        threading.current_thread().name, waited_s, holder,
    )


def _log_writer_owner(db, waiter_site) -> None:
    """One rate-limited WARNING naming who holds the writer mutex a waiter just gave up on."""
    key = str(getattr(db, "db_path", "?"))
    now = time.monotonic()
    with _owner_log_lock:
        if now - _owner_logged_at.get(key, -_OWNER_LOG_INTERVAL_S) < _OWNER_LOG_INTERVAL_S:
            return
        _owner_logged_at[key] = now
    owner = getattr(db, "_writer_owner", None)
    if owner is None:
        holder = "an untracked holder (a checkpoint or maintenance)"
    else:
        name, site, since = owner
        holder = f"thread {name!r} in {describe_site(site)} (held for {now - since:.1f}s)"
    logger.warning(
        "%s: in-process writer mutex unavailable within write patience for %s on thread %r; held by %s. "
        "Not a foreign SQLite writer; the refused write is retried or deferred by its caller. "
        "Logged at most once per %.0fs per database.",
        getattr(getattr(db, "db_path", None), "name", key), describe_site(waiter_site),
        threading.current_thread().name, holder, _OWNER_LOG_INTERVAL_S,
    )


def maintain_after_commit(db):
    """Count committed writes and run due maintenance after releasing the writer mutex."""
    db._write_count += 1
    if db._write_count % db._CHECKPOINT_EVERY_N_WRITES == 0:
        db._request_checkpoint()
    if db._write_count % db._FTS_MERGE_EVERY_N_WRITES == 0:
        db._try_incremental_merge_fts()
