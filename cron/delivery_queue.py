"""Profile-local durable handoff for cron delivery through live gateway adapters.

A restart-safe cron worker executes outside the gateway cgroup.  It cannot own
relay/E2EE adapter objects, so it queues the final send here.  A gateway claims
a row before touching the transport; the row keeps the job's stored result text,
so resending it never re-runs the job.

Delivery is AT LEAST ONCE (Eric's instruction for t_034a540c: a duplicate is
fine, a lost message is not).  A claim whose outcome is uncertain -- the
claiming gateway died mid-send, or finished but could not persist its outcome --
goes back to ``pending`` with its content, one more ``attempts`` and a
``not_before`` backoff, so the next drain sends it again (possibly a duplicate)
while later rows, which have no backoff, are claimed first and never wait
behind it.  A send that RETURNS or raises an error is uncertain too (a timeout
or a partial fan-out does not prove nothing was sent): it goes back to
``pending`` the same way and is resent to every target, duplicates accepted.
A :class:`Refused` result (every target refused, or none resolved) is still owed
and held at the longest backoff for a later drain.  A :class:`RefusedUntil` result
(the platform said how long to wait) is resent too, but never claimed before that
wait has passed.  Only :class:`PolicyDropped`
(the text went out; the media policy drops the attachments) is booked ``failed``.  A worker that stops
waiting leaves the row to the gateway.  ``unknown`` is only left by older
builds (whose fence also cleared the content).
"""

from __future__ import annotations

import contextvars
import json
import logging
import os
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from agent.redact import redact_sensitive_text
from cron.executions import _owner_is_live, _process_start_time
from hermes_constants import get_hermes_home
from hermes_time import now as _hermes_now

logger = logging.getLogger(__name__)

DELIVERY_DB: Optional[Path] = None
_PROCESS_ID = uuid.uuid4().hex
_lock = threading.RLock()
_ACTIVE_DELIVERIES: set[str] = set()
_SENDING: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar("cron_delivery_sending", default=None)
_TERMINAL = ("delivered", "failed", "unknown", "suppressed")
MAX_TERMINAL_DELIVERIES = 1000
DEFAULT_DELIVERY_WAIT_TIMEOUT_SECONDS = 300.0
# Backoff before an uncertain send is claimed again, by the attempts already spent (the last tier
# repeats): a send that keeps killing its gateway is retried, but never ahead of the rows behind it.
RETRY_BACKOFF_SECONDS = (30.0, 120.0, 600.0, 1800.0, 3600.0)


@dataclass(frozen=True)
class Refused:
    """Every target refused the message, none resolved (dead chat, config outage), or a requested
    lane resolved none while the others were sent. Still owed:
    the row is HELD -- ``pending`` with its content at the longest backoff tier -- so each later
    drain resends once one accepts. A recipient an earlier attempt was addressed to stays bound
    (``cron.delivery_binding``: never readdressed); only a target that never resolved resolves again
    under the current config."""

    error: str


@dataclass(frozen=True)
class PolicyDropped:
    """The text was sent and the only errors are attachments the media policy drops on every lane
    (denied prefix, missing file): an explicit policy disposition, booked ``failed`` with ``error``."""

    error: str


@dataclass(frozen=True)
class RefusedUntil:
    """A target refused the send and said how long to wait, *retry_after* seconds (a platform rate
    limit: ``cron.uncertain_send``). Still owed, resent like any uncertain send, but its ``not_before``
    is at least that wait from now -- a later deadline than the platform's, never an earlier one -- so
    no drain, in this process or after a restart, sends it sooner. *held*: another target refused it
    outright as well (:class:`Refused`)."""

    error: str
    retry_after: float
    held: bool = False


SendOutcome = Optional[str | Refused | RefusedUntil | PolicyDropped]


def retry_backoff_seconds(attempts: int) -> float:
    return RETRY_BACKOFF_SECONDS[min(max(int(attempts), 1), len(RETRY_BACKOFF_SECONDS)) - 1]


def _prune_terminal_unlocked(conn: sqlite3.Connection) -> None:
    """Redact terminal payloads and retain only bounded outcome metadata."""
    conn.execute(
        """UPDATE deliveries SET job_json='{}', content='', binding_json=NULL
           WHERE status IN ('delivered','failed','unknown','suppressed')
             AND (job_json != '{}' OR content != '' OR binding_json IS NOT NULL)"""
    )
    keep = max(0, int(MAX_TERMINAL_DELIVERIES))
    terminal_count = int(
        conn.execute(
            "SELECT COUNT(*) FROM deliveries "
            "WHERE status IN ('delivered','failed','unknown','suppressed')"
        ).fetchone()[0]
    )
    excess = terminal_count - keep
    if excess > 0:
        conn.execute(
            """INSERT OR IGNORE INTO delivery_tombstones
               (execution_id, terminal_status, finished_at)
               SELECT execution_id, status, finished_at FROM deliveries
               WHERE status IN ('delivered','failed','unknown','suppressed')
               ORDER BY julianday(finished_at), finished_at,
                        julianday(created_at), created_at, execution_id
               LIMIT ?""",
            (excess,),
        )
        conn.execute(
            """DELETE FROM deliveries WHERE execution_id IN (
                 SELECT execution_id FROM deliveries
                 WHERE status IN ('delivered','failed','unknown','suppressed')
                 ORDER BY julianday(finished_at), finished_at,
                          julianday(created_at), created_at, execution_id
                 LIMIT ?
               )""",
            (excess,),
        )


def obligation_key(execution_id: str, kind: str) -> str:
    """Queue key of one send of an execution (*kind* ``result`` or ``failure-notice``) when the
    execution's own slot (keyed by its execution id) already holds another delivery of it. The key
    embeds the real execution id; the queued job keeps it as ``execution_id``. No execution has
    this id, so the run-ledger write-back (``cron.delivery_outcome``) leaves the execution's own
    delivery outcome to its own row."""
    return f"{execution_id}#{kind}"


def failure_notice_key(execution_id: str) -> str:
    """``obligation_key`` of a crashed run's failure notice."""
    return obligation_key(execution_id, "failure-notice")


def split_obligation_key(key: str) -> tuple[str, Optional[str]]:
    """``(execution_id, kind)`` of a queue key: ``kind`` is None for an execution's own slot."""
    execution_id, separator, kind = str(key).partition("#")
    return (execution_id, kind) if separator else (execution_id, None)


def queue_path(home: Optional[Path] = None) -> Path:
    """The queue file of ``home`` (the active home when None); a test override wins."""
    if DELIVERY_DB is not None:
        return DELIVERY_DB
    root = Path(home) if home is not None else get_hermes_home()
    return root.resolve() / "cron" / "deliveries.db"


def _path() -> Path:
    return queue_path()


def _initialize_schema(conn: sqlite3.Connection) -> None:
    from hermes_cli.sqlite_util import add_column_if_missing

    # SQLite cannot widen a CHECK in place. Preserve all old rows atomically,
    # including claimed sends, while admitting a distinct never-sent disposition.
    for table in ("deliveries", "delivery_tombstones"):
        row = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
        if row and "'suppressed'" not in row[0]:
            conn.execute("SAVEPOINT notification_disposition")
            try:
                conn.execute(f"ALTER TABLE {table} RENAME TO {table}_old")
                conn.execute(row[0].replace("'unknown'", "'unknown','suppressed'"))
                conn.execute(f"INSERT INTO {table} SELECT * FROM {table}_old")
                conn.execute(f"DROP TABLE {table}_old")
                conn.execute("RELEASE notification_disposition")
            except BaseException:
                conn.execute("ROLLBACK TO notification_disposition")
                conn.execute("RELEASE notification_disposition")
                raise

    conn.execute(
        """CREATE TABLE IF NOT EXISTS deliveries (
             execution_id TEXT PRIMARY KEY,
             job_json TEXT NOT NULL,
             content TEXT NOT NULL,
             for_failure INTEGER NOT NULL DEFAULT 0,
             status TEXT NOT NULL CHECK(status IN
               ('pending','delivering','delivered','failed','unknown','suppressed')),
             owner_process_id TEXT,
             owner_pid INTEGER,
             owner_started_at INTEGER,
             created_at TEXT NOT NULL,
             finished_at TEXT,
             error TEXT
           )"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS delivery_tombstones (
             execution_id TEXT PRIMARY KEY,
             terminal_status TEXT NOT NULL CHECK(terminal_status IN
               ('delivered','failed','unknown','suppressed')),
             finished_at TEXT
           )"""
    )
    add_column_if_missing(
        conn, "deliveries", "for_failure",
        "for_failure INTEGER NOT NULL DEFAULT 0",
    )
    # Uncertain claims returned to ``pending``: how many, and the earliest next claim (epoch s).
    add_column_if_missing(conn, "deliveries", "attempts", "attempts INTEGER NOT NULL DEFAULT 0")
    add_column_if_missing(conn, "deliveries", "not_before", "not_before REAL")
    # The recipients a send was first addressed to (``cron.delivery_binding``), kept across resends.
    add_column_if_missing(conn, "deliveries", "binding_json", "binding_json TEXT")


def _connect() -> sqlite3.Connection:
    # Late imports: a scheduler daemon that outlives an on-disk upgrade already has the OLD
    # ``hermes_cli.sqlite_util`` / ``cron.jobs`` cached, so new names must be resolved at call time,
    # not at import time (the guarantee cron/ledger.py used to carry, see e24c8499).
    from hermes_cli.sqlite_util import open_db

    path = _path()
    conn = open_db(path, db_label="cron/deliveries.db", synchronous_full=True, initialize=_initialize_schema)
    try:
        path.chmod(0o600)
    except OSError:
        pass
    return conn


@contextmanager
def _transaction() -> Iterator[sqlite3.Connection]:
    # Pruning is done explicitly by the paths that create terminal
    # rows (_finish / recover_abandoned / _terminalize_wait_timeout);
    # read-only polls must not pay for a full-table UPDATE + COUNT.
    from hermes_cli.sqlite_util import transaction

    with _lock, transaction(_connect()) as conn:
        yield conn


def enqueue(
    execution_id: str,
    job: dict,
    content: str,
    *,
    for_failure: bool = False,
    binding: Optional[dict] = None,
) -> dict:
    """Persist one idempotent delivery request before the worker waits. *binding*: the recipients an
    earlier attempt of the send was addressed to (``cron.delivery_binding``); an existing row keeps
    its own."""
    with _transaction() as conn:
        # Serialize the tombstone check and insert with retention in other
        # processes, which can move a terminal delivery into the tombstone table.
        conn.execute("BEGIN IMMEDIATE")
        tombstone = conn.execute(
            "SELECT terminal_status, finished_at FROM delivery_tombstones "
            "WHERE execution_id=?",
            (str(execution_id),),
        ).fetchone()
        if tombstone is not None:
            return {
                "execution_id": str(execution_id),
                "status": tombstone["terminal_status"],
                "finished_at": tombstone["finished_at"],
            }
        conn.execute(
            """INSERT OR IGNORE INTO deliveries
               (execution_id, job_json, content, for_failure, status, created_at, binding_json)
               VALUES (?, ?, ?, ?, 'pending', ?, ?)""",
            (
                str(execution_id),
                json.dumps(job, ensure_ascii=False, sort_keys=True),
                str(content),
                int(bool(for_failure)),
                _hermes_now().isoformat(),
                json.dumps(binding, ensure_ascii=False, sort_keys=True) if binding else None,
            ),
        )
        row = conn.execute(
            "SELECT * FROM deliveries WHERE execution_id=?", (str(execution_id),)
        ).fetchone()
    return dict(row)


def get_status(execution_id: str) -> Optional[dict]:
    with _transaction() as conn:
        row = conn.execute(
            "SELECT * FROM deliveries WHERE execution_id=?", (str(execution_id),)
        ).fetchone()
        if row is not None:
            return dict(row)
        tombstone = conn.execute(
            "SELECT execution_id, terminal_status, finished_at "
            "FROM delivery_tombstones WHERE execution_id=?",
            (str(execution_id),),
        ).fetchone()
    if tombstone is None:
        return None
    return {
        "execution_id": tombstone["execution_id"],
        "status": tombstone["terminal_status"],
        "finished_at": tombstone["finished_at"],
        "error": None,
    }


def claim_next(execution_id: Optional[str] = None) -> Optional[dict]:
    """Atomically claim one pending send whose backoff has passed, before touching the transport
    (only *execution_id*'s row when given)."""
    pid = os.getpid()
    started = _process_start_time(pid)
    only = "AND execution_id=? " if execution_id is not None else ""
    with _transaction() as conn:
        # created_at carries a DST-varying offset: order by instant, not text.
        row = conn.execute(
            "SELECT execution_id FROM deliveries WHERE status='pending' "
            "AND (not_before IS NULL OR not_before <= ?) " + only +
            "ORDER BY julianday(created_at), created_at, execution_id LIMIT 1",
            (time.time(),) + ((execution_id,) if execution_id is not None else ()),
        ).fetchone()
        if row is None:
            return None
        cur = conn.execute(
            """UPDATE deliveries SET status='delivering', owner_process_id=?,
               owner_pid=?, owner_started_at=?
               WHERE execution_id=? AND status='pending'""",
            (_PROCESS_ID, pid, started, row["execution_id"]),
        )
        if cur.rowcount != 1:
            return None
        claimed = conn.execute(
            "SELECT * FROM deliveries WHERE execution_id=?", (row["execution_id"],)
        ).fetchone()
        _ACTIVE_DELIVERIES.add(row["execution_id"])
    result = dict(claimed)
    result["job"] = json.loads(result.pop("job_json"))
    binding = result.pop("binding_json", None)
    result["binding"] = json.loads(binding) if binding else None
    return result


def sending_row(job: dict) -> Optional[dict]:
    """The claimed row :func:`drain` is sending when *job* is that row's own job, else None: its
    queue key (a per-obligation identity) and ``binding`` (the recipients an earlier attempt was
    addressed to), for ``cron.delivery_binding``."""
    row = _SENDING.get()
    return row if row is not None and row["job"] is job else None


@contextmanager
def sending(row: dict) -> Iterator[None]:
    """Send *row*'s job, within the block, as a queued send of it would be: under its key and its
    ``binding`` (:func:`sending_row`). A send kept outside the queue (``cron.owed_custody``) also
    carries ``store_binding``, which stores a newly resolved binding where it is kept."""
    token = _SENDING.set(row)
    try:
        yield
    finally:
        _SENDING.reset(token)


def bind_recipients(execution_id: str, binding: dict) -> None:
    """Store *binding* (``cron.delivery_binding``) on the row this process is sending, before the
    send; raises when it cannot (the claim was lost or the queue refused the write)."""
    with _transaction() as conn:
        cur = conn.execute(
            """UPDATE deliveries SET binding_json=?
               WHERE execution_id=? AND status='delivering' AND owner_process_id=? AND owner_pid=?""",
            (json.dumps(binding, ensure_ascii=False, sort_keys=True), str(execution_id), _PROCESS_ID,
             os.getpid()),
        )
    if cur.rowcount != 1:
        raise RuntimeError(f"cron delivery {execution_id}: not claimed by this process")


def _finish(execution_id: str, *, error: Optional[str], suppressed: bool = False) -> bool:
    status = "failed" if error else "suppressed" if suppressed else "delivered"
    safe_error = (
        redact_sensitive_text(str(error), force=True, redact_url_credentials=True)
        if error
        else None
    )
    with _transaction() as conn:
        cur = conn.execute(
            """UPDATE deliveries SET status=?, finished_at=?, error=?
               WHERE execution_id=? AND status='delivering'
                 AND owner_process_id=? AND owner_pid=?""",
            (
                status,
                _hermes_now().isoformat(),
                safe_error,
                execution_id,
                _PROCESS_ID,
                os.getpid(),
            ),
        )
        _prune_terminal_unlocked(conn)
    return cur.rowcount == 1


def recover_abandoned() -> int:
    """Return uncertain claims to ``pending`` for another send; never drop their content.

    A ``delivering`` row whose claiming gateway died (or, in this process, is no longer being sent:
    the send finished but its outcome could not be written) may or may not have reached the target.
    It goes back to ``pending`` with ``attempts`` + 1 and a ``not_before`` backoff, so the next drain
    resends the stored content -- a possible duplicate, accepted -- after the rows queued behind it.
    Not terminal, so the run keeps ``delivery_queued`` until a drain settles it. Returns the count."""
    requeued = 0
    now = time.time()
    with _transaction() as conn:
        rows = conn.execute(
            "SELECT execution_id, owner_process_id, owner_pid, owner_started_at, attempts "
            "FROM deliveries WHERE status='delivering'"
        ).fetchall()
        for row in rows:
            same_process = row["owner_process_id"] == _PROCESS_ID
            if same_process:
                with _lock:
                    if row["execution_id"] in _ACTIVE_DELIVERIES:
                        continue
            elif _owner_is_live(int(row["owner_pid"]), row["owner_started_at"]):
                continue
            attempts = int(row["attempts"] or 0) + 1
            note = (
                "Gateway finished delivery but could not persist its outcome; "
                "resending (may duplicate)."
                if same_process
                else "Gateway exited during delivery; outcome unknown, resending (may duplicate)."
            )
            cur = conn.execute(
                """UPDATE deliveries SET status='pending', owner_process_id=NULL, owner_pid=NULL,
                   owner_started_at=NULL, attempts=?, not_before=?, error=?
                   WHERE execution_id=? AND status='delivering'""",
                (attempts, now + retry_backoff_seconds(attempts), note, row["execution_id"]),
            )
            if cur.rowcount:
                requeued += 1
                logger.warning("Cron delivery %s: %s (attempt %d)", row["execution_id"], note, attempts)
    return requeued


def _resend_later(execution_id: str, error: str, *, held: bool = False,
                  retry_after: Optional[float] = None) -> bool:
    """Return this process's claim to ``pending`` after a send that reported an error: content kept,
    ``attempts`` + 1 and a ``not_before`` backoff (the longest tier when *held*: refused; never less
    than a platform's *retry_after*), so later rows go first and this one is resent."""
    with _transaction() as conn:
        row = conn.execute(
            "SELECT attempts FROM deliveries WHERE execution_id=? AND status='delivering' "
            "AND owner_process_id=? AND owner_pid=?",
            (execution_id, _PROCESS_ID, os.getpid()),
        ).fetchone()
        if row is None:
            return False
        attempts = int(row["attempts"] or 0) + 1
        backoff = RETRY_BACKOFF_SECONDS[-1] if held else retry_backoff_seconds(attempts)
        note = (f"refused; held and retried every {int(backoff)}s until a target accepts: {error}" if held
                else f"send reported an error; resending (may duplicate): {error}")
        if retry_after is not None and retry_after > backoff:
            backoff = float(retry_after)
            note = f"refused by the platform for {retry_after:g}s; not resent before then: {error}"
        note = redact_sensitive_text(note, force=True, redact_url_credentials=True)
        cur = conn.execute(
            """UPDATE deliveries SET status='pending', owner_process_id=NULL, owner_pid=NULL,
               owner_started_at=NULL, attempts=?, not_before=?, error=?
               WHERE execution_id=? AND status='delivering' AND owner_process_id=? AND owner_pid=?""",
            (attempts, time.time() + backoff, note, execution_id, _PROCESS_ID, os.getpid()),
        )
    if cur.rowcount == 1:
        logger.warning("Cron delivery %s: %s (attempt %d)", execution_id, note, attempts)
    return cur.rowcount == 1


def drain(send: Callable[[dict, str, bool], SendOutcome], *, limit: int = 20,
          execution_id: Optional[str] = None) -> int:
    """Send due rows through *send*: ``None`` is delivered, :class:`PolicyDropped` is booked
    ``failed``, :class:`Refused` is held for a later drain, :class:`RefusedUntil` waits out the
    platform's deadline, and any other error (returned or raised) puts the row back for a resend
    after the backoff. With *execution_id*, only that
    row is sent (the producing process's first attempt at a row it just queued)."""
    recover_abandoned()
    processed = 0
    for _ in range(max(0, limit if execution_id is None else 1)):
        row = claim_next(execution_id)
        if row is None:
            break
        with _lock:
            _ACTIVE_DELIVERIES.add(row["execution_id"])
        sending = _SENDING.set(row)
        try:
            try:
                outcome = send(row["job"], row["content"], bool(row["for_failure"]))
            except Exception as exc:
                # The transport raised: as uncertain as a returned error; traceback kept in the log.
                logger.warning("Cron delivery %s: send raised", row["execution_id"], exc_info=True)
                outcome = f"{type(exc).__name__}: {exc}"
            # A BaseException (interpreter exit, interrupt) leaves the row ``delivering``;
            # ``recover_abandoned`` returns it to ``pending``.
            if isinstance(outcome, (Refused, RefusedUntil)) or (isinstance(outcome, str) and outcome):
                typed = not isinstance(outcome, str)
                if _resend_later(row["execution_id"], outcome.error if typed else outcome,
                                 held=isinstance(outcome, Refused) or getattr(outcome, "held", False),
                                 retry_after=getattr(outcome, "retry_after", None)):
                    from cron.delivery_outcome import note_owed_quietly

                    note_owed_quietly(row["job"].get("id"), row["execution_id"])
            elif _finish(row["execution_id"],
                         error=outcome.error if isinstance(outcome, PolicyDropped) else None,
                         suppressed=bool(row["job"].get("_notification_all_targets_suppressed"))):
                from cron.delivery_outcome import settle_quietly

                settle_quietly(row["job"].get("id"), row["execution_id"])
        finally:
            _SENDING.reset(sending)
            with _lock:
                _ACTIVE_DELIVERIES.discard(row["execution_id"])
        processed += 1
    return processed


def _terminalize_wait_timeout(execution_id: str) -> str:
    """The worker's wait budget ran out: leave the send to the gateway, never fence it.

    A row still ``pending`` or ``delivering`` is the gateway's to send (a restart that includes an
    update can easily exceed the wait budget; a dead claimer's row is resent by the next drain).
    That is a deferral, not a failure: report success so the job is not recorded
    ``delivery_failed`` for a message still owed; the caller books it ``delivery_queued`` and the
    drain writes the real outcome back (``cron.delivery_outcome``)."""
    row = get_status(execution_id)
    if row is None:
        return "timed out waiting for live gateway delivery"
    if row["status"] in ("pending", "delivering"):
        logger.warning(
            "Cron delivery %s: not finished within the wait budget (%s); left queued for the gateway",
            execution_id, row["status"],
        )
        return ""
    if row["status"] in {"delivered", "suppressed"}:
        return ""
    return str(row.get("error") or f"delivery {row['status']}")


def enqueue_and_wait(
    execution_id: str,
    job: dict,
    content: str,
    *,
    for_failure: bool = False,
    timeout: Optional[float] = None,
) -> Optional[str]:
    """Queue delivery and wait for a gateway's terminal outcome (at least once: see module doc)."""
    queued = enqueue(execution_id, job, content, for_failure=for_failure)
    if queued["status"] in _TERMINAL:
        return None if queued["status"] in {"delivered", "suppressed"} else str(
            queued.get("error") or f"delivery {queued['status']}"
        )
    wait_timeout = (
        DEFAULT_DELIVERY_WAIT_TIMEOUT_SECONDS if timeout is None else max(0.0, timeout)
    )
    deadline = time.monotonic() + wait_timeout
    while time.monotonic() < deadline:
        row = get_status(execution_id)
        if row and row["status"] in _TERMINAL:
            return None if row["status"] in {"delivered", "suppressed"} else str(
                row.get("error") or f"delivery {row['status']}"
            )
        time.sleep(1.0)
    return _terminalize_wait_timeout(execution_id) or None
