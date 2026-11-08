"""Durable delivery-obligation ledger for gateway final responses (rows in the shared ``state.db``;
WAL, owner pid + process-start liveness, bounded retention) so a crash between finalize and
platform ACK cannot lose a response silently. Checkpoints: record_obligation() 'attempting' in one
write right before the send (or 'pending' for a row not yet sent) | mark_delivered() 'delivered'
only on SendResult.success | mark_failed() 'failed' on a rejection. Crash semantics (an ambiguous
send is resent with a visible marker, never silently): pending = never started, redeliver plainly;
attempting = crashed mid-await (or the send's outcome was never recorded), platform MAY have it,
redeliver WITH a visible recovered marker; failed = rejected, retried with a marker; delivered =
prune.

Delivery is AT LEAST ONCE (Eric's instruction for t_034a540c: a duplicate is fine, a lost reply is
not). An owed row is never given up on for its age or its attempt count, and never pruned: it is
retried with a backoff that grows to a cap (``_RETRY_BACKOFF_SECONDS``), at the platform's own
rate-limit wait, after a reconnect, or at the next boot. A whole-chat death (blocked bot, deleted
chat) is the platform's real refusal: it is not hammered at runtime but stays owed, retried once per
boot. Rows are independent: one stuck row never holds back another. Only an explicit profile purge
(``hermes_state_gateway``) ends an owed row as 'abandoned'.

Ledger failures must never block a send; callers wrap every call in try/except, and a reply whose
row could not be written and whose send then failed is persisted again by the caller until it is
(``gateway.platforms.base``).
"""

from __future__ import annotations

import enum
import hashlib
import logging
import os
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional

from gateway.dead_targets import classify_dead_error
from hermes_cli.sqlite_util import add_column_if_missing
from hermes_constants import get_process_hermes_home

logger = logging.getLogger(__name__)
_DB_LOCK = threading.Lock()

# Redelivery policy knobs (deliberately not config — the ledger is gated by
# ``gateway.delivery_ledger`` and these only matter in the rare recovery path). Retention applies to
# finished rows ('delivered', a purged profile's 'abandoned') only; an owed row is kept until sent.
_RETENTION_SECONDS = 7 * 24 * 60 * 60
_MAX_ROWS = 500
# An 'attempting' row of THIS process that no send holds (``in_flight``) for this long lost its
# outcome (a failed ledger write after the send, a cancelled or crashed send task): it is resent.
STRANDED_ATTEMPT_SECONDS = 120.0
_IN_FLIGHT: set = set()
_IN_FLIGHT_LOCK = threading.Lock()
# A platform refusal this process observed but could not record (``mark_failed`` refused the write):
# obligation_id -> (error, refused_at). The row is still 'attempting'; until the refusal is recorded or
# the row is claimed again, the runtime sweep and the redelivery timer keep the refusal's own deadline
# (a flood wait, the backoff, or the boot sweep for a dead chat) instead of the stranded grace alone.
# Guarded by ``_DB_LOCK``; process-local, like the owner stamp the runtime sweep requires.
_UNRECORDED_REFUSALS: dict[str, tuple[str, float]] = {}
# A dead owner's 'attempting' row this process's boot sweep adopted unsent because its spool file was kept
# or could not be looked up: ``(obligation_id, updated_at)`` of that exact row version. No send of this
# process ever held it, so once nothing withholds it, it is due at once, as the boot sweep would have
# claimed it, not after the stranded grace (G4-STARTUP-09). A later attempt re-stamps ``updated_at``, so the
# entry no longer matches it. Guarded by ``_DB_LOCK``; process-local, like the adoption's owner stamp.
_ADOPTED_UNSENT: set[tuple[str, float]] = set()

# Visible prefixes for redeliveries that might duplicate an already-received message (crash mid-send /
# post-rejection retry) — honest at-least-once. Runtime recovery uses a distinct marker: no restart
# occurred, but a network rejection's acknowledgement can still have been lost independently.
RECOVERED_MARKER = "♻️ Recovered reply — the gateway restarted during delivery, so this may be a duplicate:\n\n"
RECONNECTED_MARKER = ("♻️ Recovered reply — the messaging platform reconnected after the original "
                      "delivery failed, so this may be a duplicate:\n\n")
# A row whose send outcome this running gateway never recorded (see STRANDED_ATTEMPT_SECONDS).
UNCERTAIN_MARKER = ("♻️ Recovered reply — the original delivery's outcome was not recorded, so this "
                    "may be a duplicate:\n\n")
# A reply refused by flood control may have gone out as several requests (the adapter chunks long replies,
# and MarkdownV2 escaping alone can push a reply that fits one message into two), and the platform may have
# accepted the first chunk(s) before refusing the rest; the send result does not say which landed. The raw
# length of the stored text says nothing about that, so every flood redelivery carries a marker, and neither
# of the markers above tells the truth here (no restart, no reconnect): the rate limit gets its own.
FLOOD_MARKER = ("♻️ Recovered reply — the messaging platform's rate limit refused the original, so part of "
                "it may already have arrived above:\n\n")

# Errors whose send contract proves the platform never saw the request: retried as soon as the adapter
# is back, no backoff. Every other rejection is retried too (#91653: a 5xx or a transient parse error
# used to strand the reply in ``failed`` until the next restart), but only after a backoff that grows
# with the attempts already spent, so a platform-side outage is not hammered by the redelivery timer.
# A whole-chat death (blocked bot, deleted group, deactivated user) is not retried at runtime: the
# target refused it; the row stays owed for the boot sweep.
_RUNTIME_RETRYABLE_ERRORS = frozenset({"send_path_degraded"})
# Backoff by the attempts already spent; the last tier repeats for as long as the reply is owed.
_RETRY_BACKOFF_SECONDS = (30.0, 120.0, 600.0, 1800.0, 3600.0)

# A final send the platform refused with flood control is the other transient case: a 429 means the
# refused request was never accepted, and the platform said how long to wait. Adapters fail such sends
# closed as ``flood_control:<seconds>`` on purpose (#91969) so that this ledger owns the wait instead of
# the send coroutine sleeping through it. Before this the row simply sat in ``failed`` until the next
# restart's sweep, which then redelivered it hours late under the "gateway restarted during delivery"
# marker.
FLOOD_ERROR_PREFIX = "flood_control:"
FLOOD_RETRY_DEFAULT_SECONDS = 60.0
FLOOD_RETRY_CAP_SECONDS = 15 * 60.0
FLOOD_RETRY_SLACK_SECONDS = 2.0

# The canonical prefix above is what the adapters produce for a flood they decide not to sleep. It is
# not the only shape that reaches this ledger. PTB raises ``RetryAfter``, whose own text reads
# "Flood control exceeded. Retry in 185 seconds", and that text is what lands in ``last_error``
# whenever a send fails on a path that has not been normalized, or was written by an older build
# before it was. Such a row has to be recognised too: unrecognised, it is treated as an ordinary
# failure, so no redelivery timer is armed for it and a boot sweep claims it immediately instead of
# adopting it until its deadline, spending the one attempt inside the penalty that caused it.
# Matching requires the "flood control" wording as well as the delay, so an unrelated error that
# merely suggests retrying is never mistaken for a flood.
_RAW_FLOOD_RE = re.compile(r"flood control exceeded.*?retry in\s+(\d+(?:\.\d+)?)", re.IGNORECASE)


def _raw_flood_wait(text: str) -> Optional[float]:
    """Seconds asked for by a flood error still carrying the platform's own wording, else ``None``."""
    match = _RAW_FLOOD_RE.search(text or "")
    if not match:
        return None
    try:
        return float(match.group(1))
    except (TypeError, ValueError):
        return None


def is_reconnect_only(error: Any) -> bool:
    """True for a row that only an adapter reconnect may retry (no timer, no backoff)."""
    return str(error or "").strip().lower() in _RUNTIME_RETRYABLE_ERRORS


def is_flood_error(error: Any) -> bool:
    """True for a flood refusal: the adapters' fail-closed ``flood_control:<seconds>`` result, or a
    row still carrying the platform's own flood wording (see ``_RAW_FLOOD_RE``)."""
    text = str(error or "").strip().lower()
    return text.startswith(FLOOD_ERROR_PREFIX) or _raw_flood_wait(text) is not None


def flood_wait_seconds(error: Any, default: float = FLOOD_RETRY_DEFAULT_SECONDS) -> float:
    """The wait the platform asked for, read from ``flood_control:<seconds>``; ``default`` when unreadable."""
    text = str(error or "").strip().lower()
    wait = default
    if text.startswith(FLOOD_ERROR_PREFIX):
        try:
            wait = float(text[len(FLOOD_ERROR_PREFIX):].strip())
        except ValueError:
            wait = default
    else:
        # A row still carrying the platform's own flood wording states its delay just as precisely,
        # and the deadline must use it rather than the generic default.
        raw = _raw_flood_wait(text)
        if raw is not None:
            wait = raw
    return wait if wait > 0 else default


def flood_retry_delay(seconds: Any) -> float:
    """How long a redelivery timer sleeps for a wait of ``seconds``: capped so a huge or bogus value cannot
    park the timer for hours (the row's own deadline, not the timer, decides eligibility when it fires),
    plus a little slack so the timer lands after the deadline rather than on it."""
    try:
        wait = float(seconds)
    except (TypeError, ValueError):
        wait = FLOOD_RETRY_DEFAULT_SECONDS
    return min(max(wait, 0.0), FLOOD_RETRY_CAP_SECONDS) + FLOOD_RETRY_SLACK_SECONDS


def _failed_stamp(updated_at: Any) -> float:
    try:
        return float(updated_at or 0.0)
    except (TypeError, ValueError):
        return 0.0


def flood_not_before(updated_at: Any, last_error: Any) -> float:
    """Earliest moment a flood-refused row may be resent: the refusal's timestamp (``mark_failed`` sets
    ``updated_at``) plus the platform's wait. Enforced by the sweeps so neither an early timer nor a
    reconnect sweep spends a redelivery attempt inside the penalty window."""
    return _failed_stamp(updated_at) + flood_wait_seconds(last_error)


def retry_not_before(updated_at: Any, last_error: Any, attempts: Any) -> Optional[float]:
    """Earliest moment a failed row may be resent, or ``None`` for a row the runtime must leave alone:
    a flood refusal keeps the platform's own wait, an allowlisted reconnect error is due at once, a
    whole-chat death waits for the boot sweep (the target refused it), and any other rejection backs
    off by the attempts already spent, up to the last tier, for as long as the reply is owed."""
    if is_flood_error(last_error):
        return flood_not_before(updated_at, last_error)
    text = str(last_error or "").strip().lower()
    if is_reconnect_only(text):
        return _failed_stamp(updated_at)
    if classify_dead_error(text):
        return None
    spent = max(int(attempts or 0), 0)
    return _failed_stamp(updated_at) + _RETRY_BACKOFF_SECONDS[min(spent, len(_RETRY_BACKOFF_SECONDS) - 1)]


@contextmanager
def in_flight(obligation_id: Optional[str]) -> Iterator[None]:
    """Mark a send of ``obligation_id`` as running in this process: an 'attempting' row is resent as
    stranded (``STRANDED_ATTEMPT_SECONDS``) only while no send holds it."""
    if obligation_id is None:
        yield
        return
    with _IN_FLIGHT_LOCK:
        _IN_FLIGHT.add(obligation_id)
    try:
        yield
    finally:
        with _IN_FLIGHT_LOCK:
            _IN_FLIGHT.discard(obligation_id)


def _sending(obligation_id: str) -> bool:
    with _IN_FLIGHT_LOCK:
        return obligation_id in _IN_FLIGHT


def _stranded_due(obligation_id: str, updated_at: Any, attempts: Any,
                  refusals: dict[str, tuple[str, float]], spool_file: SpoolFile,
                  adopted_unsent: bool = False) -> Optional[float]:
    """When an 'attempting' row no send holds is due again: after the stranded grace (at once for a dead
    owner's row this process adopted unsent, ``adopted_unsent``), but never before the deadline of a
    refusal this process saw and could not record (``refusals``, read under ``_DB_LOCK``; ``None``: a dead
    chat's refusal, left for the boot sweep). ``None`` too while a refusal this process did not see may be
    waiting in the row's spool file (``spool_file`` not ABSENT, see :class:`SpoolFile`): adopting a KEPT
    file records the refusal and its deadline governs; an UNKNOWN one is looked up again by the row's
    retry worker (:func:`pending_retries`)."""
    due = _failed_stamp(updated_at) + (0.0 if adopted_unsent else STRANDED_ATTEMPT_SECONDS)
    refusal = refusals.get(obligation_id)
    if refusal is None:
        return due if spool_file is SpoolFile.ABSENT else None
    known = retry_not_before(refusal[1], refusal[0], attempts)
    return None if known is None else max(due, known)


def _db_path():
    # Launch home, not get_hermes_home(): a multiplexed gateway records a served profile's replies
    # under that profile's home override, but the boot sweep reads from the launch context, so both
    # must open the one shared store (adapter_profile tells the bots apart). No get_hermes_home()
    # fallback for an unset HERMES_HOME: a default gateway run in the foreground has none.
    return get_process_hermes_home() / "state.db"


def _connect() -> sqlite3.Connection:
    from hermes_cli.sqlite_util import open_db

    # Shared state.db: SessionDB owns the durable PRAGMA set; this opener keeps the plain-tuple rows
    # and the 10 s busy timeout it always had.
    return open_db(_db_path(), db_label="state.db (delivery_ledger)", busy_timeout_ms=10_000,
                   row_factory=None, initialize=_initialize_schema)


def _initialize_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """CREATE TABLE IF NOT EXISTS delivery_obligations (
            obligation_id TEXT PRIMARY KEY,
            session_key TEXT NOT NULL,
            platform TEXT NOT NULL,
            chat_id TEXT NOT NULL,
            thread_id TEXT,
            content TEXT NOT NULL,
            state TEXT NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            owner_pid INTEGER,
            owner_started_at INTEGER,
            last_error TEXT,
            adapter_profile TEXT
        )"""
    )
    if "adapter_profile" not in {row[1] for row in conn.execute("PRAGMA table_info(delivery_obligations)")}:
        add_column_if_missing(conn, "delivery_obligations", "adapter_profile", "adapter_profile TEXT")


def _transaction():
    from hermes_cli.sqlite_util import transaction

    return transaction(_connect())


def _start_time(pid: int) -> Optional[int]:
    try:
        from gateway.status import get_process_start_time  # lazy: tests monkeypatch gateway.status
        return get_process_start_time(pid)
    except Exception:
        return None


def _owner_stamp() -> tuple[int, Optional[int]]:
    pid = os.getpid()
    return pid, _start_time(pid)


def _owner_alive(pid: Any, started_at: Any) -> bool:
    """True when the recorded owning process still exists (pid + start time)."""
    if not pid:
        return False
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    current_start = _start_time(pid)
    if current_start is None:
        # Start time unreadable: alive iff the pid exists. Route through the cross-platform probe — on Windows
        # ``os.kill(pid, 0)`` is NOT a no-op (bpo-14484: it maps to ``GenerateConsoleCtrlEvent(0, pid)`` and could
        # Ctrl+C the gateway's own console group). ``_pid_exists`` keeps EPERM-means-alive (pid owned by another user).
        try:
            from gateway.status import _pid_exists
        except Exception:
            if os.name == "nt":
                return False  # never fall back to a raw sig-0 probe on Windows
            try:
                os.kill(pid, 0)  # windows-footgun: ok — POSIX-only fallback branch
                return True
            except OSError as exc:  # incl. ProcessLookupError; EPERM means the pid exists
                return isinstance(exc, PermissionError)
        try:
            return bool(_pid_exists(pid))
        except Exception:
            return False
    try:
        from gateway.status import start_time_fingerprints_match
        return started_at is None or start_time_fingerprints_match(started_at, current_start)
    except (TypeError, ValueError):
        return True


def compute_obligation_id(session_key: str, message_ref: str, content: str) -> str:
    """Stable id: same turn + same content re-records idempotently, while distinct threads/topics on one
    chat never collide (session_key carries platform/chat/thread; ``message_ref`` = inbound message id)."""
    return hashlib.sha256(f"{session_key}|{message_ref}|{content}".encode("utf-8", "replace")).hexdigest()[:24]


def record_obligation(*, obligation_id: str, session_key: str, platform: str, chat_id: str,
                      thread_id: Optional[str], content: str, adapter_profile: Optional[str] = None,
                      state: str = "pending", last_error: Optional[str] = None) -> None:
    """Record a final response as owed to the platform, owned by this process: ``pending`` (not yet
    sent), ``attempting`` (the send starts now: one write, so no crash or failed second write can
    leave a sent reply looking unsent) or ``failed`` (a send that failed before its row could be
    written, with ``last_error``)."""
    if state not in ("pending", "attempting", "failed"):
        raise ValueError(f"invalid obligation state {state!r}")
    now, (pid, started) = time.time(), _owner_stamp()
    with _DB_LOCK, _transaction() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO delivery_obligations
               (obligation_id, session_key, platform, chat_id, thread_id,
                content, state, attempts, created_at, updated_at,
                owner_pid, owner_started_at, adapter_profile, last_error)
               VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?)""",
            (obligation_id, session_key, platform, str(chat_id), str(thread_id) if thread_id else None,
             content, state, now, now, pid, started, str(adapter_profile).strip() if adapter_profile else "default",
             last_error[:500] if last_error else None))
        # Same transaction, same connection: the cron ledgers prune this way too
        # (cron/delivery_queue._prune_terminal_unlocked, cron/executions._prune_unlocked).
        _prune_unlocked(conn, now)


def record_crash_left_reply(*, obligation_id: str, session_key: str, platform: str, chat_id: str,
                            thread_id: Optional[str], content: str, since: float,
                            adapter_profile: Optional[str] = None) -> None:
    """Adopt a reply a killed process persisted but never ledgered. Unowned, so this boot's sweep
    claims it, and 'attempting', because a streamed reply may already be on screen: it is
    redelivered once, with the recovered marker. A no-op when the same reply was already ledgered
    since *since* (the turn start), and idempotent across boots that die before their sweep."""
    now = time.time()
    with _DB_LOCK, _transaction() as conn:
        conn.execute(
            """INSERT OR IGNORE INTO delivery_obligations
               (obligation_id, session_key, platform, chat_id, thread_id,
                content, state, attempts, created_at, updated_at,
                owner_pid, owner_started_at, adapter_profile)
               SELECT ?, ?, ?, ?, ?, ?, 'attempting', 0, ?, ?, NULL, NULL, ?
               WHERE NOT EXISTS (SELECT 1 FROM delivery_obligations
                                 WHERE session_key = ? AND content = ? AND created_at >= ?)""",
            (obligation_id, session_key, platform, str(chat_id), str(thread_id) if thread_id else None,
             content, now, now, str(adapter_profile).strip() if adapter_profile else "default",
             session_key, content, since))


def _spool_dir():
    return get_process_hermes_home() / "gateway" / "owed_replies"


def _fallback_spool_dir():
    """This spool's fallback directory under the private runtime dir (``$XDG_RUNTIME_DIR`` when it is the
    user's own 0700 directory, ``control_socket._private_runtime_dir``), or ``None`` without one. It holds a
    copy of a refusal spool file only while the durable spool refused it (:func:`keep_unrecorded_refusal`),
    in the same format, and every spool reader and cleanup reads it with the durable one
    (:func:`_spool_dirs`). Named by the hash of the durable spool's path, so it follows the launch home:
    two profiles never read each other's copies. It is tmpfs: a copy there survives a process death and
    restart, NOT a host reboot (or a logout without linger), so it never counts as durable custody."""
    from gateway.control_socket import _home_hash, _private_runtime_dir
    runtime = _private_runtime_dir()
    return None if runtime is None else runtime / f"hermes-owed-replies-{_home_hash(_spool_dir())}"


def _spool_dirs() -> list:
    """Every directory a spool file of this launch home may be in: the durable spool, then its fallback
    directory (:func:`_fallback_spool_dir`) when a private runtime dir exists."""
    fallback = _fallback_spool_dir()
    return [_spool_dir()] + ([fallback] if fallback is not None else [])


def _write_spool_file(spool, *, obligation_id: str, session_key: str, platform: str, chat_id: str,
                      thread_id: Optional[str], content: str, adapter_profile: Optional[str] = None,
                      last_error: Optional[str] = None, turn_token: Optional[str] = None,
                      refused_at: Optional[float] = None) -> None:
    """The one spool file format, written as one atomic 0600 JSON file into the existing directory *spool*."""
    from utils import atomic_json_write
    atomic_json_write(spool / f"{obligation_id}.json", {
        "obligation_id": obligation_id, "session_key": session_key, "platform": platform,
        "chat_id": str(chat_id), "thread_id": str(thread_id) if thread_id else None, "content": content,
        "adapter_profile": adapter_profile, "last_error": last_error, "spooled_at": time.time(),
        "turn_token": turn_token or None, "refused_at": refused_at,
    }, mode=0o600, fsync_dir=True)


def spool_owed_reply(*, obligation_id: str, session_key: str, platform: str, chat_id: str,
                     thread_id: Optional[str], content: str, adapter_profile: Optional[str] = None,
                     last_error: Optional[str] = None, turn_token: Optional[str] = None,
                     refused_at: Optional[float] = None) -> None:
    """Keep a reply the ledger itself refused durably owed OUTSIDE ``state.db``: the exact row (text and
    recipient) as one atomic 0600 JSON file under the launch home. :func:`adopt_spooled_replies` moves it
    into the ledger once the store accepts writes (in the live process, or at the next boot), so a process
    death while the store is down neither loses the reply nor substitutes a fresh answer. ``turn_token`` is
    the active-turn marker token of the turn that produced the reply, when known: crash recovery treats
    only THAT turn as delivered from the spool (:func:`spooled_turns`). ``refused_at`` marks a row whose
    send the platform refused (``last_error``) at that absolute time while the ledger refused the outcome:
    adoption records that refusal on the still-'attempting' row, so its wait survives a restart unchanged.
    Raises when the file cannot be written."""
    spool = _spool_dir()
    spool.mkdir(parents=True, exist_ok=True)
    _write_spool_file(spool, obligation_id=obligation_id, session_key=session_key, platform=platform,
                      chat_id=chat_id, thread_id=thread_id, content=content, adapter_profile=adapter_profile,
                      last_error=last_error, turn_token=turn_token, refused_at=refused_at)


def _spool_refusal(row: dict[str, Any], error: str, refused_at: float) -> bool:
    """Spool a refusal the ledger could not record: True once the durable spool holds it. When that write
    fails, the same file goes to the fallback directory (:func:`_fallback_spool_dir`, created 0700 and
    checked private) and False is returned: the deadline then survives a process death, not a host
    reboot, so the durable spool is still owed it. Raises when no copy could be written."""
    try:
        spool_owed_reply(**row, last_error=error, refused_at=refused_at)
        return True
    except Exception:
        fallback = _fallback_spool_dir()
        if fallback is None:
            raise
        logger.warning("Owed-reply spool refused the refusal of %s; writing its fallback copy under %s",
                       row["obligation_id"], fallback.parent, exc_info=True)
    from gateway.control_socket import _private_directory
    fallback.mkdir(mode=0o700, exist_ok=True)
    if not _private_directory(fallback):
        raise PermissionError(f"fallback owed-reply spool {fallback} is not a private directory")
    _write_spool_file(fallback, **row, last_error=error, refused_at=refused_at)
    return False


def _spool_files(spool) -> Optional[list]:
    """The ``*.json`` files of the owed-reply spool directory *spool*; ``None`` when it does not exist (no
    reply was ever spooled). Raises ``OSError`` when it cannot be listed: never an empty spool, because
    ``Path.glob`` returns nothing for a directory it cannot read, and its files may be the only record of
    owed replies and their refusals (G4-STARTUP-07)."""
    try:
        with os.scandir(spool) as entries:
            return sorted(spool / entry.name for entry in entries if entry.name.endswith(".json"))
    except FileNotFoundError:
        return None


class SpoolFile(enum.Enum):
    """What one read of the owed-reply spool knows of a row's file (:meth:`_KeptSpool.lookup`), across the
    durable spool and its fallback directory (:func:`_spool_dirs`). Each state has its own continuation, so
    they are never folded into one flag (G4-STARTUP-09)."""
    ABSENT = "absent"    # known not to exist: nothing in the spool withholds the row
    KEPT = "kept"        # exists, not adopted yet: the adoption retry that takes it arms the row's timer
    UNKNOWN = "unknown"  # cannot be looked up (directory not searchable): it may hold a refusal no other
                         # store recorded, so the row is withheld, and its retry worker looks again


class _KeptSpool:
    """Which obligation ids have a spool file still kept (:func:`_kept_spool_ids`), in any of the spool
    directories ``listings`` (``(directory, listed names or None)``): the listed names, or, for a directory
    that cannot be listed, each id's own file looked up by path there (once per id and read). A lookup that
    fails other than "no such file" is UNKNOWN. A file KEPT in one directory wins over an UNKNOWN lookup in
    another: the adoption that takes it is retried until the whole spool is read. ``in`` is True for any
    file not ruled out in every directory."""

    def __init__(self, listings: list[tuple[Any, Optional[set[str]]]]):
        self._listings = listings
        self._looked_up: dict[str, SpoolFile] = {}

    def lookup(self, obligation_id) -> SpoolFile:
        if obligation_id not in self._looked_up:
            found = {self._lookup_in(spool, names, obligation_id) for spool, names in self._listings}
            self._looked_up[obligation_id] = next(
                (state for state in (SpoolFile.KEPT, SpoolFile.UNKNOWN) if state in found), SpoolFile.ABSENT)
        return self._looked_up[obligation_id]

    @staticmethod
    def _lookup_in(spool, names: Optional[set[str]], obligation_id) -> SpoolFile:
        if names is not None:
            return SpoolFile.KEPT if obligation_id in names else SpoolFile.ABSENT
        try:
            os.stat(spool / f"{obligation_id}.json")
            return SpoolFile.KEPT
        except FileNotFoundError:
            return SpoolFile.ABSENT
        except OSError:
            logger.warning("Owed-reply spool file of %s cannot be looked up in %s; its row is withheld and "
                           "looked up again", obligation_id, spool, exc_info=True)
            return SpoolFile.UNKNOWN

    def __contains__(self, obligation_id) -> bool:
        return self.lookup(obligation_id) is not SpoolFile.ABSENT


def _kept_spool_ids() -> _KeptSpool:
    """Obligation ids whose spool file is still kept, in the durable spool or its fallback directory: not
    adopted yet, because it cannot be read or the ledger refused it (a file is named by its row's id,
    :func:`spool_owed_reply`). Such a file may carry a platform refusal of that row's last send, with its
    deadline, that no other store recorded: the row's 'attempting' state is all the ledger knows of that
    send, so it is not claimed while the file is kept. Adoption, retried until the file is taken, records
    the refusal; then its deadline governs the resend. Listed by name only, so a file that cannot be read
    still counts. A directory that cannot be listed is no empty spool: each row's own file is then looked
    up by path there (:class:`_KeptSpool`)."""
    listings: list[tuple[Any, Optional[set[str]]]] = []
    for spool in _spool_dirs():
        try:
            files = _spool_files(spool)
        except OSError:
            logger.warning("Owed-reply spool %s cannot be listed; each row's own file is looked up", spool,
                           exc_info=True)
            listings.append((spool, None))
            continue
        listings.append((spool, {path.stem for path in files or ()}))
    return _KeptSpool(listings)


def spooled_replies() -> list[dict[str, Any]]:
    """Every readable spooled reply, oldest first. A file that cannot be read or parsed is kept and logged,
    never deleted: it is the only copy of an owed reply. Adoption must not take an empty result for an
    empty spool: :func:`adopt_spooled_replies` counts such a file as not adopted yet."""
    return _read_spool()[0]


def _read_spool() -> tuple[list[dict[str, Any]], list[Exception]]:
    """``(readable replies oldest first, one error per spool file that could not be read or parsed)``, over
    the durable spool and its fallback directory; a directory that cannot be listed is one error, never an
    empty spool. One reply per row: of two copies of a row's file (one in each directory), the later
    written. A row is left out while any copy of its file may not have been read (unreadable, or in a
    directory that cannot be listed and not ruled out there by path): an older copy must never be taken
    over a later one, and leaving it out keeps it not adopted yet, so adoption retries it."""
    import json
    replies: dict[str, dict[str, Any]] = {}
    errors: list[Exception] = []
    unread: set[str] = set()
    unlisted: list[tuple[Any, None]] = []
    for spool in _spool_dirs():
        try:
            files = _spool_files(spool)
        except OSError as exc:
            # Never an empty spool: adoption counts it as not adopted yet and retries (G4-STARTUP-07).
            logger.error("Owed-reply spool %s cannot be listed; kept for inspection", spool, exc_info=True)
            errors.append(exc)
            unlisted.append((spool, None))
            continue
        for path in files or ():
            try:
                data = json.loads(path.read_text(encoding="utf-8-sig"))
                if not (isinstance(data, dict) and isinstance(data.get("content"), str)
                        and data.get("obligation_id") == path.stem and data.get("platform") and data.get("chat_id")):
                    raise ValueError("not an owed-reply row")
            except (OSError, ValueError) as exc:
                logger.error("Owed-reply spool file %s is unreadable; kept for inspection", path, exc_info=True)
                errors.append(exc)
                unread.add(path.stem)
                continue
            prior = replies.get(path.stem)
            if prior is None or (data.get("spooled_at") or 0) > (prior.get("spooled_at") or 0):
                replies[path.stem] = data
    if unlisted:
        hidden = _KeptSpool(unlisted)
        unread.update(oid for oid in replies if oid in hidden)
    readable = [reply for oid, reply in replies.items() if oid not in unread]
    return sorted(readable, key=lambda r: r.get("spooled_at") or 0), errors


class SpoolAdoptionIncomplete(Exception):
    """Some spooled replies were not adopted (their files are kept): the ledger refused them, or their
    file could not be read. ``adopted`` lists those this call DID move into the ledger: the caller must
    still arm their retry timers, or they wait for an unrelated trigger. The first failure is the
    ``__cause__``."""

    def __init__(self, adopted: list[dict[str, Any]], failed: int):
        super().__init__(f"{failed} spooled owed repl{'y' if failed == 1 else 'ies'} not adopted yet")
        self.adopted = adopted


def adopt_spooled_replies() -> list[dict[str, Any]]:
    """Move every spooled reply into the ledger as THIS process's ``failed`` row (an already-ledgered row
    with that id is kept as it is), then delete its file. Returns the adopted rows so the caller arms the
    retry timer of each ``(platform, adapter_profile)``. A refused or unreadable file is kept and the
    others are still tried (one file must not hold back the rest); then :class:`SpoolAdoptionIncomplete`
    is raised, carrying the rows that were adopted. An unreadable file is never taken for an empty spool
    (G4-STARTUP-06): the caller retries it like a refused one."""
    adopted: list[dict[str, Any]] = []
    replies, unreadable = _read_spool()
    first_error: Optional[BaseException] = unreadable[0] if unreadable else None
    failed = len(unreadable)
    for reply in replies:
        try:
            adopted.append(_adopt_spooled_reply(reply))
        except Exception as exc:
            logger.warning("Spooled owed reply %s not adopted yet; its file is kept", reply.get("obligation_id"),
                           exc_info=True)
            failed += 1
            first_error = first_error or exc
    if failed:
        raise SpoolAdoptionIncomplete(adopted, failed) from first_error
    return adopted


def _adopt_spooled_reply(reply: dict[str, Any]) -> dict[str, Any]:
    """One spool file into the ledger. A refusal spool (``refused_at``) is stamped with the refusal's own
    time, never the adoption's, and also records that refusal on the row's original 'attempting' state
    (a row claimed again since then, ``updated_at`` later than the refusal, is left as it is): the
    platform's wait is the one it gave, across any restart."""
    now, (pid, started) = time.time(), _owner_stamp()
    profile = str(reply.get("adapter_profile")).strip() if reply.get("adapter_profile") else "default"
    refused_at = reply.get("refused_at")
    stamp = float(refused_at) if refused_at is not None else now
    error = (reply.get("last_error") or "spooled while the ledger refused writes")[:500]
    with _DB_LOCK, _transaction() as conn:
        conn.execute(
            """INSERT OR IGNORE INTO delivery_obligations
               (obligation_id, session_key, platform, chat_id, thread_id,
                content, state, attempts, created_at, updated_at,
                owner_pid, owner_started_at, adapter_profile, last_error)
               VALUES (?, ?, ?, ?, ?, ?, 'failed', 0, ?, ?, ?, ?, ?, ?)""",
            (reply["obligation_id"], reply.get("session_key") or "", reply["platform"], reply["chat_id"],
             reply.get("thread_id"), reply["content"], now, stamp, pid, started, profile, error))
        if refused_at is not None:
            # Only onto the same recipient's row (platform, chat, thread, bot profile), whichever spool
            # directory the file came from.
            conn.execute(
                """UPDATE delivery_obligations SET state='failed', updated_at=?, last_error=?
                   WHERE obligation_id=? AND state='attempting' AND updated_at <= ?
                     AND platform=? AND chat_id=? AND thread_id IS ?
                     AND COALESCE(adapter_profile, 'default')=?""",
                (stamp, error, reply["obligation_id"], stamp, reply["platform"], str(reply["chat_id"]),
                 reply.get("thread_id"), profile))
    unspool_owed_reply(reply["obligation_id"])
    return {**reply, "adapter_profile": profile}


def unspool_owed_reply(obligation_id: str) -> None:
    """Delete every copy of the row's spool file (durable spool and fallback directory): the ledger holds
    the row now, or the reply was sent."""
    for spool in _spool_dirs():
        (spool / f"{obligation_id}.json").unlink(missing_ok=True)


def _unspool_fallback_copy(obligation_id: str) -> None:
    """Delete the row's fallback copy only (:func:`_spool_refusal`), once the ledger holds its refusal."""
    fallback = _fallback_spool_dir()
    if fallback is not None:
        (fallback / f"{obligation_id}.json").unlink(missing_ok=True)


def spooled_turns() -> set[tuple[str, str]]:
    """``(session_key, turn_token)`` of every turn whose final reply waits in the spool: that crash-left
    turn is owed delivery from there, not a rerun. Only the exact turn: a session's other turns are
    recovered from their own transcript. A spooled reply without a turn token claims no turn, so at
    worst a reply is delivered twice, never a later turn's reply dropped."""
    return {(str(r["session_key"]), str(r["turn_token"])) for r in spooled_replies()
            if r.get("session_key") and r.get("turn_token")}


def mark_attempting(obligation_id: str) -> None:
    _update_state(obligation_id, "attempting")


def mark_delivered(obligation_id: str) -> None:
    _update_state(obligation_id, "delivered")


def mark_failed(obligation_id: str, error: str = "") -> None:
    _update_state(obligation_id, "failed", error=error)


def note_unrecorded_refusal(obligation_id: str, error: str, refused_at: float) -> None:
    """``mark_failed`` could not record the platform's refusal of this row's send: keep its deadline
    in this process (see ``_UNRECORDED_REFUSALS``) until :func:`record_refusal` lands it."""
    with _DB_LOCK:
        _UNRECORDED_REFUSALS[obligation_id] = (error, refused_at)


def keep_unrecorded_refusal(row: dict[str, Any], error: str, refused_at: float) -> bool:
    """``mark_failed`` could not record the platform's refusal (``error``, observed at ``refused_at``) of
    the send of ``row`` (the obligation's ledger row: obligation_id, session_key, platform, chat_id,
    thread_id, content, adapter_profile). Keep it: its deadline in this process at once
    (:func:`note_unrecorded_refusal`), and the exact row with the refusal's absolute time in the owed-reply
    spool, which boot adopts before any claim (:func:`spool_owed_reply`). True once spooled durably. When
    the spool refuses too, the same file goes to the fallback directory under the private runtime dir
    (:func:`_spool_refusal`): the wait then survives a process death, but not a host reboot (tmpfs), so
    False is returned and an error says so; without a private runtime dir, or when that copy fails too,
    the wait lives in this process only and the error says that. The caller keeps recording it
    (:func:`record_refusal_until_recorded`, given this same ``row``, ``error`` and ``refused_at``, which
    also retries the spool meanwhile). Every caller whose send outcome write can fail after a refusal
    goes through here, so the refusal keeps the same custody whichever send it refused."""
    note_unrecorded_refusal(row["obligation_id"], error, refused_at)
    try:
        if _spool_refusal(row, error, refused_at):
            return True
        logger.error("Final reply %s: the platform refused it (%s) and neither the ledger nor the spool "
                     "recorded that; its wait is kept in this process and in a fallback copy under the private "
                     "runtime dir, which survives a process death but NOT a host reboot (tmpfs, not durable)",
                     row["obligation_id"], error)
    except Exception:
        logger.error("Final reply %s: the platform refused it (%s) and neither the ledger nor the spool "
                     "recorded that, and no fallback copy was kept (%s); its wait is kept in this process only, "
                     "and a restart before it is recorded resends the reply without waiting (the reply itself "
                     "stays owed)", row["obligation_id"], error,
                     "the copy failed too" if _fallback_spool_dir() is not None
                     else "no private runtime dir: XDG_RUNTIME_DIR is unset or not private", exc_info=True)
    return False


async def record_refusal_until_recorded(obligation_id: str, spooled: bool, *, first_delay: float,
                                        max_delay: float, row: Optional[dict[str, Any]] = None,
                                        error: str = "", refused_at: Optional[float] = None) -> None:
    """Record a refusal kept by :func:`keep_unrecorded_refusal`, retrying with capped backoff until it
    lands or the row was claimed again (the kept deadline governs the row meanwhile); then drop its spool
    file, whose custody the ledger now holds (its fallback copy too, if one was written). While the refusal
    is in neither durable store (``spooled`` False and ``row``, the spool row :func:`keep_unrecorded_refusal`
    received, given), each retry also tries the spool again with the refusal's original ``error`` and
    ``refused_at`` (writing the fallback copy again while the spool refuses, :func:`_spool_refusal`):
    whichever durable store accepts it first makes that deadline survive a reboot too. While both stay
    unwritable it lives in this process and, at most, in the tmpfs fallback copy."""
    import asyncio

    delay = first_delay
    while True:
        try:
            if await asyncio.to_thread(record_refusal, obligation_id):
                logger.warning("delivery ledger: %s refusal recorded after retries", obligation_id)
            await asyncio.to_thread(unspool_owed_reply if spooled else _unspool_fallback_copy, obligation_id)
            return
        except Exception:
            logger.debug("delivery ledger: %s refusal not recorded yet", obligation_id, exc_info=True)
        if not spooled and row is not None and refused_at is not None:
            try:
                spooled = await asyncio.to_thread(_spool_refusal, row, error, refused_at)
                if spooled:
                    logger.warning("Final reply %s: its refusal (%s) is spooled durably now", obligation_id, error)
            except Exception:
                logger.debug("delivery ledger: %s refusal not spooled yet", obligation_id, exc_info=True)
        await asyncio.sleep(delay)
        delay = min(delay * 2, max_delay)


def record_refusal(obligation_id: str) -> bool:
    """Record a refusal kept by :func:`note_unrecorded_refusal` as the row's ``failed`` outcome, stamped
    with the refusal's own time so its deadline is the one the platform gave. False once nothing is left
    to record (the row was claimed again meanwhile, or already recorded): an outcome of an earlier send
    never overwrites a later one. Raises while the store refuses the write."""
    with _DB_LOCK:
        refusal = _UNRECORDED_REFUSALS.get(obligation_id)
        if refusal is None:
            return False
        error, refused_at = refusal
        with _transaction() as conn:
            conn.execute(
                """UPDATE delivery_obligations SET state='failed', updated_at=?, last_error=?
                   WHERE obligation_id=? AND state='attempting'""",
                (refused_at, error[:500] if error else None, obligation_id))
        del _UNRECORDED_REFUSALS[obligation_id]
        return True


def release_runtime_claim(obligation_id: str, error: str = "") -> bool:
    """Return an unsent runtime claim to ``failed`` without spending an attempt.

    Runtime recovery claims before clearing ``resume_pending`` so two reconnect paths cannot send the
    same row; if the flag cannot be cleared no send was attempted and the claim must not consume the
    redelivery budget. Fail-closed to the exact current process instance and ``attempting`` state."""
    pid, started = _owner_stamp()
    if started is None:
        return False
    with _DB_LOCK, _transaction() as conn:
        cursor = conn.execute(
            """UPDATE delivery_obligations
               SET state='failed', attempts=CASE
                       WHEN attempts > 0 THEN attempts - 1 ELSE 0 END,
                   updated_at=?, last_error=?
               WHERE obligation_id=? AND state='attempting'
                 AND owner_pid IS ? AND owner_started_at IS ?""",
            (time.time(), error[:500] if error else None, obligation_id, pid, started))
    return bool(cursor.rowcount)


def _update_state(obligation_id: str, state: str, error: str = "") -> None:
    with _DB_LOCK, _transaction() as conn:
        conn.execute(
            """UPDATE delivery_obligations
               SET state=?, updated_at=?, last_error=?
               WHERE obligation_id=?""",
            (state, time.time(), error[:500] if error else None, obligation_id))


def _claimed_row(oid, session_key, platform, chat_id, thread_id, content, attempts, profile, *,
                 needs_marker: bool, runtime: bool = False, flood: bool = False, stranded: bool = False,
                 last_error: Optional[str] = None) -> dict[str, Any]:
    """Claimed-row dict handed back for redelivery. A marked row names its own cause: ``flood`` (a reply
    the rate limit refused, possibly after accepting part of it) gets FLOOD_MARKER at boot or at runtime, a
    ``stranded`` attempt whose outcome this process never recorded gets UNCERTAIN_MARKER, a ``runtime``
    reconnect replay gets RECONNECTED_MARKER, and a boot-recovered crash keeps the runner's restart marker
    default. ``last_error`` is the row's pre-claim error, carried so a runtime claim that is released unsent
    goes back to ``failed`` with the same error and keeps its retry eligibility."""
    marker = (FLOOD_MARKER if flood else UNCERTAIN_MARKER if stranded
              else RECONNECTED_MARKER if runtime else None)
    return {"obligation_id": oid, "session_key": session_key, "platform": platform, "chat_id": chat_id,
            "thread_id": thread_id, "content": content, "needs_marker": needs_marker,
            **({"marker": marker} if needs_marker and marker else {}), "profile": profile,
            **({"runtime_recovery": True} if runtime else {}),
            **({"last_error": last_error} if last_error else {}), "attempts": attempts + 1}


def sweep_recoverable(now: Optional[float] = None, *, deliverable_platforms: Optional[set] = None,
                      deliverable_targets: Optional[set] = None) -> list[dict[str, Any]]:
    """Claim undelivered rows owned by dead processes; return them for redelivery.

    Claiming atomically re-stamps the owner to THIS process, moves the row to 'attempting' and increments
    ``attempts`` (the UPDATE is guarded on the previous owner stamp, so a second gateway racing the same
    sweep cannot double-claim). No row is given up on for its age or attempt count: every boot is
    another try. ``deliverable_platforms`` restricts claiming to platforms the caller can send on this
    boot (``attempts`` counts real sends and drives the backoff); ``deliverable_targets`` further scopes
    multiplexed gateways by exact ``(platform, adapter_profile)`` so one connected bot never claims, or
    sends, another bot's reply.

    A flood-refused row still inside its wait is adopted (owner re-stamped, no attempt spent) and
    returned flagged ``adopted`` with its ``not_before``: the caller clears its session's resume flag
    like any other claimed row, since the answer is in the ledger, but must not send it; the flood
    timer does once the wait has passed. An 'attempting' row whose spool file is still kept
    (:func:`_kept_spool_ids`: boot's adoption could not take it) is adopted the same way, flagged
    ``spool_file`` 'kept': that file may hold a refusal of its last send whose deadline only the file records
    (G4-STARTUP-07). The adoption of this process retries the file; adopting it records the refusal, and
    the retry timer resends the row once its own deadline has passed. A row whose file cannot even be
    looked up (``spool_file`` 'unknown', G4-STARTUP-09) is adopted the same way; :func:`pending_retries`
    lists it, so its retry worker looks again and resends it once the file is known absent. Every other
    row is claimed as usual. A legacy row without ``adapter_profile`` is normalised to
    ``'default'`` on claim or adoption (the caller only accepts such rows when it is not multiplexed),
    because the runtime sweep matches profiles exactly and could otherwise never claim it."""
    now, (pid, started) = now if now is not None else time.time(), _owner_stamp()
    kept = _kept_spool_ids()
    claimed: list[dict[str, Any]] = []
    with _DB_LOCK, _transaction() as conn:
        rows = conn.execute(
            """SELECT obligation_id, session_key, platform, chat_id, thread_id,
                      content, state, attempts, created_at,
                      owner_pid, owner_started_at, adapter_profile, last_error, updated_at
               FROM delivery_obligations
               WHERE state IN ('pending', 'attempting', 'failed')"""
        ).fetchall()
        for (oid, session_key, platform, chat_id, thread_id, content, state, attempts, created_at,
             owner_pid, owner_started_at, adapter_profile, last_error, updated_at) in rows:
            if _owner_alive(owner_pid, owner_started_at):
                continue  # a live gateway still owns this row
            if ((deliverable_platforms is not None and platform not in deliverable_platforms)
                    or (deliverable_targets is not None and (platform, adapter_profile) not in deliverable_targets)):
                continue  # no adapter this boot — claiming would spend an attempt on a no-op
            flood_row = state == "failed" and is_flood_error(last_error)
            spool_file = kept.lookup(oid) if state == "attempting" else SpoolFile.ABSENT
            withheld = spool_file is not SpoolFile.ABSENT
            if withheld or (flood_row and now < flood_not_before(updated_at, last_error)):
                # Still inside the platform's wait, or possibly inside one that only its kept spool file
                # records: adopt the dead owner's row without spending an attempt (state and error kept) so
                # this process's timer can claim it once the wait passes.
                cursor = conn.execute(
                    """UPDATE delivery_obligations
                       SET owner_pid=?, owner_started_at=?,
                           adapter_profile=COALESCE(adapter_profile, 'default')
                       WHERE obligation_id=? AND (owner_pid IS ? OR owner_pid=?)""",
                    (pid, started, oid, owner_pid, owner_pid))
                if cursor.rowcount:
                    if withheld:
                        _ADOPTED_UNSENT.add((oid, _failed_stamp(updated_at)))
                    claimed.append({
                        "obligation_id": oid, "session_key": session_key, "platform": platform,
                        "chat_id": chat_id, "thread_id": thread_id, "content": content,
                        "profile": adapter_profile or "default", "attempts": attempts, "adopted": True,
                        **({"spool_file": spool_file.value} if withheld
                           else {"not_before": flood_not_before(updated_at, last_error)})})
                continue
            # Every claim starts a send, so the row leaves 'pending'/'failed' for 'attempting' in the same
            # CAS: a boot killed inside the redelivery then leaves proof the platform may have it (next boot
            # marks it), and the runtime sweep, which only takes 'failed', cannot re-claim it mid-send. A
            # claimed flood row also drops its stale refusal, so an interrupted resend has no error.
            cursor = conn.execute(
                """UPDATE delivery_obligations
                   SET owner_pid=?, owner_started_at=?, attempts=attempts+1, updated_at=?,
                       adapter_profile=COALESCE(adapter_profile, 'default'), state='attempting',
                       last_error=CASE WHEN ? THEN NULL ELSE last_error END
                   WHERE obligation_id=? AND (owner_pid IS ? OR owner_pid=?)""",
                (pid, started, now, 1 if flood_row else 0, oid, owner_pid, owner_pid))
            if cursor.rowcount:
                # A never-claimed pending row was never sent: redeliver plainly. Anything else (crashed
                # mid-await, other rejection, a flood refusal whose earlier chunks the platform may have
                # accepted, or a pending row an older build already claimed and may have sent) carries
                # the marker.
                claimed.append(_claimed_row(oid, session_key, platform, chat_id, thread_id, content, attempts,
                                            adapter_profile or "default",
                                            needs_marker=state != "pending" or attempts > 0, flood=flood_row))
    return claimed


def sweep_failed_for_runtime(platform: str, now: Optional[float] = None, *,
                             profile: Optional[str] = None) -> list[dict[str, Any]]:
    """Claim this process's failed rows that are due for another send, for one adapter, and its
    stranded 'attempting' rows (no send holds them, ``STRANDED_ATTEMPT_SECONDS`` passed: the send's
    outcome was never recorded).

    ``profile`` scopes multiplexed gateways to the bot identity that owned the failed send (``None`` =
    primary/default adapter); unowned rows and rows owned by another process are left for the
    startup/dead-owner sweep. Startup recovery ignores rows owned by a live gateway, so a response
    rejected with ``send_path_degraded`` would stay stranded when only the adapter reconnects; this closes
    that gap without weakening ownership: only rows stamped to this exact process instance, only rows
    past their ``retry_not_before`` deadline, every update guarded by the prior owner stamp and state.
    Claimed rows always carry a marker (the failed send's ack is not safe to infer): the reconnect one,
    the rate-limit one for a flood-refused row, the uncertain one for a stranded attempt."""
    now, (pid, started) = now if now is not None else time.time(), _owner_stamp()
    if started is None:  # PID alone cannot distinguish this process from a stale row left after PID
        return []        # reuse; runtime replay is optional, so fail closed (startup recovery remains).
    expected_profile = "default" if not profile or profile == "default" else str(profile)
    kept = _kept_spool_ids()
    claimed: list[dict[str, Any]] = []
    with _DB_LOCK, _transaction() as conn:
        rows = conn.execute(
            """SELECT obligation_id, session_key, platform, chat_id, thread_id,
                      content, attempts, created_at, owner_pid,
                      owner_started_at, last_error, adapter_profile, updated_at, state
               FROM delivery_obligations
               WHERE state IN ('failed', 'attempting') AND platform=?""", (platform,)).fetchall()
        for (oid, session_key, row_platform, chat_id, thread_id, content, attempts, created_at,
             owner_pid, owner_started_at, last_error, adapter_profile, updated_at, state) in rows:
            # Exact process-start matching prevents PID reuse from stealing work.
            if adapter_profile != expected_profile or owner_pid != pid or owner_started_at != started:
                continue
            stranded = state == "attempting"
            if stranded:
                if _sending(oid):
                    continue  # a send of this row is running now
                due = _stranded_due(oid, updated_at, attempts, _UNRECORDED_REFUSALS, kept.lookup(oid),
                                    (oid, _failed_stamp(updated_at)) in _ADOPTED_UNSENT)
            else:
                due = retry_not_before(updated_at, last_error, attempts)
            if due is None or now < due:
                continue  # for the boot sweep, the spool's adoption or a later lookup, or not due yet
            # The claim clears the stale error: this is a fresh attempt, and if it is interrupted the next
            # boot must see 'attempting' with no proof of non-delivery, hence the marker.
            cursor = conn.execute(
                """UPDATE delivery_obligations
                   SET state='attempting', attempts=attempts+1, updated_at=?, last_error=NULL
                   WHERE obligation_id=? AND state=?
                     AND owner_pid IS ? AND owner_started_at IS ?""",
                (now, oid, state, owner_pid, owner_started_at))
            if cursor.rowcount:
                _UNRECORDED_REFUSALS.pop(oid, None)  # superseded by this fresh attempt
                _ADOPTED_UNSENT.discard((oid, _failed_stamp(updated_at)))
                # The failed send's ack may have been lost (reconnect) or its earlier chunks accepted
                # (flood): every runtime redelivery carries a marker. The pre-claim error rides along so a
                # claim released unsent keeps its flood retry eligibility.
                claimed.append(_claimed_row(oid, session_key, row_platform, chat_id, thread_id, content,
                                            attempts, adapter_profile, needs_marker=True, runtime=True,
                                            flood=is_flood_error(last_error), stranded=stranded,
                                            last_error=last_error))
    return claimed


def pending_retries(now: Optional[float] = None) -> list[dict[str, Any]]:
    """This process's owed rows that still await redelivery (failed, or attempting with no send holding
    them), one entry per adapter identity with the earliest deadline (``not_before``). The runner arms
    one redelivery timer per entry, so a row adopted at boot, skipped because its wait had not passed,
    rejected again, or whose send outcome was lost is never stranded. A row waiting for its KEPT spool file
    (:func:`_stranded_due`) is not listed: the adoption that takes the file arms its timer. A row whose
    file cannot be looked up (UNKNOWN, :class:`SpoolFile`) has no such adoption, so its entry is flagged
    ``eligibility_unknown`` (``not_before`` stays the earliest known deadline, ``None`` without one): its
    worker looks again with its read backoff and resends the row once the file is known absent, with no
    restart, new message or other wake (G4-STARTUP-09)."""
    now, (pid, started) = now if now is not None else time.time(), _owner_stamp()
    if started is None:
        return []
    with _DB_LOCK, _transaction() as conn:
        rows = conn.execute(
            """SELECT platform, adapter_profile, updated_at, last_error, attempts, obligation_id, state
               FROM delivery_obligations
               WHERE state IN ('failed', 'attempting') AND owner_pid IS ? AND owner_started_at IS ?""",
            (pid, started)).fetchall()
        refusals, adopted_unsent = dict(_UNRECORDED_REFUSALS), set(_ADOPTED_UNSENT)
    kept = _kept_spool_ids()
    earliest: dict[tuple, Optional[float]] = {}
    unknown: set[tuple] = set()
    for platform, adapter_profile, updated_at, last_error, attempts, oid, state in rows:
        key = (platform, adapter_profile or "default")
        if state == "attempting":
            if _sending(oid):
                continue
            spool_file = kept.lookup(oid)
            due = _stranded_due(oid, updated_at, attempts, refusals, spool_file,
                                (oid, _failed_stamp(updated_at)) in adopted_unsent)
            if due is None and spool_file is SpoolFile.UNKNOWN and oid not in refusals:
                unknown.add(key)
                earliest.setdefault(key, None)
        # Reconnect-only rows (a claim released because the adapter was gone) are re-claimed by the
        # reconnect sweep; a timer would claim and release them every tick until the adapter is back.
        elif is_reconnect_only(last_error):
            continue
        else:
            due = retry_not_before(updated_at, last_error, attempts)
        if due is None:
            continue
        if earliest.get(key) is None or due < earliest[key]:
            earliest[key] = due
    return [{"platform": platform, "profile": profile, "not_before": due,
             **({"eligibility_unknown": True} if (platform, profile) in unknown else {})}
            for (platform, profile), due in sorted(earliest.items())]


def _prune_unlocked(conn, now: float) -> None:
    """Retention DELETEs on the caller's open connection — must run inside the caller's transaction.
    Only finished rows are pruned: an owed row ('pending', 'attempting', 'failed') is never deleted,
    however many there are."""
    conn.execute(
        """DELETE FROM delivery_obligations
           WHERE state IN ('delivered', 'abandoned') AND updated_at < ?""", (now - _RETENTION_SECONDS,))
    total = conn.execute("SELECT COUNT(*) FROM delivery_obligations").fetchone()[0]
    if total > _MAX_ROWS:
        conn.execute(
            """DELETE FROM delivery_obligations WHERE obligation_id IN (
                 SELECT obligation_id FROM delivery_obligations
                 WHERE state IN ('delivered', 'abandoned')
                 ORDER BY CASE state WHEN 'delivered' THEN 0 ELSE 1 END, updated_at ASC
                 LIMIT ?)""", (total - _MAX_ROWS,))


def ledger_enabled(config: Optional[dict[str, Any]] = None) -> bool:
    """Read the ``gateway.delivery_ledger`` config gate (default on)."""
    try:
        if config is None:
            from hermes_cli.config import load_config
            config = load_config()
        value = (config.get("gateway") or {}).get("delivery_ledger", True)
        return value.strip().lower() not in {"false", "0", "no", "off"} if isinstance(value, str) else bool(value)
    except Exception:
        return True
