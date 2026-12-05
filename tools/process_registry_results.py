"""Bounded, profile-local receipts for completed terminal processes.

Receipts are read through process_manage, never replayed as notifications or
adopted as live PIDs. Each producer writes its own file so independent one-shot
parents cannot overwrite each other's results in the running-PID checkpoint.
"""

import json
import logging
import re
import time
from hermes_dir_acl import make_user_dir

from hermes_constants import get_hermes_home
from persistence import STORE_FAILURES
from utils import atomic_json_write

logger = logging.getLogger("tools.process_registry")

RESULT_RETENTION_SECONDS = 7 * 24 * 60 * 60
MAX_RETAINED_RESULTS = 64
_RESULT_FIELDS = (
    "id", "command", "cwd", "task_id", "owner_task_id", "session_key",
    "parent_session_id", "started_at", "exit_code", "completion_reason",
    "termination_source", "notify_on_complete",
)


def _result_paths():
    """Prune by completion time, not start time (jobs can take days)."""
    directory = get_hermes_home() / "logs" / "process-results"
    cutoff = time.time() - RESULT_RETENTION_SECONDS
    retained = []
    for path in directory.glob("proc_*.json"):
        try:
            modified = path.stat().st_mtime
            if modified < cutoff:
                path.unlink(missing_ok=True)
            else:
                retained.append((modified, path))
        except FileNotFoundError:
            continue  # Another producer pruned it.
    retained.sort(key=lambda item: (item[0], item[1].name), reverse=True)
    for _, path in retained[MAX_RETAINED_RESULTS:]:
        path.unlink(missing_ok=True)
    return [path for _, path in retained[:MAX_RETAINED_RESULTS]]


def save_completed_result(session) -> None:
    """Retain *session*'s completion receipt under this profile's logs. A hosted agent's process
    has none on this host: its command and output are the tenant's, kept in the live registry only."""
    if session.sandbox_key:
        return
    if session.guard_owner:
        from tools.environments.kanban_guard import deliver
        deliver(session.guard_owner, session)
    from agent.redact import redact_sensitive_text, redact_terminal_output
    from tools.process_registry import MAX_OUTPUT_CHARS

    with session._lock:
        record = {key: getattr(session, key) for key in _RESULT_FIELDS}
        record["output"] = session.output_buffer[-MAX_OUTPUT_CHARS:]
        # Durable scope custody (process_registry_scope_custody): the unit stays on the receipt
        # until its scope is verified empty or stopped, so a later interpreter can still stop it.
        record["systemd_unit"] = session.systemd_unit if session._scope_stop_pending else ""
        # Provenance, never released with custody: the scope the command ran in and what its cgroup did.
        record["scope_unit"] = session.scope_unit
        record["scope_bus"] = session.scope_bus
        record["scope_oom_killed"] = session.scope_oom_killed
    # Live-output opt-out must not persist raw credentials in durable receipts.
    record["output"] = redact_terminal_output(record["output"], record["command"], force=True)
    record["command"] = redact_sensitive_text(record["command"], code_file=True, force=True)
    directory = get_hermes_home() / "logs" / "process-results"
    try:
        from hermes_constants import assert_named_profile_home_live
        assert_named_profile_home_live(directory)
        make_user_dir(directory, mode=0o700, parents=True, exist_ok=True)
        atomic_json_write(directory / f"{session.id}.json", record, mode=0o600)
        _result_paths()
    except OSError:
        # Preserve live delivery on disk failure, but never silently claim durability.
        logger.warning("Could not retain completed process result %s", session.id, exc_info=True)


def _result_path(session_id: str):
    return get_hermes_home() / "logs" / "process-results" / f"{session_id}.json"


def load_result_record(session_id: str) -> dict | None:
    """The raw retained receipt of *session_id* (no ownership filter: registry-internal use)."""
    try:
        record = json.loads(_result_path(session_id).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) and record.get("id") == session_id else None


def forget_result_scope(session_id: str) -> None:
    """The receipt's scope was stopped or found empty: drop the unit, keep everything else."""
    record = load_result_record(session_id)
    if not record or not record.get("systemd_unit"):
        return
    record["systemd_unit"] = ""
    try:
        atomic_json_write(_result_path(session_id), record, mode=0o600)
    except OSError:
        logger.warning("Could not release the scope on process result %s", session_id, exc_info=True)


def _owns_result(owner: str, parent: str | None) -> bool:
    if not parent:
        return False
    if owner == parent:
        return True
    from persistence_assembly import open_persistence_reader, profile_scope

    # Pure lineage read on the hot path of every retained-result load; a writable open here
    # was one more writer handle per call inside the gateway (#100896).
    with open_persistence_reader(profile_scope().profile_dir) as persistence:
        return persistence.lineage.tip(parent) == owner


def load_completed_results(prefix: str = "") -> dict:
    """Restore read-only snapshots; no process handles, watchers, or queue events."""
    from tools.process_registry import ProcessSession

    from gateway.session_context import get_session_env
    from tools.environments.sandbox_scope import hosted_scope

    owner = get_session_env("HERMES_SESSION_ID", "")
    # A hosted agent's processes leave no receipt here and it sees no local one: never read or prune them.
    if not owner or hosted_scope() is not None:
        return {}
    results = {}
    try:
        paths = _result_paths()
    except OSError:
        logger.warning("Could not read retained process results", exc_info=True)
        return results
    for path in paths:
        if not path.stem.startswith(prefix):
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8-sig"))
            if record["id"] != path.stem or not re.fullmatch(r"proc_[\w]+", record["id"]):
                continue
            if not _owns_result(owner, record.get("parent_session_id")):
                continue
            unit = record.get("systemd_unit") or ""  # absent on receipts written before scope custody
            session = ProcessSession(
                **{key: record[key] for key in _RESULT_FIELDS},
                # Receipts written before processes carried a sandbox are a local activity's.
                sandbox_key=record.get("sandbox_key", ""), exited=True, output_buffer=record["output"],
                systemd_unit=unit, scope_bus=record.get("scope_bus"), _scope_stop_pending=bool(unit),
                # Absent on receipts written before scope provenance: unknown, not inferred from custody.
                scope_unit=record.get("scope_unit", ""), scope_oom_killed=record.get("scope_oom_killed"),
            )
            session._completion_event.set()
            results[session.id] = session
        except (OSError, ValueError, KeyError, TypeError, *STORE_FAILURES):
            logger.debug("Skipping unreadable process result %s", path.name, exc_info=True)
    return results
