"""Ownership and result delivery for a locally launched, explicitly persistent Kanban job."""
import os
from pathlib import Path
from typing import TypedDict


class GuardOwner(TypedDict):
    board: str
    card: str
    run: int
    boot: str


def registered_owner() -> GuardOwner | None:
    """Read the dispatcher's bound run, independently of the command or its child environment."""
    from agent.delegation_context import owned_kanban_task
    card = owned_kanban_task()
    if not card or os.environ.get("HERMES_SESSION_SOURCE") != "kanban":
        return None
    return GuardOwner(board=os.environ["HERMES_KANBAN_DB"], card=card,
                      run=int(os.environ["HERMES_KANBAN_RUN_ID"]), boot=_boot())


def _boot() -> str:
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def same_process(entry, start_time) -> bool:
    pid = entry["pid"]
    try:
        if entry["guard_owner"]["boot"] != _boot() or entry["host_start_time"] is None:
            return False
        unit = entry.get("systemd_unit")
        if unit and not any(line.split(":")[-1].rstrip("/").endswith("/" + unit)
                            for line in Path(f"/proc/{pid}/cgroup").read_text().splitlines()):
            return False
        return entry["host_start_time"] == start_time(pid)
    except (FileNotFoundError, ProcessLookupError):
        return False


def deliver(owner: GuardOwner, session) -> None:
    """Attach the terminal outcome to its historical attempt, even after a later attempt starts."""
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect_closing
    with connect_closing(Path(owner["board"])) as conn, kb.write_txn(conn):
        key = owner["card"], owner["run"], session.id
        if conn.execute("SELECT 1 FROM task_events WHERE task_id=? AND run_id=? AND kind='terminal_finished' "
                        "AND json_extract(payload,'$.process')=?", key).fetchone():
            return
        kb._append_event(conn, owner["card"], "terminal_finished",
                         {"process": session.id, "completion_reason": session.completion_reason,
                          "exit_code": session.exit_code}, run_id=owner["run"])


def launch_entry(path, session_id, action):
    """Serialize the in-scope child's admission with recovery fencing a missing child."""
    import json
    from gateway.status import get_process_start_time
    from hermes_cli.active_sessions import _FileLock
    from utils import atomic_json_write

    with _FileLock(path.with_name(path.name + ".lock")):
        entries = json.loads(path.read_text())
        entry = next((item for item in entries if item["session_id"] == session_id), None)
        phase = entry.get("guard_launch") if entry else None
        if action == "recover":
            if phase not in ("prepared", "identified"):
                return entry
            # The scope may already exist even though its own admission has not returned.
            entry["guard_launch"] = ("confirmed" if phase == "identified"
                                      and same_process(entry, get_process_start_time) else "lost")
        elif action == "identify" and phase == "prepared":
            pid = os.getpid()
            birth = get_process_start_time(pid)
            if birth is None or entry["guard_owner"]["boot"] != _boot():
                raise RuntimeError("Cannot identify Kanban guard launcher")
            entry.update(pid=pid, host_start_time=birth, guard_launch="identified")
        elif action == "confirm" and phase in ("confirmed", "identified"):
            if entry["pid"] != os.getpid() or not same_process(entry, get_process_start_time):
                raise RuntimeError("Kanban guard did not enter its registered scope")
            entry["guard_launch"] = "confirmed"
        else:
            raise RuntimeError("Kanban guard launch is no longer pending")
        atomic_json_write(path, entries, fsync_dir=True)
        return entry


if __name__ == "__main__":
    import sys
    launch_entry(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
    os.execvp(sys.argv[4], sys.argv[4:])
