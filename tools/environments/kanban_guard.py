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
