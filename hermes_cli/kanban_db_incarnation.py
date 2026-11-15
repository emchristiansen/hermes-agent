"""Exact attempt reads for dispatcher, finalizer and lifecycle consumers."""
from __future__ import annotations

import sqlite3
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hermes_cli.kanban_db import Run


def get_run(conn: sqlite3.Connection, run_id: int) -> Run | None:
    from hermes_cli.kanban_db import Run
    row = conn.execute("SELECT * FROM task_runs WHERE id = ?", (int(run_id),)).fetchone()
    return Run.from_row(row) if row else None


def latest_run(conn: sqlite3.Connection, task_id: str) -> Run | None:
    """Return the most recent run regardless of outcome (active or closed)."""
    from hermes_cli.kanban_db import Run
    row = conn.execute(
        "SELECT * FROM task_runs WHERE task_id = ? "
        "ORDER BY started_at DESC, id DESC LIMIT 1", (task_id,),
    ).fetchone()
    return Run.from_row(row) if row else None
