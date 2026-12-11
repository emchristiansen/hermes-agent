"""Turn-end guard for kanban workers, which must end with a terminal board tool that hands
the card to whoever owns it next (``kanban_complete``, ``kanban_block``,
``kanban_request_review``, ``kanban_request_changes``). Some models narrate the next step
and stop with no tool calls; Hermes treats that as a clean exit → ``rc=0`` → dispatcher
``protocol_violation``. Policy-only: return a bounded synthetic nudge so the loop continues
instead of exiting.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any, Iterable, Optional

from agent.delegation_context import owned_kanban_task


# Every tool that ends this worker's responsibility for the card, not just the two that
# close it out: ``kanban_request_review`` moves it to ``review`` (goals.py's continuation /
# finalize prompts tell builders to call it) and ``kanban_request_changes`` returns it to
# ``ready`` (the sdlc-review skill tells reviewers to). Nudging after either asks a worker
# that did the right thing to ``kanban_complete`` a card it must not close.
_TERMINAL_KANBAN_TOOLS = frozenset({
    "kanban_complete",
    "kanban_block",
    "kanban_schedule",
    "kanban_request_review",
    "kanban_request_changes",
})

_DEFAULT_MAX_ATTEMPTS = 2


def kanban_stop_nudge_enabled() -> bool:
    """On when ``HERMES_KANBAN_TASK`` is set for the dispatcher-owned worker, unless
    ``HERMES_KANBAN_STOP_NUDGE`` disables it. In-process delegate_task children and cron runs
    inherit the env var but own no board task and carry no kanban toolset."""
    if (os.environ.get("HERMES_KANBAN_STOP_NUDGE") or "").strip().lower() in {"0", "false", "no", "off"}:
        return False
    return bool(owned_kanban_task())


def _tool_call_name(tc: Any) -> str:
    """Tool name from a dict or object tool call (``function.name`` first, then ``name``)."""
    if isinstance(tc, dict):
        fn = tc.get("function")
        return str((fn.get("name") if isinstance(fn, dict) else tc.get("name")) or "")
    fn = getattr(tc, "function", None)
    return str((getattr(fn, "name", "") if fn is not None else getattr(tc, "name", "")) or "")


def session_called_kanban_terminal(messages: Iterable[dict] | None) -> bool:
    """True if this conversation already invoked a terminal kanban tool."""
    for msg in filter(lambda m: isinstance(m, dict), messages or ()):
        role = msg.get("role")
        if role == "assistant" and any(
            _tool_call_name(tc) in _TERMINAL_KANBAN_TOOLS for tc in msg.get("tool_calls") or []
        ):
            return True
        if role == "tool" and str(msg.get("name") or "") in _TERMINAL_KANBAN_TOOLS:
            return True
    return False


def card_persisted_scheduled_handoff(
    task_id: Optional[str] = None,
    *,
    db_path: Optional[str] = None,
    run_id: Optional[int | str] = None,
    claim_lock: Optional[str] = None,
) -> bool:
    """True when this worker's fenced run persisted a ``scheduled`` handoff in the board DB
    (e.g. via ``hermes kanban schedule`` in the terminal rather than the ``kanban_schedule`` tool).

    Fail-closed: requires a task id, an existing ``HERMES_KANBAN_DB``, and a fenced
    ``HERMES_KANBAN_RUN_ID`` whose latest ``task_runs`` row is terminal with
    ``status='scheduled'`` and ``outcome='scheduled'``, while ``tasks`` is ``scheduled`` with
    ``current_run_id IS NULL``. When ``HERMES_KANBAN_CLAIM_LOCK`` is present it must also match
    the closed run's ``claim_lock``.
    """
    tid = (task_id if task_id is not None else owned_kanban_task() or "").strip()
    if not tid:
        return False

    raw_db = db_path if db_path is not None else os.environ.get("HERMES_KANBAN_DB")
    db = (raw_db or "").strip()
    if not db or not Path(db).is_file():
        return False

    raw_run_id = run_id if run_id is not None else os.environ.get("HERMES_KANBAN_RUN_ID")
    run_id_str = str(raw_run_id if raw_run_id is not None else "").strip()
    if not run_id_str:
        return False
    try:
        expected_run_id = int(run_id_str)
    except ValueError:
        return False

    raw_lock = claim_lock if claim_lock is not None else os.environ.get("HERMES_KANBAN_CLAIM_LOCK")
    lock_env = str(raw_lock if raw_lock is not None else "").strip()

    try:
        conn = sqlite3.connect(f"{Path(db).absolute().as_uri()}?mode=ro", uri=True)
        try:
            conn.row_factory = sqlite3.Row
            task_row = conn.execute(
                "SELECT status, current_run_id FROM tasks WHERE id = ?",
                (tid,),
            ).fetchone()
            if task_row is None:
                return False
            if (task_row["status"] or "") != "scheduled":
                return False
            if task_row["current_run_id"] is not None:
                return False

            latest = conn.execute(
                "SELECT id, status, outcome, ended_at, claim_lock "
                "FROM task_runs WHERE task_id = ? ORDER BY id DESC LIMIT 1",
                (tid,),
            ).fetchone()
            if latest is None:
                return False
            if int(latest["id"]) != expected_run_id:
                return False
            if latest["ended_at"] is None:
                return False
            if (latest["status"] or "") != "scheduled":
                return False
            if (latest["outcome"] or "") != "scheduled":
                return False
            if lock_env and (latest["claim_lock"] or "") != lock_env:
                return False
            return True
        finally:
            conn.close()
    except Exception:
        return False


def build_kanban_stop_nudge(
    *,
    messages: Iterable[dict] | None = None,
    attempts: int = 0,
    max_attempts: int = _DEFAULT_MAX_ATTEMPTS,
    task_id: Optional[str] = None,
) -> Optional[str]:
    """Synthetic follow-up when a kanban worker exits without a terminal tool; ``None`` when
    the guard should not fire (not a kanban worker, already completed/blocked/scheduled, budget exhausted)."""
    if (
        not kanban_stop_nudge_enabled()
        or attempts >= max_attempts
        or session_called_kanban_terminal(messages)
        or card_persisted_scheduled_handoff(task_id=task_id)
    ):
        return None

    tid = (task_id or os.environ.get("HERMES_KANBAN_TASK") or "").strip() or "this task"
    # The transcript is the status source: this text is only reached when the session made no
    # handoff call, so it never tells a worker to close a card it already sent to review.
    # Ending a turn is not an obstacle. Listing ``kanban_block`` as an equal exit made workers that
    # stopped early block their own unfinished, unblocked work (Cryo t_7752959d runs 25385, 25387
    # and 25388), so the nudge sends unfinished work back to work and keeps block for a real obstacle.
    return (
        "[System: You are a Hermes kanban worker. A plain-text reply is NOT a "
        "terminal state for the board.\n\n"
        f"Task `{tid}` has not been handed off: this session made no terminal board "
        "call (`kanban_complete` / `kanban_request_review` / `kanban_block`). Ending now "
        "causes a protocol violation (clean exit with the card still `running`).\n\n"
        "Ending your turn is not a reason to stop, and this message is not one either. "
        "Do this immediately in your next response — do not narrate intent:\n"
        "1. If authorized work remains that you can do now, keep doing it: make the next "
        "edit, run the next check, and continue until the result is done.\n"
        "2. When the work is done, call `kanban_complete(summary=..., artifacts=[...])` if it "
        "needs no review, or `kanban_request_review(summary=...)` if it is a code change that "
        "needs same-card review. Reviewers approve with `kanban_complete` or send the card "
        "back with `kanban_request_changes(reason=...)`.\n"
        "3. Call `kanban_block(reason=...)` only for a concrete obstacle outside your "
        "control that stops all remaining work: name the missing input, who provides it and "
        "when work can resume. Unfinished work, a long task or the end of a turn is not such "
        "an obstacle.\n\n"
        "Never end a turn with only a promise of future action. Repeated "
        "protocol violations will block this task and require manual intervention.]"
    )


__all__ = [
    "build_kanban_stop_nudge",
    "card_persisted_scheduled_handoff",
    "kanban_stop_nudge_enabled",
    "session_called_kanban_terminal",
]
