"""Tests for the kanban worker turn-end stop guard."""

from __future__ import annotations

import pytest

from agent.kanban_stop import (
    build_kanban_stop_nudge,
    card_persisted_scheduled_handoff,
    kanban_stop_nudge_enabled,
    session_called_kanban_terminal,
)


@pytest.fixture
def clear_kanban_env(monkeypatch):
    for var in (
        "HERMES_KANBAN_TASK",
        "HERMES_KANBAN_STOP_NUDGE",
        "HERMES_KANBAN_DB",
        "HERMES_KANBAN_RUN_ID",
        "HERMES_KANBAN_CLAIM_LOCK",
    ):
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


def test_env_can_disable(clear_kanban_env):
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_abc")
    clear_kanban_env.setenv("HERMES_KANBAN_STOP_NUDGE", "0")
    assert kanban_stop_nudge_enabled() is False
    assert build_kanban_stop_nudge(messages=[]) is None


def test_nudge_disabled_inside_delegated_child(clear_kanban_env):
    from agent.delegation_context import delegated_child_context

    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_parent")

    assert kanban_stop_nudge_enabled() is True
    with delegated_child_context():
        assert kanban_stop_nudge_enabled() is False
        assert build_kanban_stop_nudge(messages=[]) is None
    assert kanban_stop_nudge_enabled() is True


def test_nudge_disabled_inside_non_dispatcher_context(clear_kanban_env):
    from agent.delegation_context import non_dispatcher_owned_context

    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_parent")

    assert kanban_stop_nudge_enabled() is True
    with non_dispatcher_owned_context():
        assert kanban_stop_nudge_enabled() is False
        assert build_kanban_stop_nudge(messages=[]) is None
    assert kanban_stop_nudge_enabled() is True


def test_nudge_when_no_terminal_tool(clear_kanban_env):
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_46be8aa5")
    messages = [
        {"role": "user", "content": "work kanban task"},
        {
            "role": "assistant",
            "content": "Let me write the comprehensive recipe.",
            "tool_calls": [
                {
                    "id": "1",
                    "type": "function",
                    "function": {"name": "kanban_heartbeat", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "name": "kanban_heartbeat", "tool_call_id": "1", "content": "ok"},
    ]
    nudge = build_kanban_stop_nudge(messages=messages, attempts=0)
    assert nudge is not None
    assert "kanban_complete" in nudge
    assert "kanban_block" in nudge
    assert "t_46be8aa5" in nudge


def test_no_nudge_after_kanban_complete(clear_kanban_env):
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_abc")
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "1",
                    "type": "function",
                    "function": {"name": "kanban_complete", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "name": "kanban_complete", "tool_call_id": "1", "content": "done"},
    ]
    assert session_called_kanban_terminal(messages) is True
    assert build_kanban_stop_nudge(messages=messages) is None


# ── Integration: agent nudge + dispatcher bounded retry ──────────────
# These tests verify the two layers compose correctly: the agent-side
# nudge fires first (up to 2 attempts), and if the worker still exits
# without a terminal call, the dispatcher's bounded retry (streak of 3)
# handles it.  See also tests/hermes_cli/test_kanban_core_functionality.py
# for the dispatcher-side streak tests.


@pytest.mark.parametrize(
    "tool_name,who",
    [
        ("kanban_request_review", "build worker handing off for same-card review"),
        ("kanban_request_changes", "review agent sending the card back"),
        ("kanban_schedule", "worker parking the card on a timed wait"),
    ],
)
def test_no_nudge_after_handoff_tool(clear_kanban_env, tool_name, who):
    """Handoff tools end the worker's turn just like complete/block.

    Both move the card out of ``running``, and the worker is told to call
    them — goals.py's continuation/finalize prompts name
    ``kanban_request_review``; the force-loaded sdlc-review skill names
    ``kanban_request_changes``. Nudging afterwards asks a worker that did
    the right thing to close a card it must not close.
    """
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_handoff")
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "1",
                    "type": "function",
                    "function": {"name": tool_name, "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "name": tool_name, "tool_call_id": "1", "content": "ok"},
    ]
    assert session_called_kanban_terminal(messages) is True, who
    assert build_kanban_stop_nudge(messages=messages) is None


def test_nudge_still_fires_for_non_terminal_kanban_tool(clear_kanban_env):
    """Widening the set must not swallow the case the guard exists for."""
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_abc")
    messages = [
        {
            "role": "assistant",
            "content": "Let me open the review next.",
            "tool_calls": [
                {
                    "id": "1",
                    "type": "function",
                    "function": {"name": "kanban_comment", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "name": "kanban_comment", "tool_call_id": "1", "content": "ok"},
    ]
    assert session_called_kanban_terminal(messages) is False
    nudge = build_kanban_stop_nudge(messages=messages)
    assert nudge is not None
    # The nudge offers every worker exit, not just close-out; a card that must go
    # through review must never be steered to ``kanban_complete`` alone.
    assert "kanban_request_review" in nudge and "kanban_block" in nudge


# ── Persisted CLI schedule handoff ───────────────────────────────────


def _setup_claimed_task(tmp_path, *, claimer: str = "worker-lock-1"):
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc

    db_path = tmp_path / "kanban.db"
    conn = kbc.connect(db_path)
    tid = kb.create_task(conn, title="observed task")
    claimed = kb.claim_task(conn, tid, claimer=claimer)
    assert claimed is not None
    assert claimed.current_run_id is not None
    return db_path, conn, tid, int(claimed.current_run_id), claimed.claim_lock


def test_no_nudge_after_persisted_cli_schedule(clear_kanban_env, tmp_path):
    """A fenced CLI ``hermes kanban schedule`` ends the run and parks the card in
    ``scheduled`` without invoking the ``kanban_schedule`` tool; the guard must
    recognize the persisted handoff and not demand another transition."""
    from hermes_cli import kanban_db as kb

    db_path, conn, tid, run_id, lock = _setup_claimed_task(tmp_path)
    try:
        assert kb.schedule_task(
            conn,
            tid,
            reason="waiting on fenced observer proc_1188a6a080c8",
            expected_run_id=run_id,
        )
    finally:
        conn.close()

    clear_kanban_env.setenv("HERMES_KANBAN_DB", str(db_path))
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", tid)
    clear_kanban_env.setenv("HERMES_KANBAN_RUN_ID", str(run_id))
    clear_kanban_env.setenv("HERMES_KANBAN_CLAIM_LOCK", lock)

    messages = [
        {"role": "user", "content": "work kanban task"},
        {
            "role": "assistant",
            "content": "Scheduled the card via CLI; observer is active.",
            "tool_calls": [
                {
                    "id": "1",
                    "type": "function",
                    "function": {"name": "terminal", "arguments": '{"command": "hermes kanban schedule"}'},
                }
            ],
        },
        {"role": "tool", "name": "terminal", "tool_call_id": "1", "content": f"Scheduled {tid}"},
    ]
    assert session_called_kanban_terminal(messages) is False
    assert card_persisted_scheduled_handoff() is True
    assert build_kanban_stop_nudge(messages=messages) is None


def test_nudge_still_fires_when_card_still_running(clear_kanban_env, tmp_path):
    """If the card is still ``running`` with an active run, the guard still warns."""
    db_path, conn, tid, run_id, lock = _setup_claimed_task(tmp_path)
    conn.close()

    clear_kanban_env.setenv("HERMES_KANBAN_DB", str(db_path))
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", tid)
    clear_kanban_env.setenv("HERMES_KANBAN_RUN_ID", str(run_id))
    clear_kanban_env.setenv("HERMES_KANBAN_CLAIM_LOCK", lock)

    assert card_persisted_scheduled_handoff() is False
    nudge = build_kanban_stop_nudge(messages=[])
    assert nudge is not None
    assert tid in nudge


def test_nudge_unchanged_when_unfenced_even_if_scheduled(clear_kanban_env, tmp_path):
    """Without ``HERMES_KANBAN_RUN_ID`` (unfenced), the DB shortcut does not trigger."""
    from hermes_cli import kanban_db as kb

    db_path, conn, tid, run_id, _lock = _setup_claimed_task(tmp_path)
    try:
        assert kb.schedule_task(conn, tid, reason="parked", expected_run_id=run_id)
    finally:
        conn.close()

    clear_kanban_env.setenv("HERMES_KANBAN_DB", str(db_path))
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", tid)

    assert card_persisted_scheduled_handoff() is False
    assert build_kanban_stop_nudge(messages=[]) is not None


def test_nudge_still_fires_when_run_id_or_claim_lock_mismatches(clear_kanban_env, tmp_path):
    """A stale/mismatched run fence or claim lock must not suppress the guard."""
    from hermes_cli import kanban_db as kb

    db_path, conn, tid, run_id, lock = _setup_claimed_task(tmp_path, claimer="worker-lock-a")
    try:
        assert kb.schedule_task(conn, tid, reason="parked", expected_run_id=run_id)
    finally:
        conn.close()

    clear_kanban_env.setenv("HERMES_KANBAN_DB", str(db_path))
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", tid)
    clear_kanban_env.setenv("HERMES_KANBAN_RUN_ID", str(run_id + 1))
    clear_kanban_env.setenv("HERMES_KANBAN_CLAIM_LOCK", lock)
    assert card_persisted_scheduled_handoff() is False
    assert build_kanban_stop_nudge(messages=[]) is not None

    clear_kanban_env.setenv("HERMES_KANBAN_RUN_ID", str(run_id))
    clear_kanban_env.setenv("HERMES_KANBAN_CLAIM_LOCK", "worker-lock-other")
    assert card_persisted_scheduled_handoff() is False
    assert build_kanban_stop_nudge(messages=[]) is not None


def test_nudge_still_fires_when_scheduled_run_not_terminal(clear_kanban_env, tmp_path):
    """If the latest run is not terminal (``ended_at IS NULL``), the guard still warns."""
    from hermes_cli import kanban_db as kb

    db_path, conn, tid, run_id, lock = _setup_claimed_task(tmp_path)
    try:
        assert kb.schedule_task(conn, tid, reason="parked", expected_run_id=run_id)
        conn.execute("UPDATE task_runs SET ended_at = NULL WHERE id = ?", (run_id,))
        conn.commit()
    finally:
        conn.close()

    clear_kanban_env.setenv("HERMES_KANBAN_DB", str(db_path))
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", tid)
    clear_kanban_env.setenv("HERMES_KANBAN_RUN_ID", str(run_id))
    clear_kanban_env.setenv("HERMES_KANBAN_CLAIM_LOCK", lock)

    assert card_persisted_scheduled_handoff() is False
    assert build_kanban_stop_nudge(messages=[]) is not None


def test_nudge_unchanged_when_unscheduled(clear_kanban_env, tmp_path):
    """An unscheduled ``ready`` card with no terminal run still triggers the guard."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc

    db_path = tmp_path / "kanban.db"
    conn = kbc.connect(db_path)
    try:
        tid = kb.create_task(conn, title="unscheduled task")
    finally:
        conn.close()

    clear_kanban_env.setenv("HERMES_KANBAN_DB", str(db_path))
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", tid)
    clear_kanban_env.setenv("HERMES_KANBAN_RUN_ID", "1")

    assert card_persisted_scheduled_handoff() is False
    assert build_kanban_stop_nudge(messages=[]) is not None
