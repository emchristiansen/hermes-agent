"""Tests for typed block reasons + the unblock-loop breaker.

Covers the built-in fix for the kanban "blocked loop" — a worker blocks a
task, a cron unblocks it, the worker re-blocks for the same reason, repeat
forever. The fix gives ``block_task`` a typed ``kind`` and a persistent
``block_recurrences`` counter:

* ``dependency`` blocks route to ``todo`` (parent-gated, auto-resumed) and
  never enter the human ``blocked`` bucket a cron would keep unblocking —
  unless no parent is open, in which case the wait can never be satisfied
  and the block is recorded as ``needs_input`` (sticky, loop-counted).
* ``needs_input`` / ``capability`` / un-typed blocks land in ``blocked``;
  each same-cause re-block after an unblock increments ``block_recurrences``,
  and at ``BLOCK_RECURRENCE_LIMIT`` the task routes to ``triage`` for a human.
* ``unblock_task`` deliberately does NOT reset ``block_recurrences`` (the
  amnesia that let the loop run unbounded).
* A successful ``complete_task`` resets the loop memory.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pytest

from hermes_cli import kanban as kanban_cli
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from tools.process_registry import ProcessSession, process_registry


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _running_task(conn, title="t", parents=()):
    """Create a task (linked under ``parents`` first) and drive it to ``running`` so block_task can act."""
    tid = kb.create_task(conn, title=title, assignee="worker")
    for parent in parents:
        kb.link_tasks(conn, parent_id=parent, child_id=tid)
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status='ready' WHERE id=?", (tid,))
    claimed = kb.claim_task(conn, tid, claimer="worker")
    assert claimed is not None
    return tid


def _make_running_again(conn, tid):
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status='ready' WHERE id=?", (tid,))
    assert kb.claim_task(conn, tid, claimer="worker") is not None


# ---------------------------------------------------------------------------
# Loop breaker
# ---------------------------------------------------------------------------










def test_block_loop_detected_event_emitted(kanban_home: Path) -> None:
    with kbc.connect_closing() as conn:
        tid = _running_task(conn)
        kb.block_task(conn, tid, reason="x", kind="capability")
        kb.unblock_task(conn, tid)
        _make_running_again(conn, tid)
        kb.block_task(conn, tid, reason="x", kind="capability")
        events = [e for e in kb.list_events(conn, tid)
                  if e.kind == "block_loop_detected"]
        assert events, "expected a block_loop_detected event"
        payload = events[-1].payload or {}
        assert payload.get("recurrences") == 2
        assert payload.get("kind") == "capability"


# ---------------------------------------------------------------------------
# Dependency routing
# ---------------------------------------------------------------------------


def test_dependency_then_parent_done_promotes(kanban_home: Path) -> None:
    """A dependency-parked child becomes ready once its parent completes."""
    with kbc.connect_closing() as conn:
        parent = kb.create_task(conn, title="parent", assignee="worker")
        child = _running_task(conn, title="child")
        kb.link_tasks(
            conn,
            parent_id=parent,
            child_id=child,
            expected_child_run_id=kb.get_task(conn, child).current_run_id,
        )
        kb.block_task(conn, child, reason="wait", kind="dependency")
        assert kb.get_task(conn, child).status == "todo"
        # Finish the parent, then let recompute_ready run.
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='ready' WHERE id=?", (parent,))
        kb.claim_task(conn, parent, claimer="worker")
        kb.complete_task(conn, parent, result="done")
        kb.recompute_ready(conn)
        assert kb.get_task(conn, child).status == "ready"


def test_dependency_block_with_terminal_parents_parks_then_escalates(
    kanban_home: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """A ``dependency`` block whose parents are all terminal can never be
    satisfied by ``recompute_ready``: it must park in ``blocked`` as
    ``needs_input`` (no ``dependency_wait``, no re-promotion), say so on the
    CLI, and count toward the loop breaker so a re-block after an unblock
    reaches ``triage``."""
    with kbc.connect_closing() as conn:
        parent = kb.create_task(conn, title="already-done-parent", assignee="worker")
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='done' WHERE id=?", (parent,))
        # The edge exists before the run: link_tasks refuses to gate a running child retroactively.
        child = _running_task(conn, title="child-of-done", parents=(parent,))

        # `hermes kanban block <child> --kind dependency waiting on upstream`
        args = argparse.Namespace(task_id=child, ids=None, reason=["waiting", "on", "upstream"], kind="dependency")
        assert kanban_cli._cmd_block(args) == 0
        assert "needs_input" in capsys.readouterr().out
        parked = kb.get_task(conn, child)
        assert (parked.status, parked.block_kind, parked.block_recurrences) == ("blocked", "needs_input", 1)
        events = kb.list_events(conn, child)
        assert not [e for e in events if e.kind == "dependency_wait"]
        blocked = [e for e in events if e.kind == "blocked"][-1].payload
        assert (blocked["requested_kind"], blocked["rekind_reason"]) == ("dependency", "no_open_parent")
        assert kb.recompute_ready(conn) == 0
        assert kb.get_task(conn, child).status == "blocked"

        # A cron/human unblocks; the worker re-declares the same impossible wait.
        assert kb.unblock_task(conn, child)
        assert kb.claim_task(conn, child, claimer="worker") is not None
        assert kb.block_task(conn, child, reason="still waiting", kind="dependency")
        assert kb.get_task(conn, child).status == "triage"
        loop = [e for e in kb.list_events(conn, child) if e.kind == "block_loop_detected"][-1].payload
        assert loop["recurrences"] == kb.BLOCK_RECURRENCE_LIMIT


def test_dependency_block_with_open_parent_stays_parked_across_dispatch_tick(
    kanban_home: Path, all_assignees_spawnable,
) -> None:
    """Control: a genuine wait on an incomplete parent parks in ``todo``
    without counting a recurrence, survives a dispatch tick unspawned, and
    resumes once the parent finishes."""
    spawns: list[str] = []

    def fake_spawn(task, workspace, board=None):
        spawns.append(task.id)
        return 4242

    with kbc.connect() as conn:
        parent = kb.create_task(conn, title="open-parent", assignee="alice")
        # Linked while todo (a running child cannot be gated retroactively); the parent then stays
        # open while the child runs — the reopened-parent shape, forced the same way the loop below does.
        child = kb.create_task(conn, title="waiter", assignee="worker")
        kb.link_tasks(conn, parent_id=parent, child_id=child)
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='running' WHERE id=?", (child,))
        for _ in range(kb.BLOCK_RECURRENCE_LIMIT + 1):
            assert kb.block_task(conn, child, reason="wait", kind="dependency")
            parked = kb.get_task(conn, child)
            assert (parked.status, parked.block_kind, parked.block_recurrences) == ("todo", "dependency", 0)
            with kb.write_txn(conn):
                conn.execute("UPDATE tasks SET status='running' WHERE id=?", (child,))
        assert kb.block_task(conn, child, reason="wait", kind="dependency")
        kbd.dispatch_once(conn, spawn_fn=fake_spawn)
        assert kb.get_task(conn, child).status == "todo"
        assert child not in spawns
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='ready' WHERE id=?", (parent,))
        kb.claim_task(conn, parent, claimer="alice")
        kb.complete_task(conn, parent, result="done")
        res2 = kbd.dispatch_once(conn, spawn_fn=fake_spawn)
        assert child in [row[0] for row in res2.spawned]


# ---------------------------------------------------------------------------
# Live fenced waiters and callbacks (must not trip block-loop triage)
# ---------------------------------------------------------------------------


def _register_live_waiter(
    proc_id: str,
    command: str,
    *,
    persist_on_release: bool = True,
    exited: bool = False,
) -> ProcessSession:
    session = ProcessSession(
        id=proc_id,
        command=command,
        pid=os.getpid(),
        pid_scope="host",
        host_start_time=process_registry._safe_host_start_time(os.getpid()),
        persist_on_release=persist_on_release,
        exited=exited,
    )
    with process_registry._lock:
        process_registry._running[proc_id] = session
    return session


def _unregister_waiter(proc_id: str) -> None:
    with process_registry._lock:
        process_registry._running.pop(proc_id, None)


def test_waiting_with_live_waiter_does_not_triage(kanban_home: Path) -> None:
    """A card waiting on an open landing ticket with a live persistent waiter
    must park in ``blocked`` without triggering ``block_loop_detected`` triage
    (incident t_1922b04f run 30772)."""
    proc_id = "proc_waiter_12944"
    with kbc.connect_closing() as conn:
        tid = _running_task(conn, title="landing-wait-ordinary")
        assert kb.block_task(conn, tid, reason="earlier transient wait", kind="transient")
        assert kb.get_task(conn, tid).block_recurrences == 1
        assert kb.unblock_task(conn, tid)
        _make_running_again(conn, tid)
        run_id = kb.get_task(conn, tid).current_run_id
        assert run_id is not None

        _register_live_waiter(
            proc_id,
            f"landing-queue wait muninnai/muninn 5486; "
            f"hermes kanban unblock {tid} --expected-terminal-run {run_id}",
        )
        try:
            assert kb.block_task(
                conn,
                tid,
                reason="Normal ticket 12944 still Waiting; persistent waiter active",
                kind="transient",
                expected_run_id=run_id,
            )
        finally:
            _unregister_waiter(proc_id)

        task = kb.get_task(conn, tid)
        assert task.status == "blocked"
        assert task.block_kind == "transient"
        assert task.block_recurrences == 1
        events = kb.list_events(conn, tid)
        assert not [e for e in events if e.kind == "block_loop_detected"]
        blocked = [e for e in events if e.kind == "blocked"][-1].payload
        assert blocked["live_waiter"] == proc_id


def test_waiting_with_fenced_callback_does_not_triage(kanban_home: Path) -> None:
    """A card with a live fenced promote/unblock callback in the process
    checkpoint must park in ``blocked`` rather than entering triage
    (incident t_bb5984a1 run 30771 / comment 201643)."""
    with kbc.connect_closing() as conn:
        tid = _running_task(conn, title="landing-wait-callback")
        assert kb.block_task(conn, tid, reason="earlier transient wait", kind="transient")
        assert kb.unblock_task(conn, tid)
        _make_running_again(conn, tid)
        run_id = kb.get_task(conn, tid).current_run_id
        assert run_id is not None

        ckpt = kanban_home / "processes.json"
        ckpt.write_text(
            json.dumps(
                [
                    {
                        "session_id": "proc_cb_30771",
                        "command": (
                            f"landing-queue wait muninnai/muninn 5484; "
                            f"hermes kanban promote {tid} --expected-terminal-run {run_id}"
                        ),
                        "pid": os.getpid(),
                        "pid_scope": "host",
                        "host_start_time": process_registry._safe_host_start_time(os.getpid()),
                        "persist_on_release": True,
                        "guard_owner": {
                            "board": str(kb._conn_db_path(conn)),
                            "card": tid,
                            "run": run_id,
                        },
                    }
                ]
            ),
            encoding="utf-8",
        )

        assert kb.block_task(
            conn,
            tid,
            reason="Normal ticket 12840 still Waiting; fenced callback active",
            kind="transient",
            expected_run_id=run_id,
        )
        task = kb.get_task(conn, tid)
        assert task.status == "blocked"
        assert task.block_kind == "transient"
        assert task.block_recurrences == 1
        events = kb.list_events(conn, tid)
        assert not [e for e in events if e.kind == "block_loop_detected"]
        blocked = [e for e in events if e.kind == "blocked"][-1].payload
        assert blocked["live_waiter"] == "proc_cb_30771"


def test_true_repeated_transient_block_still_triages(kanban_home: Path) -> None:
    """Repeated transient blocks with no live waiter/callback — or only a stale,
    exited, or non-persistent process — must still escalate to ``triage``."""
    with kbc.connect_closing() as conn:
        tid = _running_task(conn, title="true-loop")
        assert kb.block_task(conn, tid, reason="flaky 1", kind="transient")
        assert kb.get_task(conn, tid).status == "blocked"
        assert kb.unblock_task(conn, tid)
        _make_running_again(conn, tid)
        run_id = kb.get_task(conn, tid).current_run_id
        assert run_id is not None

        # Register stale-run, exited, and non-persistent processes: none should exempt triage.
        _register_live_waiter(
            "proc_stale_run",
            f"hermes kanban unblock {tid} --expected-terminal-run {run_id - 1}",
        )
        _register_live_waiter(
            "proc_exited",
            f"hermes kanban unblock {tid} --expected-terminal-run {run_id}",
            exited=True,
        )
        _register_live_waiter(
            "proc_non_persistent",
            f"hermes kanban unblock {tid} --expected-terminal-run {run_id}",
            persist_on_release=False,
        )
        try:
            assert kb.block_task(
                conn, tid, reason="flaky 2", kind="transient", expected_run_id=run_id
            )
        finally:
            for pid_key in ("proc_stale_run", "proc_exited", "proc_non_persistent"):
                _unregister_waiter(pid_key)

        task = kb.get_task(conn, tid)
        assert task.status == "triage"
        assert task.block_recurrences == kb.BLOCK_RECURRENCE_LIMIT
        loop_events = [e for e in kb.list_events(conn, tid) if e.kind == "block_loop_detected"]
        assert len(loop_events) == 1
        assert loop_events[0].payload["kind"] == "transient"
        assert loop_events[0].payload["recurrences"] == kb.BLOCK_RECURRENCE_LIMIT


def test_runtime_unavailable_at_intake_then_normal_wait_does_not_triage(
    kanban_home: Path,
) -> None:
    """A prior ``runtime_unavailable`` transient block at intake leaves
    ``block_recurrences=1`` across unblock; a subsequent normal wait backed by
    a live waiter must stay ``blocked`` (no triage), while a later unbacked
    transient block still escalates."""
    proc_id = "proc_waiter_after_intake"
    with kbc.connect_closing() as conn:
        tid = _running_task(conn, title="intake-then-wait")
        # 1. Intake hit runtime_unavailable and parked transient (no waiter).
        assert kb.block_task(
            conn, tid, reason="intake route refused delivery: runtime_unavailable", kind="transient"
        )
        assert kb.get_task(conn, tid).status == "blocked"
        assert kb.get_task(conn, tid).block_recurrences == 1

        # 2. Card unblocks, queues landing ticket, and blocks with a live waiter.
        assert kb.unblock_task(conn, tid)
        _make_running_again(conn, tid)
        run_id = kb.get_task(conn, tid).current_run_id
        assert run_id is not None

        _register_live_waiter(
            proc_id,
            f"landing-queue wait muninnai/muninn 5484; "
            f"hermes kanban unblock {tid} --expected-terminal-run {run_id}",
        )
        try:
            assert kb.block_task(
                conn,
                tid,
                reason="Normal queue ticket 12840 still Waiting",
                kind="transient",
                expected_run_id=run_id,
            )
        finally:
            _unregister_waiter(proc_id)

        task = kb.get_task(conn, tid)
        assert task.status == "blocked"
        assert task.block_recurrences == 1
        assert not [e for e in kb.list_events(conn, tid) if e.kind == "block_loop_detected"]

        # 3. Once the waiter is gone, a later unbacked transient block still trips triage.
        assert kb.unblock_task(conn, tid)
        _make_running_again(conn, tid)
        run_id_3 = kb.get_task(conn, tid).current_run_id
        assert kb.block_task(
            conn, tid, reason="still failing with no waiter", kind="transient", expected_run_id=run_id_3
        )
        assert kb.get_task(conn, tid).status == "triage"
        assert [e for e in kb.list_events(conn, tid) if e.kind == "block_loop_detected"]


# ---------------------------------------------------------------------------
# Completion resets loop memory
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Validation + back-compat
# ---------------------------------------------------------------------------


