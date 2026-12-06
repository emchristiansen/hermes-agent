"""An ended run whose ``owner_admitted`` receipt names an admission its owner ledger never committed.

The receipt is committed on the Board before the owner's ledger write (``session_kanban.run_task``).
When that write fails (the owner's state.db writer mutex held past its patience) or the owner dies
between the two, the receipt names nothing, and the exact-run unblock fence used to refuse forever
("owner admission is not terminal yet (missing)"). ``kanban record-lost-admission`` records that
admission lost, fenced by the run and the receipt's session and request; nothing is replayed, and the
ordinary fenced unblock then decides the card's next step afresh.
"""
import argparse
import json
import socket
import sqlite3
from unittest.mock import patch

import pytest

from hermes_cli import kanban as cli
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as dispatch
from hermes_cli import kanban_parser
from hermes_cli.kanban_db_retry_policy import OWNER_ADMISSION_LOST_EVENT, record_owner_admission_lost


@pytest.fixture(name="board")
def isolated_board(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    path = tmp_path / "board.sqlite"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_DB", str(path))
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.setattr(kb, "_fire_task_hook", lambda *a, **k: None)
    with patch.object(socket, "socket", side_effect=AssertionError("network forbidden")):
        conn = kbc.connect(path)
        yield conn
        conn.close()


def owner_ledger(tmp_path, rows=(), retired=()):
    """An owner state DB with the two places an admission can live: live rows and retired tombstones."""
    from persistence.sqlite.conversation._store.terminal import ADMISSION_PREFIX
    path = tmp_path / "owner-state.sqlite"
    with sqlite3.connect(path) as owner:
        owner.execute("CREATE TABLE session_admissions (target_session_id TEXT, request_id TEXT, status TEXT, outcome TEXT)")
        owner.execute("CREATE TABLE state_meta (key TEXT PRIMARY KEY, value TEXT)")
        owner.executemany("INSERT INTO session_admissions VALUES (?, ?, ?, ?)", rows)
        owner.executemany("INSERT INTO state_meta VALUES (?, ?)", [
            (ADMISSION_PREFIX + str(index), json.dumps({"target_session_id": sid, "request_id": request}))
            for index, (sid, request) in enumerate(retired)])
    return path


def request_of(tid, run):
    return "kanban:" + json.dumps(["theseus-active", tid, run], separators=(",", ":"))


def receipt_without_ledger(conn, tmp_path, **ledger):
    """A card whose second run got its receipt, then its owner never committed the admission;
    the run was reclaimed and the card gave up, as t_9f1bdca5 did on 2026-12-06."""
    tid = kb.create_task(conn, title="receipt over nothing", project_id="", max_retries=5)
    run = None
    for index in range(2):
        task = kb.claim_task(conn, tid)
        assert task is not None
        run = task.current_run_id
        if index == 1:
            ledger_path = owner_ledger(tmp_path, **ledger)
            receipt = {"db": str(ledger_path), "session_id": "local-owner-session",
                       "request_id": request_of(tid, run), "pid": 1, "birth": 1}
            kb._append_event(conn, tid, "owner_admitted", receipt, run_id=run)
            conn.commit()
        dispatch._record_task_failure(conn, tid, "owner storage unavailable", outcome="crashed",
                                      failure_limit=99, release_claim=True, end_run=True, force_trip=index == 1)
    assert kb.get_task(conn, tid).status == "blocked"
    return tid, run, receipt


def record(conn, tid, run, session="local-owner-session", reason="owner ledger write failed under its lock"):
    return record_owner_admission_lost(conn, tid, expected_terminal_run=run, expected_session=session, reason=reason,
                                       author="test", write_txn=kb.write_txn, append_event=kb._append_event)


def parsed(*arguments):
    parser = argparse.ArgumentParser()
    kanban_parser.build_parser(parser.add_subparsers(dest="command"))
    return parser.parse_args(["kanban", *arguments])


def lost_events(conn, tid):
    return [json.loads(row[0]) for row in conn.execute(
        "SELECT payload FROM task_events WHERE task_id=? AND kind=?", (tid, OWNER_ADMISSION_LOST_EVENT))]


def test_receipt_without_ledger_row_is_recorded_lost_then_the_exact_unblock_passes(board, tmp_path, capsys):
    conn = board
    tid, run, receipt = receipt_without_ledger(conn, tmp_path)
    assert cli._cmd_unblock(parsed("unblock", tid, "--expected-terminal-run", str(run))) != 0
    assert f"run {run} owner admission is not terminal yet (missing)" in capsys.readouterr().err

    assert cli._cmd_record_lost_admission(parsed(
        "record-lost-admission", tid, "--expected-terminal-run", str(run),
        "--expected-session", "local-owner-session", "--reason", "owner ledger write failed")) == 0
    [lost] = lost_events(conn, tid)
    assert lost["outcome"] == "never_committed"
    assert (lost["db"], lost["session_id"], lost["request_id"]) == (receipt["db"], receipt["session_id"], receipt["request_id"])
    # Recording is idempotent and changes no state but its one event.
    assert record(conn, tid, run) == (True, f"run {run} owner admission already recorded lost")
    assert len(lost_events(conn, tid)) == 1
    assert kb.get_task(conn, tid).status == "blocked"

    assert kb.unblock_task(conn, tid, expected_terminal_run=run)
    assert kb.get_task(conn, tid).status == "ready"


@pytest.mark.parametrize("case", ["wrong_session", "other_run", "admission_exists", "admission_retired",
                                  "ledger_unreadable", "no_receipt", "run_not_latest"])
def test_record_refuses_every_other_state_and_changes_nothing(board, tmp_path, case):
    conn = board
    ledger = {}
    if case == "admission_exists":
        ledger = {"rows": [("local-owner-session", None, "unknown", None)]}
    tid, run, receipt = receipt_without_ledger(conn, tmp_path, **ledger)
    request = receipt["request_id"]
    with sqlite3.connect(receipt["db"]) as owner:
        owner.execute("UPDATE session_admissions SET request_id=?", (request,))
    session, expected = "local-owner-session", run
    if case == "wrong_session":
        session = "local-someone-else"
    elif case == "other_run":
        conn.execute("UPDATE task_events SET payload=? WHERE task_id=? AND kind='owner_admitted'",
                     (json.dumps({**receipt, "request_id": request_of(tid, run - 1)}), tid))
        conn.commit()
    elif case == "admission_retired":
        from persistence.sqlite.conversation._store.terminal import ADMISSION_PREFIX
        with sqlite3.connect(receipt["db"]) as owner:
            owner.execute("INSERT INTO state_meta VALUES (?, ?)", (ADMISSION_PREFIX + "x", json.dumps(
                {"target_session_id": "local-owner-session", "request_id": request})))
    elif case == "ledger_unreadable":
        with sqlite3.connect(receipt["db"]) as owner:
            owner.execute("DROP TABLE state_meta")
    elif case == "no_receipt":
        conn.execute("DELETE FROM task_events WHERE task_id=? AND kind='owner_admitted'", (tid,))
        conn.commit()
    elif case == "run_not_latest":
        expected = run - 1
    ok, message = record(conn, tid, expected, session=session)
    assert not ok, message
    assert lost_events(conn, tid) == []
    assert kb.get_task(conn, tid).status == "blocked"
    if case != "no_receipt":
        assert not kb.unblock_task(conn, tid, expected_terminal_run=run)


def test_record_refuses_a_run_that_has_not_ended(board, tmp_path):
    conn = board
    tid = kb.create_task(conn, title="still running", project_id="")
    task = kb.claim_task(conn, tid)
    path = owner_ledger(tmp_path)
    kb._append_event(conn, tid, "owner_admitted", {"db": str(path), "session_id": "local-owner-session",
                                                   "request_id": request_of(tid, task.current_run_id)},
                     run_id=task.current_run_id)
    conn.commit()
    ok, message = record(conn, tid, task.current_run_id)
    assert (ok, message) == (False, f"run {task.current_run_id} has not ended")
    assert lost_events(conn, tid) == []


def test_a_lost_record_for_another_admission_does_not_open_the_fence(board, tmp_path):
    """The fence matches the record to the receipt's exact ledger, session and request."""
    conn = board
    tid, run, receipt = receipt_without_ledger(conn, tmp_path)
    kb._append_event(conn, tid, OWNER_ADMISSION_LOST_EVENT, {
        "outcome": "never_committed", "db": receipt["db"], "session_id": "local-other",
        "request_id": receipt["request_id"]}, run_id=run)
    conn.commit()
    assert not kb.unblock_task(conn, tid, expected_terminal_run=run)
