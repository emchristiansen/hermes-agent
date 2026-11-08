"""G3b cron custody repairs after r6 (independent assessment t_2d5bb9ab; owner8620 EARLY-REPAIRS8620):
at least once, duplicates accepted (Eric's instruction for t_034a540c).

1. G3B-COLLISION-01: a crash notice queued first under an execution's own key, then that execution's
   original result recovered (canonical receipt -> ``reconcile_pending`` -> ``_save_compose_deliver``):
   the result is queued under its own key, both messages reach their original recipient, and the
   notice's delivery never certifies the result's. Notice pending, delivered and tombstoned.
2. G3B-LEDGER-RMW-01: two processes changing different kinds of one execution's ledger-kept sends
   (``keep_owed_delivery`` / ``clear_owed_delivery``) never lose either: each read-modify-write holds
   the database write lock from its first read.
3. G3B-DRAIN-GATE-01: a run ledger that cannot be read never holds back the delivery queue's own sends
   after a tick; its kept sends stay kept and go out once it reads again, without running the job.

Composed path: real producers and consumers over the real ``cron/deliveries.db`` and
``cron/executions.db``; only the outgoing transport (a recording Slack sender) and the gateway peer
returning the canonical receipt are substituted. No job body runs.
"""
from __future__ import annotations

import json
import multiprocessing
import sqlite3
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from cron import delivery_queue, executions, jobs, scheduler

pytest_plugins = ("tests.cron.test_delivery_queue_fanout_at_least_once",)  # the ``fanout`` fixture

# Each wait below is a hang guard only: the event it waits for happens in milliseconds when it happens.
_GUARD_SECONDS = 30


def _to(sends, chat):
    return [message for chat_id, message in sends if chat_id == chat]


def _due_now():
    with delivery_queue._transaction() as conn:
        conn.execute("UPDATE deliveries SET not_before=0 WHERE status='pending'")


def _dead_worker_fire(name, chat):
    """A fired job whose external worker died before recording its result: no result queued yet."""
    job = jobs.create_job(prompt="report", schedule="every 1h", deliver=f"slack:{chat}", name=name)
    claimed = jobs.claim_job_for_fire(job["id"], manual=True, return_job=True)
    execution_id = executions.create_execution(job["id"], source="test")["id"]
    claimed["execution_id"] = execution_id
    with executions._transaction() as conn:
        conn.execute("UPDATE executions SET status='unknown', process_id='dead', pid=999999, "
                     "error='worker died' WHERE id=?", (execution_id,))
    return job, claimed, execution_id


def _recover_original_result(monkeypatch, job, execution_id, result_text):
    """The canonical receipt now shows the dead worker's original successful answer: the real
    ``reconcile_pending`` books it through ``_save_compose_deliver``."""
    from cron import scheduler_authority as authority
    from gateway import session_cron
    from hermes_cli import gateway_client

    journal = authority.journal_path(job["id"], execution_id)
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.write_text(json.dumps({"params": {"job_id": job["id"], "request_id": execution_id,
                                              "extra_prompt": None}, "receipt": None}))

    class Peer:
        async def rpc(self, method, **params):
            assert method == "cron.recover"
            return {"status": "terminal", "job": job, "result": [True, "durable output", result_text, None]}

    @asynccontextmanager
    async def connected():
        yield Peer()
    monkeypatch.setattr(gateway_client, "connect_gateway", connected)
    monkeypatch.setattr(session_cron, "owner_for_home", lambda home: None)
    authority.reconcile_pending()
    assert not journal.exists()


@pytest.mark.parametrize("notice_slot", ["notice-owed", "notice-delivered", "notice-tombstoned"])
def test_a_recovered_original_result_survives_a_crash_notice_queued_before_it(fanout, monkeypatch, notice_slot):
    from cron.scheduler_worker_failure import record_unknown_worker_outcome

    runs, sends, replies = fanout
    job, claimed, execution_id = _dead_worker_fire("worker-a", "D0AAAAAAA")
    replies["D0AAAAAAA"] = ["ReadTimeout: read timed out"]  # the notice's first send times out
    assert record_unknown_worker_outcome(claimed, adapters={}, loop=None)
    notice = delivery_queue.get_status(execution_id)
    assert notice["status"] == "pending" and "worker died" in notice["content"]
    if notice_slot != "notice-owed":
        _due_now()
        assert scheduler.drain_delivery_queue({}, None) == 1
        assert delivery_queue.get_status(execution_id)["status"] == "delivered"
        if notice_slot == "notice-tombstoned":
            monkeypatch.setattr(delivery_queue, "MAX_TERMINAL_DELIVERIES", 0)
            with delivery_queue._transaction() as conn:
                delivery_queue._prune_terminal_unlocked(conn)

    _recover_original_result(monkeypatch, job, execution_id, "ORIGINAL COMPLETE RESULT")
    result_key = delivery_queue.obligation_key(execution_id, "result")
    result = delivery_queue.get_status(result_key)
    assert result["status"] == "pending" and result["content"] == "ORIGINAL COMPLETE RESULT"
    # Until the RESULT is delivered the run is not delivered, whatever the notice's row says.
    assert executions.get_execution(execution_id)["delivery_outcome"] == "queued"

    later = jobs.create_job(prompt="p", schedule="every 1h", deliver="slack:D0BBBBBBB", name="later")
    scheduler.run_one_job(later)  # a later result is not held behind either
    _due_now()
    while scheduler.drain_delivery_queue({}, None):
        pass
    assert _to(sends, "D0BBBBBBB")
    assert any("ORIGINAL COMPLETE RESULT" in m for m in _to(sends, "D0AAAAAAA"))
    assert any("worker died" in m for m in _to(sends, "D0AAAAAAA"))
    assert delivery_queue.get_status(result_key)["status"] == "delivered"
    if notice_slot == "notice-owed":
        assert delivery_queue.get_status(execution_id)["status"] == "delivered"
    assert executions.get_execution(execution_id)["delivery_outcome"] == "delivered"
    assert runs == [later["id"]]  # the dead worker's job never ran again


def test_a_crash_notice_alone_does_not_settle_a_run_whose_result_is_still_owed(fanout, monkeypatch):
    """The notice is delivered while the recovered result is still owed: the run stays queued."""
    from cron.delivery_outcome import settle_queued_delivery
    from cron.scheduler_worker_failure import record_unknown_worker_outcome

    _runs, _sends, replies = fanout
    job, claimed, execution_id = _dead_worker_fire("worker-b", "D0AAAAAAA")
    replies["D0AAAAAAA"] = ["ReadTimeout: read timed out"]  # the notice's first send times out
    assert record_unknown_worker_outcome(claimed, adapters={}, loop=None)
    _recover_original_result(monkeypatch, job, execution_id, "ORIGINAL RESULT B")
    result_key = delivery_queue.obligation_key(execution_id, "result")
    replies["D0AAAAAAA"] = ["ReadTimeout: read timed out"]  # the result's first send times out
    _due_now()
    assert scheduler.drain_delivery_queue({}, None, execution_id=result_key) == 1
    _due_now()
    assert scheduler.drain_delivery_queue({}, None, execution_id=execution_id) == 1  # the notice lands
    assert delivery_queue.get_status(execution_id)["status"] == "delivered"
    assert delivery_queue.get_status(result_key)["status"] == "pending"
    assert settle_queued_delivery(job["id"], execution_id) is False
    assert settle_queued_delivery(job["id"], delivery_queue.failure_notice_key(execution_id)) is False
    assert executions.get_execution(execution_id)["delivery_outcome"] == "queued"


def _hold_kind_write(db, execution_id, kind, payload, read_done, proceed):
    """In a separate process: run the real keep (payload) or clear (payload None) of *kind*, paused
    right after its first read of the row until the parent says go."""
    executions.EXECUTIONS_FILE = Path(db)
    real_loads = json.loads
    paused = []

    def loads_then_pause(text, *a, **k):
        value = real_loads(text, *a, **k)
        if not paused:
            paused.append(True)
            read_done.set()
            assert proceed.wait(_GUARD_SECONDS), "parent never released the interleaving"
        return value
    json.loads = loads_then_pause
    if payload is None:
        executions.clear_owed_delivery(execution_id, kind)
    else:
        executions.keep_owed_delivery(execution_id, kind, payload)


@pytest.mark.parametrize("first", ["clear failure-notice", "keep failure-notice"])
def test_two_processes_changing_different_kinds_of_one_execution_lose_neither(tmp_path, monkeypatch, first):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(executions, "EXECUTIONS_FILE", tmp_path / "executions.db")
    execution_id = executions.create_execution("j", source="test")["id"]
    if first == "clear failure-notice":
        executions.keep_owed_delivery(execution_id, "failure-notice", {"content": "notice"})
        child_payload, expected = None, [("result", "original result")]
    else:
        child_payload = {"content": "notice"}
        expected = [("result", "original result"), ("failure-notice", "notice")]
    ctx = multiprocessing.get_context("spawn")
    read_done, proceed = ctx.Event(), ctx.Event()
    child = ctx.Process(target=_hold_kind_write, args=(str(executions.EXECUTIONS_FILE), execution_id,
                                                       "failure-notice", child_payload, read_done, proceed))
    child.start()
    parent_done = threading.Event()
    try:
        assert read_done.wait(_GUARD_SECONDS), "the child never read the row"
        # The parent's write of the other kind waits for the child's (the child holds the write lock
        # from its first read); release the child once the parent's write is under way.
        writer = threading.Thread(target=lambda: (
            executions.keep_owed_delivery(execution_id, "result", {"content": "original result"}),
            parent_done.set()))
        writer.start()
        assert not parent_done.wait(0.5)  # it really waits: the child's read-modify-write is atomic
    finally:
        proceed.set()
        child.join(_GUARD_SECONDS)
    writer.join(_GUARD_SECONDS)
    assert child.exitcode == 0 and parent_done.is_set()
    assert [(kind, payload["content"]) for _eid, kind, payload in executions.owed_deliveries()] == expected


def test_an_unreadable_run_ledger_never_holds_back_the_queue_after_a_tick(fanout, monkeypatch):
    from cron.scheduler_provider import _drain_ticked_queue

    runs, sends, _replies = fanout
    kept_job = jobs.create_job(prompt="p", schedule="every 1h", deliver="slack:D0AAAAAAA", name="kept")
    execution_id = executions.create_execution(kept_job["id"], source="test")["id"]
    snapshot = {**kept_job, "execution_id": execution_id}
    assert scheduler._keep_owed_delivery("result", execution_id, snapshot, "kept result A",
                                         for_failure=False) is None
    later = jobs.create_job(prompt="p", schedule="every 1h", deliver="slack:D0BBBBBBB", name="later")
    delivery_queue.enqueue("B", {**later, "execution_id": "B"}, "queued result B")

    def unreadable():
        raise sqlite3.DatabaseError("executions.db unreadable")
    real = executions.owed_deliveries
    monkeypatch.setattr(executions, "owed_deliveries", unreadable)
    _drain_ticked_queue({}, None)
    assert _to(sends, "D0BBBBBBB") and not _to(sends, "D0AAAAAAA")  # B went out; A is still kept
    assert delivery_queue.get_status("B")["status"] == "delivered"
    monkeypatch.setattr(executions, "owed_deliveries", real)
    assert [(kind, payload["content"]) for _eid, kind, payload in real()] == [("result", "kept result A")]

    _drain_ticked_queue({}, None)  # the ledger reads again: A is queued and sent
    assert any("kept result A" in m for m in _to(sends, "D0AAAAAAA"))
    assert real() == []
    assert runs == []  # no job ran again
