"""G3b cron result custody gaps after r4 (owner8434, OWNER8434-REPAIR.md): at least once, duplicates
accepted (Eric's instruction for t_034a540c).

1. An owed result (a ``no_agent`` script's result or a crash notice whose first send timed out, or
   whose producer died mid-send) in a profile the gateway's housekeeping drain does not cover is
   resent automatically by the existing in-process cron ticker, which drains each profile's queue
   after that profile's own tick through the adapters the tick fires with (none on Desktop: Bot
   Chat and the profile's own standalone senders) -- including after a restart -- while later
   results still go out and no job runs again.
2. A crash notice whose execution's queue slot already holds another delivery (the worker's result,
   owed, delivered or tombstoned) is queued under its own key within the same execution, never sent
   unowned and never overwriting that row. A notice the queue refuses is kept with its exact text on
   the job record and queued by the ticker once the queue takes writes; only when the job record
   refuses too is it reported NOT durably owed.

Composed path: real ``scheduler.run_one_job`` / ``record_unknown_worker_outcome`` producers, the real
``cron/deliveries.db``, the real ``InProcessCronScheduler.start`` multiplex loop and
``drain_delivery_queue`` -> ``_deliver_result`` -> a recording Slack standalone sender.
"""
from __future__ import annotations

import threading
from pathlib import Path

import pytest

from cron import delivery_queue, executions, jobs, scheduler
from cron.scheduler_provider import InProcessCronScheduler, _profile_cron_scope
from tests.waiting import wait_until

pytest_plugins = ("tests.cron.test_delivery_queue_fanout_at_least_once",)  # the ``fanout`` fixture

CONFIG = "platforms:\n  slack:\n    enabled: true\n    token: xoxb-test\n"


@pytest.fixture
def ops(fanout, tmp_path, monkeypatch):
    """``fanout`` plus a second served profile ``ops`` (its own home, store and queue) and a
    ``run_job`` that crashes for jobs named ``crash*``."""
    runs, sends, replies = fanout
    home = tmp_path / "profiles" / "ops"
    (home / "cron").mkdir(parents=True)
    (home / "config.yaml").write_text(CONFIG)
    # The platform registry is per profile and ``ops`` has no Slack plugin entry: record at the
    # platform wire itself (``_send_to_platform``) so every profile's sends land in the same sink.
    from tools import send_message_tool

    async def wire(platform, pconfig, chat_id, message, thread_id=None, media_files=None, **_kw):
        sends.append((chat_id, message))
        reply = replies.get(chat_id, [])
        error = reply.pop(0) if reply else None
        return {"error": error} if error else {"success": True, "message_id": str(len(sends))}
    monkeypatch.setattr(send_message_tool, "_send_to_platform", wire)

    def run_job(job, **kw):
        runs.append(job["id"])
        if job["name"].startswith("crash"):
            raise RuntimeError(f"{job['name']} exploded")
        return True, "raw", f"output of {job['name']}", None
    monkeypatch.setattr(scheduler, "run_job", run_job)
    return home, runs, sends, replies


def _to(sends, chat):
    return [message for sent_chat, message in sends if sent_chat == chat]


def _no_agent_job(home: Path, name: str, chat: str) -> dict:
    script = home / f"{name}.sh"
    script.write_text("#!/bin/sh\necho hi\n")
    script.chmod(0o755)
    return jobs.create_job(prompt=None, schedule="every 1h", deliver=f"slack:{chat}", name=name,
                           script=str(script), no_agent=True)


def _crash_job(name: str, chat: str) -> dict:
    return jobs.create_job(prompt="p", schedule="every 1h", deliver=f"slack:{chat}", name=name)


def _run(home: Path, job: dict) -> str:
    with _profile_cron_scope(home):
        scheduler.run_one_job(job)
        return executions.latest_execution(job["id"])["id"]


def _in(home: Path, fn, *args):
    with _profile_cron_scope(home):
        return fn(*args)


def _backoff_elapsed(home: Path) -> None:
    with _profile_cron_scope(home), delivery_queue._transaction() as conn:
        conn.execute("UPDATE deliveries SET not_before=0 WHERE status='pending'")


class _Ticker:
    """The gateway's in-process multiplex cron ticker over the default home and ``ops``. ``ops`` is
    served with an empty adapter map (no live adapter: standalone sends), and nothing else drains
    its queue -- the gateway housekeeping drain is not running here."""

    def __init__(self, default_home: Path, ops_home: Path):
        self.stop = threading.Event()
        self.thread = threading.Thread(target=InProcessCronScheduler().start, args=(self.stop,), kwargs=dict(
            adapters={}, loop=None, interval=1,
            profile_homes=[(None, default_home), ("ops", ops_home)], profile_adapters={"ops": {}}))

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join(30)
        assert not self.thread.is_alive()


def _status(home, key):
    return _in(home, delivery_queue.get_status, key)


def test_an_owed_result_in_an_undrained_profile_is_resent_by_the_ticker_and_after_a_restart(
        ops, tmp_path):
    home, runs, sends, replies = ops
    replies["D0AAAAAAA"] = ["ReadTimeout: read timed out", "ReadTimeout: read timed out"]
    a = _in(home, _no_agent_job, home, "watch-a", "D0AAAAAAA")
    a_exec = _run(home, a)
    assert (_status(home, a_exec)["status"], _status(home, a_exec)["attempts"]) == ("pending", 1)
    b = _in(home, _no_agent_job, home, "watch-b", "D0BBBBBBB")
    b_exec = _run(home, b)
    assert _status(home, b_exec)["status"] == "delivered"  # B is not held behind owed A
    with _Ticker(tmp_path, home):
        _backoff_elapsed(home)
        # The ticker's own drain resends A; its second timeout keeps A owed (not dropped).
        wait_until(lambda: _status(home, a_exec)["attempts"] == 2, timeout=30, what="ticker resend of A")
        assert _status(home, a_exec)["status"] == "pending"
    # Restart: a new ticker process-loop resends A once its backoff has passed, A's job never reruns.
    _backoff_elapsed(home)
    with _Ticker(tmp_path, home):
        wait_until(lambda: _status(home, a_exec)["status"] == "delivered", timeout=30,
                   what="A delivered after restart")
    assert len(_to(sends, "D0AAAAAAA")) == 3 and len(set(_to(sends, "D0AAAAAAA"))) == 1  # duplicates accepted
    assert len(_to(sends, "D0BBBBBBB")) == 1
    assert runs.count(a["id"]) == 1 and runs.count(b["id"]) == 1
    assert _in(home, jobs.get_job, a["id"])["last_status"] == "ok"


def test_a_crash_notice_whose_producer_died_mid_send_is_resent_by_the_ticker(ops, tmp_path):
    home, runs, sends, _replies = ops
    crash = _in(home, _crash_job, "crash-a", "D0AAAAAAA")
    real = scheduler._send_queued_now
    scheduler._send_queued_now = lambda *a, **k: None  # the producer dies before its first send
    try:
        crash_exec = _run(home, crash)
    finally:
        scheduler._send_queued_now = real
    with _profile_cron_scope(home), delivery_queue._transaction() as conn:  # ... while holding the claim
        conn.execute("UPDATE deliveries SET status='delivering', owner_process_id='dead', owner_pid=999999 "
                     "WHERE execution_id=?", (crash_exec,))
    assert sends == []
    with _Ticker(tmp_path, home):
        # The ticker's drain returns the dead producer's claim to ``pending`` (one more attempt, a
        # backoff), then resends it once the backoff has passed.
        wait_until(lambda: _status(home, crash_exec)["status"] == "pending", timeout=30,
                   what="dead claim recovered by the ticker")
        _backoff_elapsed(home)
        wait_until(lambda: _status(home, crash_exec)["status"] == "delivered", timeout=30,
                   what="crash notice resent by the ticker")
    assert len(_to(sends, "D0AAAAAAA")) == 1 and "crash-a exploded" in _to(sends, "D0AAAAAAA")[0]
    assert runs.count(crash["id"]) == 1
    from cron.incidents import list_incidents
    assert _in(home, lambda: next(i for i in list_incidents() if i["job_id"] == crash["id"]))["state"] == "alerted"


def test_a_no_adapter_ticker_resends_an_owed_bot_chat_result(ops, monkeypatch):
    """Desktop ticks every profile with NO adapters. A Bot Chat target needs none: a ``no_agent``
    result whose first Bot Chat admission failed is resent by that ticker's own drain (Bot Chat
    routing, the profile's own home), a later result is not held behind it, and the script does not
    run again."""
    from cron import scheduler_delivery

    home, runs, _sends, _replies = ops
    admitted, refuse = [], {"once": True}

    def bot_chat(job, content, profile, *, for_failure=False):
        if "watch-a" in content and refuse.pop("once", False):
            return "Bot Chat admission failed: authority restarting"
        admitted.append(content)
        return None
    monkeypatch.setattr(scheduler_delivery, "_deliver_to_bot_chat", bot_chat)

    def job_to_bot_chat(name):
        script = home / f"{name}.sh"
        script.write_text("#!/bin/sh\necho hi\n")
        script.chmod(0o755)
        return jobs.create_job(prompt=None, schedule="every 1h", deliver="bot-chat", name=name,
                               script=str(script), no_agent=True)

    a = _in(home, job_to_bot_chat, "watch-a")
    a_exec = _run(home, a)
    assert _status(home, a_exec)["status"] == "pending" and admitted == []
    b = _in(home, job_to_bot_chat, "watch-b")
    b_exec = _run(home, b)
    assert _status(home, b_exec)["status"] == "delivered" and len(admitted) == 1  # not held behind A
    _backoff_elapsed(home)
    stop = threading.Event()
    thread = threading.Thread(target=InProcessCronScheduler().start, args=(stop,), kwargs=dict(
        adapters=None, loop=None, interval=1, profile_homes=[("ops", home)]))
    thread.start()
    try:
        wait_until(lambda: _status(home, a_exec)["status"] == "delivered", timeout=30,
                   what="A admitted by the no-adapter ticker")
    finally:
        stop.set()
        thread.join(30)
    assert [("output of watch-a" in m) for m in admitted] == [False, True]
    assert runs.count(a["id"]) == 1 and runs.count(b["id"]) == 1


def _unknown_worker_fire(name: str, chat: str):
    """A restart-safe worker adopted this fire, queued its result under the execution id, then died
    without a terminal state: the ledger row is ``unknown`` and the job's fire claim is still held."""
    job = jobs.create_job(prompt="p", schedule="every 1h", deliver=f"slack:{chat}", name=name)
    claimed = jobs.claim_job_for_fire(job["id"], manual=True, return_job=True)
    execution = executions.create_execution(job["id"], source="builtin")
    claimed["execution_id"] = execution["id"]
    with executions._transaction() as conn:
        conn.execute("UPDATE executions SET status='unknown', error='worker died' WHERE id=?",
                     (execution["id"],))
    delivery_queue.enqueue(execution["id"], claimed, f"result of {name}", for_failure=False)
    return claimed


@pytest.mark.parametrize("slot", ["result-owed", "result-delivered", "result-tombstoned"])
def test_a_crash_notice_whose_slot_holds_the_result_is_queued_under_its_own_key(fanout, monkeypatch, slot):
    from cron.incidents import list_incidents
    from cron.scheduler_worker_failure import record_unknown_worker_outcome

    runs, sends, replies = fanout
    job = _unknown_worker_fire("worker-a", "D0AAAAAAA")
    execution_id = job["execution_id"]
    if slot != "result-owed":
        assert scheduler.drain_delivery_queue({}, None) == 1  # the worker's result went out
        if slot == "result-tombstoned":
            monkeypatch.setattr(delivery_queue, "MAX_TERMINAL_DELIVERIES", 0)
            with delivery_queue._transaction() as conn:
                delivery_queue._prune_terminal_unlocked(conn)
    before = delivery_queue.get_status(execution_id)
    replies["D0AAAAAAA"] = ["ReadTimeout: read timed out"]  # the notice's first send times out
    assert record_unknown_worker_outcome(job, adapters={}, loop=None)
    key = delivery_queue.failure_notice_key(execution_id)
    notice = delivery_queue.get_status(key)
    assert notice["status"] == "pending" and notice["for_failure"] and "worker died" in notice["content"]
    assert notice["attempts"] == 1
    after = delivery_queue.get_status(execution_id)
    if slot == "result-owed":
        assert after["content"] == before["content"] == "result of worker-a"  # untouched
        assert scheduler.drain_delivery_queue({}, None) == 1  # the result is not held behind the notice
        assert delivery_queue.get_status(execution_id)["status"] == "delivered"
    else:
        assert after["status"] == before["status"] == "delivered"
    later = jobs.create_job(prompt="p", schedule="every 1h", deliver="slack:D0BBBBBBB", name="later")
    scheduler.run_one_job(later)
    later_exec = executions.latest_execution(later["id"])["id"]
    assert scheduler.drain_delivery_queue({}, None) == 1  # a later result is not held behind it
    assert delivery_queue.get_status(later_exec)["status"] == "delivered"
    with delivery_queue._transaction() as conn:
        conn.execute("UPDATE deliveries SET not_before=0 WHERE status='pending'")
    assert scheduler.drain_delivery_queue({}, None) == 1
    assert delivery_queue.get_status(key)["status"] == "delivered"
    notices = [m for m in _to(sends, "D0AAAAAAA") if "worker died" in m]
    assert len(notices) == 2  # first attempt timed out, resent: duplicate accepted
    assert next(i for i in list_incidents() if i["job_id"] == job["id"])["state"] == "alerted"
    assert runs.count(job["id"]) == 0  # nothing re-ran the dead worker's job


def _queue_refuses(monkeypatch):
    import sqlite3

    real = delivery_queue.enqueue

    def unwritable(*a, **k):
        raise sqlite3.OperationalError("disk I/O error")
    monkeypatch.setattr(delivery_queue, "enqueue", unwritable)
    return lambda: monkeypatch.setattr(delivery_queue, "enqueue", real)


def _kept(home):
    return [(eid, kind, payload["content"]) for eid, kind, payload in _in(home, executions.owed_deliveries)]


def test_a_crash_notice_the_queue_refuses_is_kept_and_queued_by_the_ticker_once_it_recovers(
        ops, monkeypatch, tmp_path):
    home, runs, sends, replies = ops
    restore = _queue_refuses(monkeypatch)
    replies["D0AAAAAAA"] = ["ReadTimeout: read timed out"]  # the direct send fails too
    crash = _in(home, _crash_job, "crash-a", "D0AAAAAAA")
    crash_exec = _run(home, crash)
    (kept,) = _kept(home)
    assert kept[:2] == (crash_exec, "failure-notice") and "crash-a exploded" in kept[2]
    saved = _in(home, jobs.get_job, crash["id"])
    assert "failure notice owed" in saved["last_delivery_error"] and "disk I/O error" in saved["last_delivery_error"]
    assert _in(home, executions.get_execution, crash_exec)["delivery_outcome"] == "queued"
    later = _in(home, _no_agent_job, home, "watch-b", "D0BBBBBBB")
    _run(home, later)  # a later result is kept too, never blocked behind A
    with _Ticker(tmp_path, home):  # the queue still refuses: both stay kept
        wait_until(lambda: len(_kept(home)) == 2, timeout=10, what="both kept")
    restore()
    with _Ticker(tmp_path, home):
        wait_until(lambda: (_status(home, crash_exec) or {}).get("status") == "delivered", timeout=30,
                   what="kept notice queued and delivered by the ticker")
        wait_until(lambda: len(_to(sends, "D0BBBBBBB")) == 1, timeout=30, what="later result delivered")
    assert _kept(home) == []
    notices = _to(sends, "D0AAAAAAA")
    assert len(notices) == 2 and notices[0] == notices[1]  # the exact text, resent: duplicate accepted
    assert _in(home, executions.get_execution, crash_exec)["delivery_outcome"] == "delivered"
    from cron.incidents import list_incidents
    assert _in(home, lambda: next(i for i in list_incidents() if i["job_id"] == crash["id"]))["state"] == "alerted"
    assert runs.count(crash["id"]) == 1 and runs.count(later["id"]) == 1


def test_two_kept_notices_of_one_job_reach_their_original_recipients_after_edits_and_removal(
        ops, monkeypatch, tmp_path):
    """Two crashed runs of the SAME job while the queue refuses: neither overwrites the other, and
    each is resent with its own text to the recipient it was addressed to -- even after the job's
    target and thread are edited, and after the job is removed."""
    home, runs, sends, replies = ops
    restore = _queue_refuses(monkeypatch)
    replies["D0AAAAAAA"] = ["ReadTimeout: read timed out"] * 2
    crash = _in(home, _crash_job, "crash-a", "D0AAAAAAA")
    first = _run(home, crash)
    second = _run(home, _in(home, jobs.get_job, crash["id"]))
    assert first != second and {(eid, kind) for eid, kind, _ in _kept(home)} == {
        (first, "failure-notice"), (second, "failure-notice")}
    _in(home, jobs.update_job, crash["id"], {"deliver": "slack:D0ZZZZZZZ:1700000000.000100"})
    restore()
    with _Ticker(tmp_path, home):
        wait_until(lambda: len(_to(sends, "D0AAAAAAA")) == 4, timeout=30, what="both notices resent")
    assert _to(sends, "D0ZZZZZZZ") == [] and _kept(home) == []
    assert runs.count(crash["id"]) == 2  # each crashed run ran once; neither ran again

    # Removal: a kept notice survives its job record (the run ledger holds it).
    restore = _queue_refuses(monkeypatch)
    replies["D0CCCCCCC"] = ["ReadTimeout: read timed out"]
    gone = _in(home, _crash_job, "crash-c", "D0CCCCCCC")
    gone_exec = _run(home, gone)
    assert _in(home, jobs.remove_job, gone["id"])
    restore()
    with _Ticker(tmp_path, home):
        wait_until(lambda: (_status(home, gone_exec) or {}).get("status") == "delivered", timeout=30,
                   what="removed job's kept notice delivered")
    assert len(_to(sends, "D0CCCCCCC")) == 2 and runs.count(gone["id"]) == 1


def test_a_completed_result_the_queue_refuses_is_kept_and_delivered_exactly_after_a_restart(
        ops, monkeypatch, tmp_path):
    """The original composed result -- not a crash notice about the queue -- stays owed when the queue
    refuses it after the run succeeded: the run is booked a success with its delivery queued, and a
    restarted ticker delivers the exact result to its original recipient after the queue recovers,
    with a later result alongside; no job runs again."""
    home, runs, sends, _replies = ops
    restore = _queue_refuses(monkeypatch)
    a = _in(home, _crash_job, "report-a", "D0AAAAAAA")  # a plain agent job; its run succeeds
    a_exec = _run(home, a)
    row = _in(home, executions.get_execution, a_exec)
    assert (row["status"], row["delivery_outcome"]) == ("completed", "queued")
    assert _in(home, jobs.get_job, a["id"])["last_status"] == "delivery_queued"
    assert [(eid, kind, "output of report-a" in text) for eid, kind, text in _kept(home)] == [
        (a_exec, "result", True)]
    b = _in(home, _crash_job, "report-b", "D0BBBBBBB")
    b_exec = _run(home, b)
    _in(home, jobs.update_job, a["id"], {"deliver": "slack:D0ZZZZZZZ"})
    restore()
    with _Ticker(tmp_path, home):  # a fresh ticker loop, as after a gateway restart
        wait_until(lambda: (_status(home, a_exec) or {}).get("status") == "delivered"
                   and (_status(home, b_exec) or {}).get("status") == "delivered",
                   timeout=30, what="both kept results delivered")
    assert ["output of report-a" in m for m in _to(sends, "D0AAAAAAA")] == [True]
    assert _to(sends, "D0ZZZZZZZ") == [] and len(_to(sends, "D0BBBBBBB")) == 1
    assert runs.count(a["id"]) == 1 and runs.count(b["id"]) == 1
    assert _in(home, executions.get_execution, a_exec)["delivery_outcome"] == "delivered"
    assert _in(home, jobs.get_job, a["id"])["last_status"] == "ok"


def test_a_crash_notice_the_queue_refuses_but_sent_directly_is_not_kept(ops, monkeypatch):
    home, runs, sends, _replies = ops
    _queue_refuses(monkeypatch)
    crash = _in(home, _crash_job, "crash-a", "D0AAAAAAA")
    _run(home, crash)
    saved = _in(home, jobs.get_job, crash["id"])
    assert len(_to(sends, "D0AAAAAAA")) == 1 and _kept(home) == []
    assert not saved.get("last_delivery_error") and runs.count(crash["id"]) == 1


def test_a_crash_notice_every_store_refuses_is_reported_not_durably_owed(ops, monkeypatch):
    home, runs, sends, replies = ops
    _queue_refuses(monkeypatch)

    def ledger_refuses(*a, **k):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(executions, "keep_owed_delivery", ledger_refuses)
    replies["D0AAAAAAA"] = ["ReadTimeout: read timed out"]
    crash = _in(home, _crash_job, "crash-a", "D0AAAAAAA")
    _run(home, crash)
    assert len(_to(sends, "D0AAAAAAA")) == 1
    error = _in(home, jobs.get_job, crash["id"])["last_delivery_error"]
    assert "NOT durably owed" in error and "disk I/O error" in error and "No space left" in error
    assert runs.count(crash["id"]) == 1
