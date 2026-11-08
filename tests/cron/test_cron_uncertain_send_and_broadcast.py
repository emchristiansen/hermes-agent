"""G3B r14-assessment repairs (t_034a540c/run9482): a cron result whose live send is uncertain or refused
stays owed, and an owed broadcast keeps its original audience. At least once, duplicates accepted
(Eric's instruction for t_034a540c); one uncertain message never holds back the others; no producing
job runs again.

1. G3B-LIVE-TIMEOUT-01: a live send that began but did not confirm in time is not delivered. Its queued
   row goes back to ``pending`` with its content and recipients, a later result is delivered meanwhile,
   and a later drain -- here a restarted owner with a fresh adapter -- actually resends it, whether the
   first send later fails, later succeeds (a duplicate, accepted) or never finishes.
2. G3B-FLOOD-01: a platform refusal that says how long to wait (``retry_after`` through the router, or
   ``flood_control:<seconds>`` / "Retry in N seconds" from the standalone sender) is not bypassed by the
   standalone fallback, and its row is not claimed before that wait has passed, across a restart; an
   unrelated result is delivered meanwhile. A generic network error still falls back at once and is
   retried on the ordinary backoff, and a refusal naming no readable wait gets no guessed cooldown.
3. G3B-RECIPIENT-03: a ``deliver: all`` result is resent only to the platforms ``all`` expanded to before
   its first send, at the addresses they resolved to then, across a restart and home-channel additions,
   removals and changes. An explicitly requested lane with no recipient yet still resolves later; a new
   broadcast uses the current configuration.

Composed path: the real job entry, queue, resolver, binding, drain, live lane and ``DeliveryRouter``.
Substituted: the job body, the platform I/O (a live adapter's ``send`` on a real event loop, and the
standalone sender), the queue's clock, and the queue's process identity for a restarted owner.
"""
from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace

import pytest

import tools.send_message_tool as send_tool
from cron import delivery_queue as q, executions as ex, jobs, scheduler as s, scheduler_delivery as d
from gateway.config import Platform
from gateway.platforms.base import SendResult


def _config(tmp_path, homes, platforms=("slack", "telegram", "discord")):
    lines = ["platforms:"]
    for name in platforms:
        lines += [f"  {name}:", "    enabled: true", "    token: test-token"]
        if homes.get(name):
            lines += ["    home_channel:", f"      platform: {name}", f"      chat_id: '{homes[name]}'"]
    (tmp_path / "config.yaml").write_text("\n".join(lines) + "\n")


@pytest.fixture
def wire(tmp_path, monkeypatch):
    """Real queue/drain/resolver under a test home; returns the queue clock, the job runs, the
    standalone sends ``(platform, chat)`` and scripted standalone replies by chat."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from gateway import config as gwconfig
    for attr in ("_config_cache", "_CONFIG_CACHE", "_cached_config"):
        if hasattr(gwconfig, attr):
            monkeypatch.setattr(gwconfig, attr, None)
    _config(tmp_path, {})
    clock = [0.0]
    monkeypatch.setattr(q, "time", SimpleNamespace(time=lambda: clock[0]))
    runs, standalone, replies = [], [], {}

    def run_job(job, **kw):
        runs.append(job["id"])
        return True, "raw", f"report of {job['name']}", None
    monkeypatch.setattr(s, "run_job", run_job)

    async def send_to_platform(platform, pconfig, chat_id, message, *, thread_id=None, media_files=None, **kw):
        standalone.append((platform.value, str(chat_id)))
        reply = replies.get(str(chat_id)) or []
        error = reply.pop(0) if reply else None
        if isinstance(error, dict):
            return error
        return {"error": error} if error else {"success": True, "message_id": f"s{len(standalone)}"}
    monkeypatch.setattr(send_tool, "_send_to_platform", send_to_platform)
    return SimpleNamespace(clock=clock, runs=runs, standalone=standalone, replies=replies)


def _queued_run(deliver, name):
    job = jobs.create_job(prompt="p", schedule="every 1h", deliver=deliver, name=name)
    s.run_one_job(job)
    assert jobs.get_job(job["id"])["last_status"] == "delivery_queued"
    return job["id"], ex.latest_execution(job["id"])["id"]


class _Loop:
    """A real gateway event loop on its own thread."""

    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()

    def stop(self):
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(10)
        assert not self.thread.is_alive()


def _restart_owner(monkeypatch, name):
    """The queue as another process sees it: no claim or in-memory state of the previous owner."""
    monkeypatch.setattr(q, "_PROCESS_ID", name)
    monkeypatch.setattr(q, "_ACTIVE_DELIVERIES", set())


# --- G3B-LIVE-TIMEOUT-01 ---------------------------------------------------------------------------

@pytest.mark.parametrize("late", ["fails", "succeeds", "never"])
def test_unconfirmed_live_send_stays_owed_while_later_results_go_and_is_resent(wire, tmp_path, monkeypatch, late):
    _config(tmp_path, {}, platforms=("telegram",))
    monkeypatch.setattr(d, "_LIVE_SEND_CONFIRM_TIMEOUT_SECS", 1.0)
    first, sent = _Loop(), []
    release, started, finished = asyncio.Event(), threading.Event(), threading.Event()

    async def send(chat_id, content, metadata=None):
        sent.append(("owner-1", chat_id))
        if chat_id != "111" or started.is_set():
            return SendResult(success=True, message_id="b")
        started.set()
        try:
            await release.wait()
            return (SendResult(success=False, error="network failed before acceptance") if late == "fails"
                    else SendResult(success=True, message_id="late"))
        finally:
            finished.set()
    job_a, row_a = _queued_run("telegram:111", "A")
    job_b, row_b = _queued_run("telegram:222", "B")
    try:
        assert s.drain_delivery_queue({Platform.TELEGRAM: SimpleNamespace(send=send)}, first.loop) == 2
        assert started.is_set() and sent == [("owner-1", "111"), ("owner-1", "222")]
        assert q.get_status(row_b)["status"] == "delivered"  # B is not held behind uncertain A
        if late != "never":
            first.loop.call_soon_threadsafe(release.set)
            assert finished.wait(10)
        owed = q.get_status(row_a)
        assert (owed["status"], owed["attempts"], owed["not_before"]) == ("pending", 1, 30.0)
        assert "report of A" in owed["content"] and "still in flight" in owed["error"]
        assert json.loads(owed["binding_json"])["targets"]["telegram:111"]["chat_id"] == "111"
        assert wire.standalone == []  # nothing stacked on the pending live send
        assert jobs.get_job(job_a)["last_status"] == "delivery_queued"
    finally:
        first.loop.call_soon_threadsafe(release.set)
        first.stop()

    _restart_owner(monkeypatch, "owner-2")  # the first owner is gone; its send never confirmed
    second, resent = _Loop(), []

    async def send_again(chat_id, content, metadata=None):
        resent.append(chat_id)
        return SendResult(success=True, message_id="a2")
    try:
        wire.clock[0] = 29.0
        assert s.drain_delivery_queue({Platform.TELEGRAM: SimpleNamespace(send=send_again)}, second.loop) == 0
        wire.clock[0] = 30.0
        assert s.drain_delivery_queue({Platform.TELEGRAM: SimpleNamespace(send=send_again)}, second.loop) == 1
    finally:
        second.stop()
    assert resent == ["111"] and q.get_status(row_a)["status"] == "delivered"
    assert jobs.get_job(job_a)["last_status"] == "ok"
    assert wire.runs == [job_a, job_b]  # resent from the stored result; no job ran again


# --- G3B-FLOOD-01 ----------------------------------------------------------------------------------

@pytest.mark.parametrize(("error", "retry_after", "due"), [
    ("flood_control:600", 600.0, 600.0),
    ("ratelimited", 45.0, 45.0),        # the router carries the structured wait, whatever the text says
    ("flood_control:5", 5.0, 30.0),     # a shorter wait never makes the row due before its backoff
])
def test_live_refusal_with_a_wait_is_not_bypassed_or_resent_early_across_restart(
        wire, tmp_path, monkeypatch, error, retry_after, due):
    _config(tmp_path, {}, platforms=("telegram",))
    gateway, sent = _Loop(), []

    async def send(chat_id, content, metadata=None):
        sent.append(chat_id)
        if chat_id == "111" and sent.count("111") == 1:
            return SendResult(success=False, error=error, retry_after=retry_after)
        return SendResult(success=True, message_id=str(len(sent)))
    adapters = {Platform.TELEGRAM: SimpleNamespace(send=send)}
    job_a, row_a = _queued_run("telegram:111", "A")
    job_b, row_b = _queued_run("telegram:222", "B")
    try:
        assert s.drain_delivery_queue(adapters, gateway.loop) == 2
        assert sent == ["111", "222"] and wire.standalone == []  # no other lane during the refusal
        refused = q.get_status(row_a)
        assert (refused["status"], refused["not_before"]) == ("pending", due) and "report of A" in refused["content"]
        assert q.get_status(row_b)["status"] == "delivered"
        _restart_owner(monkeypatch, "after-restart")
        wire.clock[0] = due - 1
        assert s.drain_delivery_queue(adapters, gateway.loop) == 0 and sent == ["111", "222"]
        wire.clock[0] = due
        assert s.drain_delivery_queue(adapters, gateway.loop) == 1
    finally:
        gateway.stop()
    assert sent == ["111", "222", "111"] and wire.standalone == []
    assert q.get_status(row_a)["status"] == "delivered" and wire.runs == [job_a, job_b]


@pytest.mark.parametrize("refusal", [
    "flood_control:600",
    "Telegram send failed: Flood control exceeded. Retry in 600 seconds",
    {"error": "rate limited", "retry_after": 600},
])
def test_standalone_refusal_with_a_wait_keeps_its_deadline(wire, tmp_path, refusal):
    _config(tmp_path, {}, platforms=("telegram",))
    wire.replies["111"] = [refusal]
    job_a, row_a = _queued_run("telegram:111", "A")
    assert s.drain_delivery_queue(None, None) == 1
    assert q.get_status(row_a)["not_before"] == 600.0
    wire.clock[0] = 599.0
    assert s.drain_delivery_queue(None, None) == 0
    wire.clock[0] = 600.0
    assert s.drain_delivery_queue(None, None) == 1
    assert wire.standalone == [("telegram", "111"), ("telegram", "111")]
    assert q.get_status(row_a)["status"] == "delivered" and wire.runs == [job_a]


@pytest.mark.parametrize("error", ["network unavailable", "flood_control:soon"])
def test_generic_or_unreadable_refusal_still_falls_back_at_once_and_backs_off_as_usual(wire, tmp_path, error):
    _config(tmp_path, {}, platforms=("telegram",))
    gateway = _Loop()

    async def send(chat_id, content, metadata=None):
        return SendResult(success=False, error=error)
    wire.replies["111"] = [error]
    job_a, row_a = _queued_run("telegram:111", "A")
    try:
        assert s.drain_delivery_queue({Platform.TELEGRAM: SimpleNamespace(send=send)}, gateway.loop) == 1
        assert wire.standalone == [("telegram", "111")]  # the ordinary fallback, no guessed cooldown
        assert q.get_status(row_a)["not_before"] == 30.0
        wire.clock[0] = 30.0
        assert s.drain_delivery_queue({Platform.TELEGRAM: SimpleNamespace(send=send)}, gateway.loop) == 1
    finally:
        gateway.stop()
    assert wire.standalone == [("telegram", "111")] * 2  # the fallback delivered the retry
    assert q.get_status(row_a)["status"] == "delivered" and wire.runs == [job_a]


# --- G3B-RECIPIENT-03 ------------------------------------------------------------------------------

def _due_now():
    with q._transaction() as conn:
        conn.execute("UPDATE deliveries SET not_before=0 WHERE status='pending'")


@pytest.mark.parametrize("later", [
    {"slack": "S-orig", "telegram": "T-new"},                 # a home channel added
    {"telegram": "T-new"},                                   # the original one removed, another added
    {"slack": "S-changed", "telegram": "T-new", "discord": "D-new"},
])
def test_owed_broadcast_keeps_its_original_audience_across_restart_and_config_changes(
        wire, tmp_path, monkeypatch, later):
    _config(tmp_path, {"slack": "S-orig"})
    wire.replies["S-orig"] = ["ReadTimeout: read timed out"]
    job_a, row_a = _queued_run("all", "A")
    assert s.drain_delivery_queue(None, None) == 1
    assert wire.standalone == [("slack", "S-orig")] and q.get_status(row_a)["status"] == "pending"
    _config(tmp_path, later)
    _restart_owner(monkeypatch, "after-restart")
    _due_now()
    assert s.drain_delivery_queue(None, None) == 1
    assert wire.standalone == [("slack", "S-orig")] * 2  # never the newly configured recipients
    assert q.get_status(row_a)["status"] == "delivered" and wire.runs == [job_a]
    job_b, row_b = _queued_run("all", "B")  # a new broadcast uses the configuration it finds
    assert s.drain_delivery_queue(None, None) == 1
    assert sorted(wire.standalone[2:]) == sorted((p, c) for p, c in later.items())
    assert q.get_status(row_b)["status"] == "delivered" and wire.runs == [job_a, job_b]


def test_owed_broadcast_resends_exactly_its_original_members(wire, tmp_path, monkeypatch):
    _config(tmp_path, {"slack": "S1", "telegram": "T1"})
    wire.replies["T1"] = ["ReadTimeout: read timed out"]
    job_a, row_a = _queued_run("all", "A")
    assert s.drain_delivery_queue(None, None) == 1
    assert sorted(wire.standalone) == [("slack", "S1"), ("telegram", "T1")]
    _config(tmp_path, {"slack": "S2", "discord": "D1"})
    _restart_owner(monkeypatch, "after-restart")
    _due_now()
    assert s.drain_delivery_queue(None, None) == 1
    assert sorted(wire.standalone[2:]) == [("slack", "S1"), ("telegram", "T1")]
    assert q.get_status(row_a)["status"] == "delivered" and wire.runs == [job_a]


def test_explicit_unresolved_lane_still_resolves_later_while_the_broadcast_does_not_grow(wire, tmp_path):
    _config(tmp_path, {"slack": "S1"})
    job_a, row_a = _queued_run("all,telegram", "A")
    assert s.drain_delivery_queue(None, None) == 1
    owed = q.get_status(row_a)
    assert wire.standalone == [("slack", "S1")] and owed["status"] == "pending"
    assert "no delivery target resolved for 'telegram'" in owed["error"]
    _config(tmp_path, {"slack": "S1", "telegram": "T-late", "discord": "D-new"})
    _due_now()
    assert s.drain_delivery_queue(None, None) == 1
    assert sorted(wire.standalone[1:]) == [("slack", "S1"), ("telegram", "T-late")]  # not D-new
    assert q.get_status(row_a)["status"] == "delivered" and wire.runs == [job_a]
