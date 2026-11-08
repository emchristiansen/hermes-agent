"""G4: an authorized platform reply is delivered at least once to its exact recipient.

Eric's controlling instruction (t_034a540c, ERIC-AT-LEAST-ONCE-VERBATIM.md): every message is delivered
at least once; duplicates are accepted; uncertainty about one message must not hold back the others.

Composed path: the real ``BasePlatformAdapter._process_message_background`` -> ``send_final_ledgered``
bracket writes the real ``state.db`` ledger; the real ``GatewayRunner`` sweeps (boot
``_redeliver_pending_obligations``, runtime ``_redeliver_failed_obligations_for_platform``) resend.
Only the platform transport is a recorder, and ledger writes fail where a case says so.
"""
import asyncio
import contextlib
import sqlite3
import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway import delivery_ledger as dl
from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource
from tests.waiting import async_wait_until

SESSION_KEY = "agent:main:slack:channel:C1"


@pytest.fixture(autouse=True)
def _fresh_db(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(dl, "_db_path", lambda: home / "state.db")
    monkeypatch.setattr(dl, "_spool_dir", lambda: home / "gateway" / "owed_replies")
    monkeypatch.setattr(BasePlatformAdapter, "_LEDGER_WRITE_RETRY_DELAYS", (0.001, 0.001), raising=False)
    monkeypatch.setattr(BasePlatformAdapter, "_LEDGER_PERSIST_BACKOFF_MAX_SECONDS", 0.01, raising=False)
    yield


class Transport(BasePlatformAdapter):  # type: ignore[misc]
    """The real base-class pipeline over a recording transport. ``outcomes`` maps a reply text to
    what its next send does: a SendResult, an exception to raise, or ``"hang"``."""

    def __init__(self, profile=None, platform=Platform.SLACK):
        super().__init__(PlatformConfig(enabled=True), platform)
        self.sent = []  # (chat_id, content, metadata) the platform accepted
        self.attempted = []  # every content handed to the transport
        self.outcomes = {}
        if profile:
            self._owner_profile = profile

    async def connect(self, *, is_reconnect=False):  # pragma: no cover
        return True

    async def disconnect(self):  # pragma: no cover
        return None

    async def get_chat_info(self, chat_id):  # pragma: no cover
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.attempted.append(content)
        plain = content.split("\n\n", 1)[1] if content.startswith("♻️") else content
        outcome = self.outcomes.get(plain, [None]).pop(0) if self.outcomes.get(plain) else None
        if outcome == "hang":
            await asyncio.Event().wait()
        if isinstance(outcome, BaseException):
            if isinstance(outcome, TimeoutError):
                self.sent.append((chat_id, content, metadata))  # the platform got it; the ACK was lost
            raise outcome
        if isinstance(outcome, SendResult):
            return outcome
        self.sent.append((chat_id, content, metadata))
        return SendResult(success=True, message_id=f"m{len(self.sent)}")


def _event(message_id, text="hello agent", chat_id="C1"):
    return MessageEvent(text=text, message_type=MessageType.TEXT, message_id=message_id,
                        source=SessionSource(platform=Platform.SLACK, chat_id=chat_id, chat_type="channel"))


async def _turn(adapter, message_id, answer, session_key=SESSION_KEY):
    adapter._message_handler = AsyncMock(return_value=answer)
    adapter._active_sessions[session_key] = asyncio.Event()
    await adapter._process_message_background(_event(message_id), session_key)


def _runner(adapters, profile_adapters=None):
    from gateway.run import GatewayRunner
    runner = object.__new__(GatewayRunner)
    runner.adapters = adapters
    runner._profile_adapters = profile_adapters or {}
    runner._active_profile_name = lambda: "default"
    store = MagicMock()
    store.clear_resume_pending = AsyncMock()
    store._store = None
    runner.session_store = None
    runner._async_session_store = store
    runner._running = True
    runner.scheduled = []
    runner._schedule_flood_redelivery = lambda platform, profile=None: runner.scheduled.append((platform, profile))
    return runner


def _rows():
    with dl._connect() as conn:
        return {r[0]: {"state": r[1], "attempts": r[2], "content": r[3], "last_error": r[4], "chat_id": r[5],
                       "thread_id": r[6], "profile": r[7], "platform": r[8]}
                for r in conn.execute("SELECT obligation_id, state, attempts, content, last_error, chat_id, "
                                      "thread_id, adapter_profile, platform FROM delivery_obligations")}


def _contents(adapter):
    return [content for _chat, content, _meta in adapter.sent]


def _later(seconds):
    return time.time() + seconds


@pytest.mark.asyncio
async def test_lost_ack_does_not_strand_the_next_reply_and_is_resent_as_a_duplicate(monkeypatch):
    adapter = Transport()
    runner = _runner({Platform.SLACK: adapter})
    adapter.gateway_runner = runner
    # The first reply's send times out after the platform accepted it (lost ACK: ambiguous).
    adapter.outcomes["first answer"] = [TimeoutError("read timed out")]
    await _turn(adapter, "m1", "first answer")
    (first,) = [oid for oid, row in _rows().items() if row["content"] == "first answer"]
    assert _rows()[first]["state"] == "attempting"
    assert (Platform.SLACK, None) in runner.scheduled  # its retry timer was armed
    # The next reply is not held behind the uncertain one.
    await _turn(adapter, "m2", "second answer")
    assert "second answer" in _contents(adapter)
    # Once no send holds it, the uncertain reply is resent, marked: a duplicate, accepted.
    monkeypatch.setattr(dl, "STRANDED_ATTEMPT_SECONDS", 0.0)
    assert await runner._redeliver_failed_obligations_for_platform(Platform.SLACK) == 1
    assert _contents(adapter).count("first answer") == 1
    assert _contents(adapter)[-1] == dl.UNCERTAIN_MARKER + "first answer"
    assert _rows()[first]["state"] == "delivered"


@pytest.mark.asyncio
async def test_repeated_failures_keep_the_reply_owed_past_three_attempts_and_a_day(monkeypatch):
    adapter = Transport()
    runner = _runner({Platform.SLACK: adapter})
    adapter.gateway_runner = runner
    adapter.outcomes["answer"] = [SendResult(success=False, error="ReadTimeout: read timed out")] * 4
    await _turn(adapter, "m1", "answer")
    (oid,) = _rows()
    with dl._connect() as conn:  # a reply first owed two days ago
        conn.execute("UPDATE delivery_obligations SET created_at=? WHERE obligation_id=?",
                     (time.time() - 2 * 24 * 3600, oid))
    for attempt in range(1, 5):  # the 4th retry (5th send) lands
        assert _rows()[oid]["state"] == "failed"
        claimed = dl.sweep_failed_for_runtime("slack", now=_later(4000))
        assert [r["obligation_id"] for r in claimed] == [oid]
        await runner._redeliver_claimed_obligations(claimed)
        assert _rows()[oid]["attempts"] == attempt
    assert _rows()[oid]["state"] == "delivered"
    assert _contents(adapter) == [dl.RECONNECTED_MARKER + "answer"]


@pytest.mark.asyncio
async def test_unwritable_ledger_then_failed_send_is_persisted_until_owed_and_redelivered(monkeypatch):
    """Persistence failure before the send AND a failed send: the reply is neither dropped nor
    silently given up; its row is written once the store takes writes again, then it is resent."""
    adapter = Transport()
    runner = _runner({Platform.SLACK: adapter})
    adapter.gateway_runner = runner
    real, refusals = dl.record_obligation, []

    def flaky(**kwargs):
        if len(refusals) < 6:  # 3 inline tries before the send, the owed write, two background tries
            refusals.append(kwargs["state"])
            raise sqlite3.OperationalError("database is locked")
        return real(**kwargs)
    monkeypatch.setattr(dl, "record_obligation", flaky)
    adapter.outcomes["answer"] = [SendResult(success=False, error="ReadTimeout: read timed out")]
    await _turn(adapter, "m1", "answer")
    # The background persistence writes the row, then arms its timer.
    await async_wait_until(lambda: runner.scheduled and _rows(), what='the owed row persisted and its timer armed')
    # Three inline tries before the send and the owed write after it fail; the reply is spooled outside
    # state.db and the background task moves that row into the ledger once it takes writes again.
    assert refusals[:4] == ["attempting"] * 3 + ["failed"]
    (oid, row), = _rows().items()
    assert (row["state"], row["content"], row["last_error"]) == ("failed", "answer", "ReadTimeout: read timed out")
    assert ("slack", "default") in runner.scheduled and dl.spooled_replies() == []
    claimed = dl.sweep_failed_for_runtime("slack", now=_later(60))
    await runner._redeliver_claimed_obligations(claimed)
    assert _contents(adapter) == [dl.RECONNECTED_MARKER + "answer"]
    assert _rows()[oid]["state"] == "delivered"


@pytest.mark.asyncio
async def test_unwritable_ledger_with_a_successful_send_owes_nothing(monkeypatch):
    adapter = Transport()
    adapter.gateway_runner = _runner({Platform.SLACK: adapter})

    def refuse(**kwargs):
        raise sqlite3.OperationalError("disk I/O error")
    monkeypatch.setattr(dl, "record_obligation", refuse)
    await _turn(adapter, "m1", "answer")
    assert _contents(adapter) == ["answer"]
    assert not adapter._background_tasks  # nothing owed: no persistence was spawned


@pytest.mark.asyncio
async def test_failed_outcome_write_leaves_an_owed_row_with_its_timer_armed(monkeypatch):
    """``mark_failed`` itself fails after a refused send: the row stays 'attempting' under this live
    process; the runtime sweep resends it once no send holds it."""
    adapter = Transport()
    runner = _runner({Platform.SLACK: adapter})
    adapter.gateway_runner = runner

    def broken(*args):
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(dl, "mark_failed", broken)
    monkeypatch.setattr(dl, "record_refusal", broken)  # the store keeps refusing the outcome (G4-REFUSAL-01)
    adapter.outcomes["answer"] = [SendResult(success=False, error="ReadTimeout: read timed out")]
    await _turn(adapter, "m1", "answer")
    (row,) = _rows().values()
    assert row["state"] == "attempting"
    assert (Platform.SLACK, None) in runner.scheduled
    assert dl.sweep_failed_for_runtime("slack") == []  # not before the stranded grace
    assert dl.pending_retries()[0]["not_before"] <= time.time() + dl.STRANDED_ATTEMPT_SECONDS


@pytest.mark.asyncio
async def test_failed_outcome_write_row_is_resent_after_the_grace(monkeypatch, tmp_path):
    adapter = Transport()
    runner = _runner({Platform.SLACK: adapter})
    adapter.gateway_runner = runner
    real_mark_failed = dl.mark_failed

    def broken(*args):
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(dl, "mark_failed", broken)
    monkeypatch.setattr(dl, "record_refusal", broken)  # the store keeps refusing the outcome (G4-REFUSAL-01)
    adapter.outcomes["answer"] = [SendResult(success=False, error="ReadTimeout: read timed out")]
    await _turn(adapter, "m1", "answer")
    monkeypatch.setattr(dl, "mark_failed", real_mark_failed)
    claimed = dl.sweep_failed_for_runtime("slack", now=_later(dl.STRANDED_ATTEMPT_SECONDS + 1))
    assert [r["marker"] for r in claimed] == [dl.UNCERTAIN_MARKER]
    await runner._redeliver_claimed_obligations(claimed)
    assert _contents(adapter) == [dl.UNCERTAIN_MARKER + "answer"]
    assert next(iter(_rows().values()))["state"] == "delivered"


@pytest.mark.asyncio
async def test_failed_delivered_write_is_recorded_in_the_background_under_the_live_owner(monkeypatch):
    """The send succeeded but ``mark_delivered`` exhausted its inline tries: a background retry records
    it once the store takes writes again (no restart needed); no duplicate is sent."""
    adapter = Transport()
    runner = _runner({Platform.SLACK: adapter})
    adapter.gateway_runner = runner
    real_mark_delivered, refusals = dl.mark_delivered, []

    def flaky(*args):
        if len(refusals) < 5:
            refusals.append(args)
            raise sqlite3.OperationalError("database is locked")
        return real_mark_delivered(*args)
    monkeypatch.setattr(dl, "mark_delivered", flaky)
    await _turn(adapter, "m1", "answer")
    await async_wait_until(lambda: next(iter(_rows().values()))["state"] == "delivered", what='the reply delivered')
    assert len(refusals) == 5 and next(iter(_rows().values()))["state"] == "delivered"
    assert _contents(adapter) == ["answer"]


@pytest.mark.asyncio
async def test_failed_delivered_write_that_never_lands_resends_a_duplicate_rather_than_lose_the_reply(monkeypatch):
    adapter = Transport()
    runner = _runner({Platform.SLACK: adapter})
    adapter.gateway_runner = runner
    real_mark_delivered = dl.mark_delivered

    def broken(*args):
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(dl, "mark_delivered", broken)
    await _turn(adapter, "m1", "answer")
    assert next(iter(_rows().values()))["state"] == "attempting"
    for task in list(adapter._background_tasks):
        task.cancel()  # the store never accepted the mark while that owner lived
    monkeypatch.setattr(dl, "mark_delivered", real_mark_delivered)
    claimed = dl.sweep_failed_for_runtime("slack", now=_later(dl.STRANDED_ATTEMPT_SECONDS + 1))
    await runner._redeliver_claimed_obligations(claimed)
    assert _contents(adapter) == ["answer", dl.UNCERTAIN_MARKER + "answer"]  # duplicate, accepted


@pytest.mark.asyncio
async def test_a_cancelled_send_stays_owed_and_its_timer_is_armed(monkeypatch):
    adapter = Transport()
    runner = _runner({Platform.SLACK: adapter})
    adapter.gateway_runner = runner
    adapter.outcomes["answer"] = ["hang"]
    task = asyncio.create_task(_turn(adapter, "m1", "answer"))
    await async_wait_until(lambda: adapter.attempted, what='the send started')  # the send is under way (and hangs)
    assert len(_rows()) == 1
    assert dl.sweep_failed_for_runtime("slack", now=_later(dl.STRANDED_ATTEMPT_SECONDS + 1)) == []  # in flight
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert (Platform.SLACK, None) in runner.scheduled
    claimed = dl.sweep_failed_for_runtime("slack", now=_later(dl.STRANDED_ATTEMPT_SECONDS + 1))
    await runner._redeliver_claimed_obligations(claimed)
    assert _contents(adapter) == [dl.UNCERTAIN_MARKER + "answer"]


@pytest.mark.asyncio
async def test_restart_recovery_beyond_old_limits_goes_only_to_the_exact_recipient():
    """Boot sweep of a dead owner's rows: older than a day and past three attempts, each reply goes
    to its exact platform, bot profile, chat and thread; a disconnected bot's reply stays owed."""
    default, reviewer = Transport(platform=Platform.TELEGRAM), Transport("reviewer", Platform.TELEGRAM)
    for oid, profile, chat, thread in (("ob-a", None, "C9", "T9"), ("ob-b", "reviewer", "C7", None),
                                       ("ob-c", "other", "C5", "T5")):
        dl.record_obligation(obligation_id=oid, session_key=f"agent:x:telegram:dm:{chat}", platform="telegram",
                             chat_id=chat, thread_id=thread, content=f"reply {oid}", adapter_profile=profile,
                             state="attempting")
    with dl._connect() as conn:
        conn.execute("UPDATE delivery_obligations SET attempts=7, created_at=?, owner_pid=999999999, "
                     "owner_started_at=1", (time.time() - 3 * 24 * 3600,))
    runner = _runner({Platform.TELEGRAM: default}, {"reviewer": {Platform.TELEGRAM: reviewer}})
    assert await runner._redeliver_pending_obligations() == 2
    assert default.sent == [("C9", dl.RECOVERED_MARKER + "reply ob-a", {"thread_id": "T9"})]
    assert reviewer.sent == [("C7", dl.RECOVERED_MARKER + "reply ob-b", None)]
    rows = _rows()
    assert rows["ob-a"]["state"] == rows["ob-b"]["state"] == "delivered"
    assert (rows["ob-c"]["state"], rows["ob-c"]["attempts"]) == ("attempting", 7)


@pytest.mark.asyncio
async def test_a_redelivery_send_that_never_returns_does_not_hold_back_the_next_row(monkeypatch):
    adapter = Transport()
    for oid in ("ob-1", "ob-2"):
        dl.record_obligation(obligation_id=oid, session_key=SESSION_KEY, platform="slack", chat_id="C1",
                             thread_id=None, content=f"reply {oid}", state="attempting")
    with dl._connect() as conn:
        conn.execute("UPDATE delivery_obligations SET owner_pid=999999999, owner_started_at=1")
    adapter.outcomes["reply ob-1"] = ["hang"]
    runner = _runner({Platform.SLACK: adapter})
    monkeypatch.setattr(type(runner), "_REDELIVERY_SEND_TIMEOUT_SECONDS", 0.05)
    claimed = await runner._claim_pending_obligations()
    claimed.sort(key=lambda r: r["obligation_id"])
    assert await runner._redeliver_claimed_obligations(claimed) == 1
    rows = _rows()
    assert rows["ob-2"]["state"] == "delivered"
    assert (rows["ob-1"]["state"], rows["ob-1"]["last_error"]) == ("failed", "redelivery send timed out")
    assert dl.retry_not_before(time.time(), rows["ob-1"]["last_error"], rows["ob-1"]["attempts"]) is not None


def test_owed_rows_are_never_pruned_however_many():
    for n in range(dl._MAX_ROWS + 100):
        dl.record_obligation(obligation_id=f"owed-{n}", session_key=SESSION_KEY, platform="slack", chat_id="C1",
                             thread_id=None, content=f"owed {n}", state=("pending", "attempting", "failed")[n % 3])
    for n in range(50):
        dl.record_obligation(obligation_id=f"done-{n}", session_key=SESSION_KEY, platform="slack", chat_id="C1",
                             thread_id=None, content=f"done {n}")
        dl.mark_delivered(f"done-{n}")
    dl.record_obligation(obligation_id="trigger", session_key=SESSION_KEY, platform="slack", chat_id="C1",
                         thread_id=None, content="trigger")
    rows = _rows()
    assert all(f"owed-{n}" in rows for n in range(dl._MAX_ROWS + 100))
    assert not [oid for oid in rows if oid.startswith("done-")]


def test_rate_limit_wait_is_honoured_past_any_attempt_count():
    dl.record_obligation(obligation_id="ob-1", session_key=SESSION_KEY, platform="slack", chat_id="C1",
                         thread_id=None, content="x", state="failed", last_error="flood_control:900")
    with dl._connect() as conn:
        conn.execute("UPDATE delivery_obligations SET attempts=9, updated_at=1000.0")
    assert dl.sweep_failed_for_runtime("slack", now=1000.0 + 899) == []
    claimed = dl.sweep_failed_for_runtime("slack", now=1000.0 + 900)
    assert [r["marker"] for r in claimed] == [dl.FLOOD_MARKER]


def test_a_dead_chat_refusal_is_not_hammered_but_stays_owed_for_the_next_boot():
    dl.record_obligation(obligation_id="ob-1", session_key=SESSION_KEY, platform="telegram", chat_id="C1",
                         thread_id=None, content="x", state="failed",
                         last_error="Forbidden: bot was blocked by the user")
    assert dl.sweep_failed_for_runtime("telegram", now=_later(10 ** 6)) == []
    assert dl.pending_retries(now=_later(10 ** 6)) == []
    assert _rows()["ob-1"]["state"] == "failed"
    with dl._connect() as conn:
        conn.execute("UPDATE delivery_obligations SET owner_pid=999999999, owner_started_at=1, attempts=12")
    claimed = dl.sweep_recoverable(deliverable_platforms={"telegram"})
    assert [r["obligation_id"] for r in claimed] == ["ob-1"]


@pytest.mark.asyncio
async def test_ledger_unavailable_before_the_send_still_owes_a_failed_reply(monkeypatch):
    """The ledger gate itself fails (not a disabled config) before the send: the reply is flagged
    unledgered, so a failed send is written as owed once the store answers, then resent."""
    adapter = Transport()
    runner = _runner({Platform.SLACK: adapter})
    adapter.gateway_runner = runner
    real_enabled, calls = dl.ledger_enabled, []

    def broken_gate(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise ImportError("cannot import name 'ledger_enabled' (gateway upgraded on disk)")
        return real_enabled(*args, **kwargs)
    monkeypatch.setattr(dl, "ledger_enabled", broken_gate)
    adapter.outcomes["answer"] = [SendResult(success=False, error="ReadTimeout: read timed out")]
    await _turn(adapter, "m1", "answer")
    (row,) = _rows().values()
    assert (row["state"], row["content"]) == ("failed", "answer")
    claimed = dl.sweep_failed_for_runtime("slack", now=_later(60))
    await runner._redeliver_claimed_obligations(claimed)
    assert _contents(adapter) == [dl.RECONNECTED_MARKER + "answer"]


@pytest.mark.asyncio
async def test_an_explicitly_disabled_ledger_records_nothing(monkeypatch):
    """``gateway.delivery_ledger: false`` is a configuration choice, kept distinct from an outage."""
    adapter = Transport()
    adapter.gateway_runner = _runner({Platform.SLACK: adapter})
    monkeypatch.setattr(dl, "ledger_enabled", lambda *a, **k: False)
    adapter.outcomes["answer"] = [SendResult(success=False, error="ReadTimeout: read timed out")]
    await _turn(adapter, "m1", "answer")
    assert _rows() == {} and dl.spooled_replies() == [] and not adapter._background_tasks


def _thread_event(message_id, text="hello agent"):
    return MessageEvent(text=text, message_type=MessageType.TEXT, message_id=message_id,
                        source=SessionSource(platform=Platform.TELEGRAM, chat_id="C42", chat_type="group",
                                             thread_id="T7"))


@pytest.mark.asyncio
async def test_a_refusing_ledger_spools_the_exact_reply_and_a_restart_redelivers_those_bytes(monkeypatch):
    """Prolonged ledger failure, a failed send, then the process dies: the exact reply and recipient
    (platform, bot profile, chat, thread) were spooled outside state.db, so the next process puts that
    row in the ledger and sends those bytes; the turn is not re-run (the handler ran once)."""
    adapter = Transport("reviewer", Platform.TELEGRAM)
    runner = _runner({}, {"reviewer": {Platform.TELEGRAM: adapter}})
    adapter.gateway_runner = runner
    answer = "Exact reply — with ünïcode, `code` and\nnewlines."
    real_record = dl.record_obligation

    def refuse(**kwargs):
        raise sqlite3.OperationalError("disk I/O error")
    monkeypatch.setattr(dl, "record_obligation", refuse)
    adapter.outcomes[answer] = [SendResult(success=False, error="ReadTimeout: read timed out")]
    adapter._message_handler = AsyncMock(return_value=answer)
    adapter.chunked_send_only = False
    session_key = "agent:reviewer:telegram:group:C42:T7"
    adapter._active_sessions[session_key] = asyncio.Event()
    await adapter._process_message_background(_thread_event("m1"), session_key)
    assert adapter.attempted == [answer] and adapter.sent == []
    (spooled,) = dl.spooled_replies()
    assert (spooled["content"], spooled["platform"], spooled["chat_id"], spooled["thread_id"],
            spooled["adapter_profile"]) == (answer, "telegram", "C42", "T7", "reviewer")
    assert _rows() == {}
    for task in list(adapter._background_tasks):  # the process dies while the ledger still refuses
        task.cancel()
    monkeypatch.setattr(dl, "record_obligation", real_record)
    # The next process: a fresh adapter and runner; the ledger accepts writes again.
    fresh = Transport("reviewer", Platform.TELEGRAM)
    successor = _runner({}, {"reviewer": {Platform.TELEGRAM: fresh}})
    fresh.gateway_runner = successor
    await successor._claim_pending_obligations()
    assert dl.spooled_replies() == []
    assert ("telegram", "reviewer") in successor.scheduled
    (row,) = _rows().values()
    assert (row["state"], row["content"], row["chat_id"], row["thread_id"], row["profile"]) == (
        "failed", answer, "C42", "T7", "reviewer")
    claimed = dl.sweep_failed_for_runtime("telegram", now=_later(60), profile="reviewer")
    await successor._redeliver_claimed_obligations(claimed)
    assert fresh.sent == [("C42", dl.RECONNECTED_MARKER + answer, {"thread_id": "T7"})]
    assert adapter._message_handler.await_count == 1  # the original bytes, not a fresh answer
    assert next(iter(_rows().values()))["state"] == "delivered"


@pytest.mark.asyncio
async def test_ledger_and_spool_both_refusing_is_reported_and_retried_until_spooled(monkeypatch, caplog):
    """Every store refuses (the spool before the send, and again after it failed): the reply is reported
    as NOT durable (held in memory, marker kept) and the background retry spools it as soon as the spool
    accepts, then moves it into the ledger once the ledger accepts writes (its adoption is a ledger write
    too, refused meanwhile)."""
    adapter = Transport()
    runner = _runner({Platform.SLACK: adapter})
    adapter.gateway_runner = runner
    real_record, real_spool, spool_refusals = dl.record_obligation, dl.spool_owed_reply, []
    real_adopt = dl.adopt_spooled_replies

    def refuse(**kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    def adopt():
        if dl.record_obligation is refuse:
            raise sqlite3.OperationalError("disk I/O error")
        return real_adopt()
    monkeypatch.setattr(dl, "adopt_spooled_replies", adopt)

    def flaky_spool(**kwargs):
        if len(spool_refusals) < 2:
            spool_refusals.append(1)
            raise OSError(28, "No space left on device")
        return real_spool(**kwargs)
    monkeypatch.setattr(dl, "record_obligation", refuse)
    monkeypatch.setattr(dl, "spool_owed_reply", flaky_spool)
    adapter.outcomes["answer"] = [SendResult(success=False, error="ReadTimeout: read timed out")]
    with caplog.at_level("ERROR", logger="gateway.platforms.base"):
        await _turn(adapter, "m1", "answer")
    assert any("is NOT durably owed" in r.getMessage() for r in caplog.records)
    await async_wait_until(lambda: dl.spooled_replies(), what='the reply spooled')
    assert [r["content"] for r in dl.spooled_replies()] == ["answer"]
    monkeypatch.setattr(dl, "record_obligation", real_record)
    # The same background task now moves the spool into the ledger, then arms the timer.
    await async_wait_until(lambda: _rows() and runner.scheduled, what='the spooled reply moved into the ledger')
    assert [r["content"] for r in _rows().values()] == ["answer"] and dl.spooled_replies() == []
    assert ("slack", "default") in runner.scheduled


@pytest.mark.asyncio
async def test_a_process_death_during_the_send_after_a_refused_row_is_redelivered_from_the_spool(monkeypatch):
    """G4 crash window (owner8288): the ledger refused the row BEFORE the send, and the process dies
    during the send (no finally, no background task). The exact reply and recipient were spooled before
    the send, so a later reply B is delivered meanwhile, and the next process -- whose ledger still
    refuses at first -- redelivers A's original bytes once the ledger accepts, without another handler
    run."""
    adapter = Transport("reviewer", Platform.TELEGRAM)
    runner = _runner({}, {"reviewer": {Platform.TELEGRAM: adapter}})
    adapter.gateway_runner = runner
    answer, later = "A's exact reply — ünïcode\nline two", "B's later reply"
    real_record, real_adopt = dl.record_obligation, dl.adopt_spooled_replies

    def refuse(**kwargs):
        raise sqlite3.OperationalError("disk I/O error")
    monkeypatch.setattr(dl, "record_obligation", refuse)
    adapter.outcomes[answer] = ["hang"]  # the send never returns: the process dies inside it
    adapter._message_handler = AsyncMock(side_effect=[answer, later])
    adapter.chunked_send_only = False
    key_a, key_b = "agent:reviewer:telegram:group:C42:T7", "agent:reviewer:telegram:group:C43"
    adapter._active_sessions[key_a] = asyncio.Event()
    a_task = asyncio.create_task(adapter._process_message_background(_thread_event("m1"), key_a))
    await async_wait_until(lambda: adapter.attempted, what='the send started')
    assert adapter.attempted == [answer] and adapter.sent == []
    (spooled,) = dl.spooled_replies()  # durable BEFORE the send returned
    assert (spooled["content"], spooled["platform"], spooled["chat_id"], spooled["thread_id"],
            spooled["adapter_profile"]) == (answer, "telegram", "C42", "T7", "reviewer")
    # B is not held behind A's uncertain send: it is delivered (and, sent, unspooled).
    adapter._active_sessions[key_b] = asyncio.Event()
    b_event = MessageEvent(text="next", message_type=MessageType.TEXT, message_id="m2",
                           source=SessionSource(platform=Platform.TELEGRAM, chat_id="C43", chat_type="group"))
    await adapter._process_message_background(b_event, key_b)
    assert [(chat, content) for chat, content, _m in adapter.sent] == [("C43", later)]
    assert [r["content"] for r in dl.spooled_replies()] == [answer]
    # The process dies here: A's send never returns, its finally never runs. The next process starts
    # with the ledger still refusing; the spool waits, then is adopted once the ledger accepts.
    adopt_attempts = []

    def adopt_refusing():
        adopt_attempts.append(1)
        if len(adopt_attempts) == 1:
            raise sqlite3.OperationalError("disk I/O error")
        return real_adopt()
    monkeypatch.setattr(dl, "adopt_spooled_replies", adopt_refusing)
    monkeypatch.setattr(dl, "record_obligation", real_record)
    fresh = Transport("reviewer", Platform.TELEGRAM)
    successor = _runner({}, {"reviewer": {Platform.TELEGRAM: fresh}})
    successor._SPOOL_ADOPT_BACKOFF_SECONDS = (0.01, 0.05)
    fresh.gateway_runner = successor
    try:
        await successor._claim_pending_obligations()
        await async_wait_until(lambda: not dl.spooled_replies(), what='the spool adopted')
        assert len(adopt_attempts) >= 2 and dl.spooled_replies() == []
        assert ("telegram", "reviewer") in successor.scheduled
        claimed = dl.sweep_failed_for_runtime("telegram", now=_later(60), profile="reviewer")
        await successor._redeliver_claimed_obligations(claimed)
        assert fresh.sent == [("C42", dl.RECONNECTED_MARKER + answer, {"thread_id": "T7"})]
        assert adapter._message_handler.await_count == 2  # A and B once each: no fresh answer for A
    finally:
        a_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await a_task


@pytest.mark.asyncio
async def test_a_spooled_reply_names_the_turn_that_produced_it(monkeypatch):
    """G4-STARTUP-01: crash recovery treats as delivered from the spool only the exact turn a spool row
    names, so both live spool routes (before the send, and after a failed send) record the producing
    turn's marker token; a later turn of the same session is then still recovered from its transcript."""
    adapter = Transport()

    def refuse(**kwargs):
        raise sqlite3.OperationalError("disk I/O error")
    monkeypatch.setattr(dl, "record_obligation", refuse)
    before = _event("m1")
    before._gateway_active_turn_token = "turn-A"
    assert await adapter._spool_before_send(before, SESSION_KEY, "answer A", adapter)
    after = _event("m2")
    after._gateway_active_turn_token = "turn-B"
    await adapter._owe_unledgered_reply(after, SESSION_KEY, "answer B", adapter, "ReadTimeout")
    try:
        assert dl.spooled_turns() == {(SESSION_KEY, "turn-A"), (SESSION_KEY, "turn-B")}
    finally:
        for task in list(adapter._background_tasks):
            task.cancel()
