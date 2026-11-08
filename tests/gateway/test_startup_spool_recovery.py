"""G4 startup, spool and retry recovery (t_034a540c; findings G4-STARTUP-01..04 of the run8484 review, and
G4-STARTUP-05 of the r6 review), and the both-store refusal window (owner 8807).

Eric's controlling instruction (ERIC-AT-LEAST-ONCE-VERBATIM.md): every message is delivered at least once;
duplicates are accepted; uncertainty about one message must never strand the others, and an uncertain
message stays retryable.

Each case runs the real recovery producers and consumers (session store, transcript, crash recovery,
owed-reply spool, delivery ledger, retry worker, boot sends) and asserts what the recording transport
finally received. Only the transport is fake, and a store fails where a case says so.
"""
import asyncio
import contextlib
import json
import sqlite3
import threading
import time

import pytest

import gateway.run as gateway_run
from gateway import delivery_ledger as dl
from gateway.config import Platform
from gateway.platforms.base import SendResult
from gateway.run import GatewayRunner
from tests.gateway.restart_test_helpers import RestartTestAdapter, make_restart_runner
from tests.gateway.test_active_turn_recovery import _close_store_db, _make_db_store, _make_source
from tests.gateway.test_delivery_ledger_at_least_once import Transport, _fresh_db, _runner, _turn  # _fresh_db: autouse
from tests.gateway.test_delivery_refusal_persistence import (
    FLOOD, _model_owner_death, _new_process, _oid, _recovered_rows, _refuse_writes)
from tests.gateway.test_delivery_refusal_persistence import _turn as _refused_turn

# Each wait below is a hang guard only: the delivery it waits for happens in milliseconds when it happens.
_GUARD_SECONDS = 30


@pytest.fixture
def retries_due_at_once(monkeypatch):
    """A failed row is due for its retry at once and the timer adds no slack, so the real retry
    worker delivers inside the test."""
    monkeypatch.setattr(dl, "_RETRY_BACKOFF_SECONDS", (0.0,))
    monkeypatch.setattr(dl, "FLOOD_RETRY_SLACK_SECONDS", 0.0)


def _real_retry_worker(runner):
    runner._schedule_flood_redelivery = GatewayRunner._schedule_flood_redelivery.__get__(runner)
    runner._background_tasks = set()


async def _until_retry_workers_exit(runner):
    """Await the retry workers until none is left: each exits once its bot identity owes nothing."""
    while getattr(runner, "_flood_redelivery_tasks", None):
        await asyncio.wait_for(asyncio.gather(*runner._flood_redelivery_tasks.values(),
                                              return_exceptions=True), _GUARD_SECONDS)


def _received(adapter):
    """(chat, reply text without any recovery prefix) for every send the platform accepted."""
    return sorted((chat, content.split("\n\n", 1)[-1]) for chat, content, _meta in adapter.sent)


@pytest.mark.asyncio
@pytest.mark.parametrize("older_spool", [False, True], ids=["no-older-spool", "older-reply-A-spooled"])
async def test_an_older_spooled_reply_does_not_strand_a_newer_crash_left_turn(
        tmp_path, monkeypatch, retries_due_at_once, older_spool):
    """G4-STARTUP-01. Reply A waits in the owed-reply spool (a crash-left reply the ledger refused at an
    earlier boot). A later turn B in the same session persists its final reply, and the process dies
    before ledgering it. The next boot must still recover B from its transcript: A's spool entry owns
    A's turn, not B's. Both reach the original chat; neither turn is re-run. The no-older-spool case
    is the positive control."""
    store = _make_db_store(tmp_path / "session-home")
    source = _make_source()
    entry = store.get_or_create_session(source)
    adapter = Transport(platform=Platform.DISCORD)
    runner = _runner({Platform.DISCORD: adapter})
    runner.session_store, runner._async_session_store = store, None
    _real_retry_worker(runner)
    monkeypatch.setattr(dl, "ledger_enabled", lambda: True)

    if older_spool:
        # Boot 1: turn A was crash-left with its reply persisted, and the ledger refused it, so the
        # real crash recovery spooled A and cleared A's marker. The ledger kept refusing; process died.
        store.mark_turn_active(entry.session_key)
        store.append_to_transcript(entry.session_id, {"role": "user", "content": "question A"})
        store.append_to_transcript(entry.session_id, {"role": "assistant", "content": "older reply A"})
        real_record, real_adopt = dl.record_crash_left_reply, dl.adopt_spooled_replies

        def refuse(**_kwargs):
            raise sqlite3.OperationalError("disk I/O error")
        monkeypatch.setattr(dl, "record_crash_left_reply", refuse)
        monkeypatch.setattr(dl, "adopt_spooled_replies", lambda: refuse())
        runner._SPOOL_ADOPT_BACKOFF_SECONDS = (3600.0, 3600.0)
        assert await runner._ledger_crash_left_replies(3600) == 1
        for task in list(runner._background_tasks):  # the process dies
            task.cancel()
        assert [r["content"] for r in dl.spooled_replies()] == ["older reply A"]
        assert entry.active_turn_token is None
        monkeypatch.setattr(dl, "record_crash_left_reply", real_record)
        monkeypatch.setattr(dl, "adopt_spooled_replies", real_adopt)
        runner._background_tasks = set()

    # Turn B: its final reply is persisted, then the process dies before the reply is ledgered.
    store.mark_turn_active(entry.session_key)
    store.append_to_transcript(entry.session_id, {"role": "user", "content": "question B"})
    store.append_to_transcript(entry.session_id, {"role": "assistant", "content": "newer reply B"})

    # Next boot: crash recovery, then the boot claim and send, then the retry worker.
    resumed, ledgered = await runner._recover_unclean_sessions()
    assert (resumed, ledgered) == (0, 1)  # B is owed delivery, never re-run
    assert entry.active_turn_token is None and entry.resume_pending is False
    await runner._redeliver_claimed_obligations(await runner._claim_pending_obligations())
    await _until_retry_workers_exit(runner)

    expected = [(source.chat_id, "newer reply B")]
    if older_spool:
        expected = sorted([(source.chat_id, "older reply A"), *expected])
    assert _received(adapter) == expected, "a reply was stranded"
    assert all(meta == {"thread_id": source.thread_id} for _chat, _content, meta in adapter.sent)
    assert dl.spooled_replies() == [] and dl.pending_retries() == []
    _close_store_db(store)


class _SignallingTransport(Transport):
    def __init__(self, profile):
        super().__init__(profile)
        self.delivered = asyncio.Event()

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        result = await super().send(chat_id, content, reply_to=reply_to, metadata=metadata)
        self.delivered.set()
        return result


@pytest.mark.asyncio
async def test_partial_spool_adoption_delivers_each_committed_profile_while_another_is_refused(
        monkeypatch, retries_due_at_once):
    """G4-STARTUP-02. Two bots' replies wait in the spool. The boot's adoption is refused, so a
    background retry takes over; it commits profile-A's reply and is then refused on profile-B's, which
    the ledger keeps refusing. No profile-A worker exists beforehand. A must reach its bot and chat
    while B is still refused (B's trouble must not strand A), and B once the ledger accepts it; no
    reconnect, new reply or restart."""
    a_bot, b_bot = _SignallingTransport("profile-A"), _SignallingTransport("profile-B")
    runner = _runner({}, {"profile-A": {Platform.SLACK: a_bot}, "profile-B": {Platform.SLACK: b_bot}})
    _real_retry_worker(runner)
    runner._SPOOL_ADOPT_BACKOFF_SECONDS = (0.001, 0.001)
    for oid, profile, chat in [("reply-A", "profile-A", "CA"), ("reply-B", "profile-B", "CB")]:
        dl.spool_owed_reply(obligation_id=oid, session_key="", platform="slack", chat_id=chat, thread_id=None,
                            content=f"owed {oid}", adapter_profile=profile)

    # Refuse A's adoption write once (the boot's pass), and B's until A has been delivered. Each
    # adoption call writes the spool files in ``spooled_replies`` order, so the write being made is
    # known; every other ledger write is untouched.
    refusals = {"reply-A": 1}
    adopting = threading.local()
    real_adopt, real_transaction, real_spooled = dl.adopt_spooled_replies, dl._transaction, dl.spooled_replies

    def adopt():
        adopting.order = [r["obligation_id"] for r in real_spooled()]
        try:
            return real_adopt()
        finally:
            adopting.order = None

    @contextlib.contextmanager
    def transaction():
        order = getattr(adopting, "order", None)
        if order:
            oid = order.pop(0)
            if refusals.get(oid) or (oid == "reply-B" and not a_bot.delivered.is_set()):
                refusals[oid] = max(refusals.get(oid, 0) - 1, 0)
                raise sqlite3.OperationalError("database is locked")
        with real_transaction() as conn:
            yield conn
    monkeypatch.setattr(dl, "adopt_spooled_replies", adopt)
    monkeypatch.setattr(dl, "_transaction", transaction)

    await runner._adopt_owed_reply_spool()
    (adoption,) = runner._background_tasks  # the boot's pass was refused; no retry worker exists yet
    assert not getattr(runner, "_flood_redelivery_tasks", None)
    await asyncio.wait_for(a_bot.delivered.wait(), _GUARD_SECONDS)  # B is still refused here
    assert _received(a_bot) == [("CA", "owed reply-A")] and b_bot.sent == []
    await asyncio.wait_for(adoption, _GUARD_SECONDS)
    await _until_retry_workers_exit(runner)

    assert dl.spooled_replies() == [] and dl.pending_retries() == []
    assert _received(a_bot) == [("CA", "owed reply-A")]
    assert _received(b_bot) == [("CB", "owed reply-B")]


@pytest.mark.asyncio
async def test_one_unreadable_ledger_read_does_not_retire_the_only_retry_worker(monkeypatch, retries_due_at_once):
    """G4-STARTUP-03. The only retry worker for an owed reply hits one transient SELECT failure
    (``pending_retries``) and the store is readable again afterwards. The worker backs off and reads
    again inside its own loop, and the reply reaches the chat with no reconnect, new reply or restart."""
    adapter = Transport()
    runner = _runner({Platform.SLACK: adapter})
    _real_retry_worker(runner)
    runner._RETRY_READ_BACKOFF_SECONDS = (0.001, 0.001)
    dl.record_obligation(obligation_id="owed-A", session_key="", platform="slack", chat_id="C1",
                         thread_id=None, content="owed A", state="failed", last_error="ReadTimeout")
    real_pending, reads = dl.pending_retries, []

    def flaky_pending(now=None):
        reads.append(1)
        if len(reads) == 1:
            raise sqlite3.OperationalError("database is locked")
        return real_pending(now)
    monkeypatch.setattr(dl, "pending_retries", flaky_pending)

    runner._schedule_flood_redelivery("slack", profile="default")
    await _until_retry_workers_exit(runner)

    assert len(reads) >= 2
    assert _received(adapter) == [("C1", "owed A")], "one read error retired the only retry worker"
    assert real_pending() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("first_read_fails", [False, True], ids=["ledger-readable", "first-arming-read-fails"])
async def test_an_unreadable_first_arming_read_does_not_strand_a_refused_boot_reply(
        monkeypatch, retries_due_at_once, first_read_fails):
    """G4-STARTUP-05. The boot claims reply A of a dead process (claiming makes this process its only
    owner), and the platform refuses A's recovered send. No retry worker exists for A's bot yet, and the
    first owed-rows read (``pending_retries``), the one that arms the retry workers after the boot sends,
    fails once; the store is readable again afterwards. A must still reach its chat and thread with no
    reconnect, new reply or restart, and a later reply B must still go out. The readable case is the
    positive control."""
    adapter = Transport()
    adapter.outcomes["owed reply A"] = [SendResult(success=False, error="temporary unavailable")]
    runner = _runner({Platform.SLACK: adapter})
    adapter.gateway_runner = runner
    _real_retry_worker(runner)
    dl.record_crash_left_reply(obligation_id="owed-A", session_key="", platform="slack", chat_id="chat-A",
                               thread_id="thread-A", content="owed reply A", since=time.time())
    real_pending, reads = dl.pending_retries, []

    def flaky_pending(now=None):
        reads.append(1)
        if first_read_fails and len(reads) == 1:
            raise sqlite3.OperationalError("database is locked")
        return real_pending(now)
    monkeypatch.setattr(dl, "pending_retries", flaky_pending)

    # The boot helper's claim, then its sends (_await_startup_boot_sends), then the retry workers.
    assert await runner._redeliver_claimed_obligations(await runner._claim_pending_obligations()) == 0
    await _until_retry_workers_exit(runner)

    assert _received(adapter) == [("chat-A", "owed reply A")], "the refused boot reply was stranded"
    assert len(adapter.attempted) == 2  # refused once, then resent
    assert len(reads) >= 2 if first_read_fails else reads  # the failing read did happen
    assert adapter.sent[0][2] == {"thread_id": "thread-A"}
    assert real_pending() == []
    with dl._connect() as conn:
        assert conn.execute("SELECT state FROM delivery_obligations").fetchall() == [("delivered",)]

    await _turn(adapter, "m-B", "later reply B")
    assert _received(adapter) == sorted([("chat-A", "owed reply A"), ("C1", "later reply B")])


class _RequesterHangsAdapter(RestartTestAdapter):
    """The restart-notification chat's send never returns; every other chat is delivered."""

    def __init__(self):
        super().__init__()
        self.release = asyncio.Event()
        self.owed_delivered = asyncio.Event()

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        if chat_id == "requester":
            self.sent_calls.append((chat_id, content, metadata))
            await self.release.wait()
            return SendResult(success=True, message_id="restart")
        result = await super().send(chat_id, content, reply_to=reply_to, metadata=metadata)
        self.owed_delivered.set()
        return result


@pytest.mark.asyncio
async def test_a_hung_restart_notification_does_not_hold_back_claimed_owed_replies(tmp_path, monkeypatch):
    """G4-STARTUP-04. The boot claims an owed reply of a dead process (claiming makes this process its
    only owner), and the /restart notification's send never returns. The claimed reply still reaches its
    chat while the notification hangs, and the notification is still attempted."""
    monkeypatch.setenv("HERMES_STARTUP_RESTORE_DRAIN_TIMEOUT", "0.05")
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    (tmp_path / ".restart_notify.json").write_text(json.dumps({"platform": "telegram", "chat_id": "requester"}))
    adapter = _RequesterHangsAdapter()
    runner, _ = make_restart_runner(adapter)
    dl.record_crash_left_reply(obligation_id="owed-B", session_key="", platform="telegram", chat_id="owed-chat",
                               thread_id=None, content="owed reply B", since=time.time())

    await runner._await_startup_boot_sends(planned_restart_notification_pending=False)
    await asyncio.wait_for(adapter.owed_delivered.wait(), _GUARD_SECONDS)

    assert [chat for chat, _content, _meta in adapter.sent_calls] == ["requester", "owed-chat"]
    assert adapter.sent[-1].endswith("owed reply B")
    assert not adapter.release.is_set()  # delivered while the notification still hangs
    adapter.release.set()
    leftover = [t for t in list(runner._background_tasks) if not t.done()]
    if leftover:
        await asyncio.wait_for(asyncio.gather(*leftover), _GUARD_SECONDS)
    with dl._connect() as conn:
        assert conn.execute("SELECT state FROM delivery_obligations").fetchall() == [("delivered",)]


@pytest.mark.asyncio
async def test_a_failing_restart_notification_still_lets_claimed_owed_replies_finish(tmp_path, monkeypatch):
    """G4-STARTUP-04, failure rather than hang: the restart notification raises while the claimed owed
    reply is being redelivered. The reply still reaches its chat and settles, and the unbounded boot path
    still surfaces the notification's failure once both are done."""
    monkeypatch.setenv("HERMES_STARTUP_RESTORE_DRAIN_TIMEOUT", "0")
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    adapter = RestartTestAdapter()
    runner, _ = make_restart_runner(adapter)
    dl.record_crash_left_reply(obligation_id="owed-C", session_key="", platform="telegram", chat_id="owed-chat",
                               thread_id=None, content="owed reply C", since=time.time())

    async def notification_fails():
        raise RuntimeError("restart notification failed")
    runner._send_restart_notification = notification_fails

    with pytest.raises(RuntimeError, match="restart notification failed"):
        await runner._await_startup_boot_sends(planned_restart_notification_pending=False)

    assert [chat for chat, _content, _meta in adapter.sent_calls] == ["owed-chat"]
    assert adapter.sent[-1].endswith("owed reply C")
    with dl._connect() as conn:
        assert conn.execute("SELECT state FROM delivery_obligations").fetchall() == [("delivered",)]


# Both-store refusal window (owner 8807): the platform refused a send and neither the ledger nor the spool
# took the refusal at first. The background record keeps retrying both stores; whichever accepts first
# makes the ORIGINAL deadline durable. Only while both stay unwritable does it live in this process alone.


def _spool_refusing_first(monkeypatch, refusals):
    """``spool_owed_reply`` refuses its first ``refusals`` calls (None: every call), then writes for real.
    Returns (calls, a threading.Event set once a call wrote, one set once three calls were made)."""
    real_spool, calls, written, thrice = dl.spool_owed_reply, [], threading.Event(), threading.Event()

    def spool(**kwargs):
        calls.append(kwargs)
        if len(calls) >= 3:
            thrice.set()
        if refusals is None or len(calls) <= refusals:
            raise OSError(28, "No space left on device")
        real_spool(**kwargs)
        written.set()
    monkeypatch.setattr(dl, "spool_owed_reply", spool)
    return calls, written, thrice


@pytest.mark.asyncio
async def test_a_refusal_both_stores_refused_is_spooled_with_its_original_time_once_the_spool_accepts(monkeypatch):
    """Both stores refuse the live send's refusal at first; then the spool alone accepts writes (the ledger
    keeps refusing). The background record spools the exact row with the ORIGINAL ``refused_at``. A
    modelled restart adopts it with ``not_before = refused_at + 900`` and does not resend it early."""
    adapter = _new_process()
    adapter.refusals["C1"] = SendResult(success=False, error=FLOOD, retry_after=900)
    monkeypatch.setattr(dl, "mark_failed", _refuse_writes)
    monkeypatch.setattr(dl, "record_refusal", _refuse_writes)  # the ledger refuses throughout
    calls, written, _ = _spool_refusing_first(monkeypatch, 1)
    before = time.time()
    await _refused_turn(adapter, "mA", "owed answer A", "C1")
    after = time.time()
    a = _oid("owed answer A")
    assert await asyncio.to_thread(written.wait, _GUARD_SECONDS)

    refused_at = calls[0]["refused_at"]
    assert before <= refused_at <= after and all(call["refused_at"] == refused_at for call in calls)
    [spooled] = dl.spooled_replies()
    assert ((spooled["obligation_id"], spooled["chat_id"], spooled["content"], spooled["last_error"],
             spooled["refused_at"]) == (a, "C1", "owed answer A", FLOOD, refused_at))

    _model_owner_death(adapter)
    booted = _new_process()
    claimed = await booted.gateway_runner._claim_pending_obligations()  # the real boot: adopt, then claim
    assert [(row["obligation_id"], row.get("adopted")) for row in claimed] == [(a, True)]
    await booted.gateway_runner._redeliver_claimed_obligations(claimed)
    assert booted.attempted == []  # held for the platform's wait, not resent at boot
    assert dl.spooled_replies() == []
    assert dl.pending_retries() == [{"platform": "slack", "profile": "default", "not_before": refused_at + 900}]
    assert dl.sweep_failed_for_runtime("slack", now=after + dl.STRANDED_ATTEMPT_SECONDS + 10) == []
    assert dl.sweep_failed_for_runtime("slack", now=refused_at + 899) == []
    assert [row["obligation_id"] for row in dl.sweep_failed_for_runtime("slack", now=refused_at + 901)] == [a]


@pytest.mark.asyncio
async def test_a_refusal_both_stores_keep_refusing_stays_process_only_and_is_resent_after_a_restart(monkeypatch):
    """Both stores keep refusing a recovered send's refusal: the background record keeps retrying the spool
    too, the deadline stays in this process only (the documented boundary: no third store), later reply B
    still goes out, and a restart in that window resends A at once (the wait is lost, never the reply)."""
    adapter = _new_process()
    runner = adapter.gateway_runner
    runner._REFUSAL_RECORD_BACKOFF_SECONDS = (0.001, 0.001)
    claimed = await _recovered_rows(runner, "C1", "C2")
    adapter.refusals["C1"] = SendResult(success=False, error=FLOOD, retry_after=900)
    monkeypatch.setattr(dl, "mark_failed", _refuse_writes)
    monkeypatch.setattr(dl, "record_refusal", _refuse_writes)
    calls, written, thrice = _spool_refusing_first(monkeypatch, None)

    assert await runner._redeliver_claimed_obligations(claimed) == 1
    assert await asyncio.to_thread(thrice.wait, _GUARD_SECONDS)  # the spool is retried, not tried once
    assert not written.is_set() and dl.spooled_replies() == []
    assert len({call["refused_at"] for call in calls}) == 1
    assert [(chat, content) for chat, content, _meta in adapter.sent] == [("C2", dl.RECOVERED_MARKER + "original B")]
    assert dl.sweep_failed_for_runtime("slack", now=time.time() + dl.STRANDED_ATTEMPT_SECONDS + 10) == []

    for task in list(getattr(runner, "_refusal_record_tasks", ())):
        task.cancel()  # the process dies with both stores still refusing
    _model_owner_death(adapter)
    booted = _new_process()
    reclaimed = await booted.gateway_runner._claim_pending_obligations()
    assert [(row["obligation_id"], bool(row.get("adopted"))) for row in reclaimed] == [("A", False)]
    assert await booted.gateway_runner._redeliver_claimed_obligations(reclaimed) == 1
    assert booted.sent[-1][0] == "C1" and booted.sent[-1][1].endswith("original A")


def test_a_late_spooled_refusal_never_overwrites_a_later_claim_at_adoption():
    """The spool may be written late (after a retry). If the row was claimed again since the refusal, boot
    adoption leaves that later 'attempting' claim as it is and only drops the file."""
    dl.record_obligation(obligation_id="A", session_key="", platform="slack", chat_id="C1", thread_id=None,
                         content="owed A", state="attempting")
    refused_at = time.time() - 5
    dl.spool_owed_reply(obligation_id="A", session_key="", platform="slack", chat_id="C1", thread_id=None,
                        content="owed A", last_error=FLOOD, refused_at=refused_at)
    dl.mark_attempting("A")  # a later claim, stamped after the refusal
    with dl._connect() as conn:
        [later] = conn.execute("SELECT state, updated_at FROM delivery_obligations").fetchall()
    assert later[1] > refused_at

    dl.adopt_spooled_replies()

    with dl._connect() as conn:
        assert conn.execute("SELECT state, updated_at FROM delivery_obligations").fetchall() == [later]
    assert dl.spooled_replies() == []
