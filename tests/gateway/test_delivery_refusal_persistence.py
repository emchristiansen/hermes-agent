"""G4-REFUSAL-01 (t_034a540c; independent assessment t_e3ab5345/run8484): a platform refusal whose
``failed`` outcome the ledger could not record keeps its own deadline.

Eric's controlling instruction (ERIC-AT-LEAST-ONCE-VERBATIM.md): every message is delivered at least once;
duplicates are accepted; uncertainty about one message must never strand the others, and an uncertain
message stays retryable.

The reply goes through the normal ``_process_message_background`` -> ``send_final_ledgered`` ->
``_send_with_retry`` path. The send's result is a real refusal (a flood wait, or a dead chat), and the
outcome write (``mark_failed``) fails. The row stays 'attempting', but the refusal is known: the runtime
sweep and the redelivery timer must not treat it as an unknown outcome due after the 120-second stranded
grace. A flood-refused reply is resent once the platform's wait has passed; an unrelated reply still goes
out meanwhile. Only the transport is fake, and it refuses the WHOLE chat, so no reformatted fallback send
can pass a case by accident.
"""
import asyncio
import sqlite3
import time
from unittest.mock import AsyncMock

import pytest

from gateway import delivery_ledger as dl
from gateway.config import Platform
from gateway.platforms.base import SendResult
from tests.gateway.test_delivery_ledger_at_least_once import (  # _fresh_db: autouse
    Transport, _event, _fresh_db, _rows, _runner)

_REAL_RECORD_REFUSAL = getattr(dl, "record_refusal", None)  # absent before G4-REFUSAL-01
FLOOD = "flood_control:900"
DEAD = "Forbidden: bot was blocked by the user"
# Each wait below is a hang guard only: the background write it waits for happens in milliseconds.
_GUARD_SECONDS = 30


class _RefusingChats(Transport):
    """Every send to a chat in ``refusals`` returns that chat's refusal, whatever the content (the
    plain-text fallback too); every other chat is delivered."""

    def __init__(self):
        super().__init__()
        self.refusals = {}

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        refusal = self.refusals.get(chat_id)
        if refusal is not None:
            self.attempted.append(content)
            return refusal
        return await super().send(chat_id, content, reply_to=reply_to, metadata=metadata)


async def _turn(adapter, message_id, answer, chat_id):
    session_key = f"agent:main:slack:channel:{chat_id}"
    adapter._message_handler = AsyncMock(return_value=answer)
    adapter._active_sessions[session_key] = asyncio.Event()
    await adapter._process_message_background(_event(message_id, chat_id=chat_id), session_key)


def _refuse_writes(*args, **kwargs):
    raise sqlite3.OperationalError("synthetic failed outcome write")


def _oid(answer):
    return next(oid for oid, row in _rows().items() if row["content"] == answer)


async def _background_settled(adapter):
    tasks = [t for t in list(adapter._background_tasks) if not t.done()]
    if tasks:
        await asyncio.wait_for(asyncio.gather(*tasks), _GUARD_SECONDS)


@pytest.fixture
def adapter():
    adapter = _RefusingChats()
    adapter.gateway_runner = _runner({Platform.SLACK: adapter})
    yield adapter
    for task in [*adapter._background_tasks, *getattr(adapter.gateway_runner, "_refusal_record_tasks", ())]:
        task.cancel()


@pytest.mark.asyncio
async def test_a_flood_refusal_the_ledger_cannot_record_keeps_its_wait_and_is_resent_after_it(
        adapter, monkeypatch):
    adapter.refusals["C1"] = SendResult(success=False, error=FLOOD, retry_after=900)
    monkeypatch.setattr(dl, "mark_failed", _refuse_writes)
    monkeypatch.setattr(dl, "record_refusal", _refuse_writes, raising=False)  # the store keeps refusing the outcome
    before = time.time()
    await _turn(adapter, "mA", "owed answer A", "C1")
    after = time.time()
    a = _oid("owed answer A")
    assert _rows()[a]["state"] == "attempting"  # the outcome is not recorded ...

    # ... but B, a later reply to another chat, is not held back.
    await _turn(adapter, "mB", "answer B", "C2")
    assert [(chat, content) for chat, content, _meta in adapter.sent] == [("C2", "answer B")]

    # A stays ineligible until the platform's wait has passed: not at the stranded grace ...
    assert dl.sweep_failed_for_runtime("slack", now=after + dl.STRANDED_ATTEMPT_SECONDS + 10) == []
    assert dl.sweep_failed_for_runtime("slack", now=before + 899) == []
    # ... and the redelivery timer is armed for the wait, not for the grace.
    [timer] = dl.pending_retries(now=after)
    assert timer["not_before"] >= before + 900

    # After the wait, A is claimed and resent (the platform has lifted the limit).
    claimed = dl.sweep_failed_for_runtime("slack", now=after + 901)
    assert [row["obligation_id"] for row in claimed] == [a]
    del adapter.refusals["C1"]
    assert await adapter.gateway_runner._redeliver_claimed_obligations(claimed) == 1
    assert [chat for chat, _content, _meta in adapter.sent] == ["C2", "C1"]
    assert adapter.sent[-1][1].endswith("owed answer A")
    assert _rows()[a]["state"] == "delivered"
    # The claim superseded the kept refusal: once the store accepts writes, its late record cannot
    # overwrite the newer outcome.
    assert _REAL_RECORD_REFUSAL(a) is False
    assert _rows()[a]["state"] == "delivered"


@pytest.mark.asyncio
async def test_a_kept_refusal_is_recorded_with_its_own_time_once_the_store_accepts_writes(adapter, monkeypatch):
    adapter.refusals["C1"] = SendResult(success=False, error=FLOOD, retry_after=900)
    monkeypatch.setattr(dl, "mark_failed", _refuse_writes)
    refused = []

    def store_recovers_on_third_try(obligation_id):
        refused.append(obligation_id)
        if len(refused) < 3:
            raise sqlite3.OperationalError("synthetic failed outcome write")
        return _REAL_RECORD_REFUSAL(obligation_id)
    monkeypatch.setattr(dl, "record_refusal", store_recovers_on_third_try, raising=False)
    before = time.time()
    await _turn(adapter, "mA", "owed answer A", "C1")
    after = time.time()
    await _background_settled(adapter)

    a = _oid("owed answer A")
    assert len(refused) == 3
    assert (_rows()[a]["state"], _rows()[a]["last_error"]) == ("failed", FLOOD)
    with dl._connect() as conn:
        [(stamp,)] = conn.execute("SELECT updated_at FROM delivery_obligations WHERE obligation_id=?", (a,))
    assert before <= stamp <= after  # the refusal's own time, not the later write's
    assert dl.sweep_failed_for_runtime("slack", now=before + 899) == []
    claimed = dl.sweep_failed_for_runtime("slack", now=after + 900)
    assert [(row["obligation_id"], row["marker"]) for row in claimed] == [(a, dl.FLOOD_MARKER)]


@pytest.mark.asyncio
async def test_a_dead_chat_refusal_the_ledger_cannot_record_is_left_for_the_boot_sweep(adapter, monkeypatch):
    """A whole-chat refusal is not retried at runtime (as for a recorded one); it stays owed for the boot
    sweep instead of being resent into the dead chat at the stranded grace."""
    adapter.refusals["C1"] = SendResult(success=False, error=DEAD)
    monkeypatch.setattr(dl, "mark_failed", _refuse_writes)
    monkeypatch.setattr(dl, "record_refusal", _refuse_writes, raising=False)
    await _turn(adapter, "mA", "owed answer A", "C1")
    a = _oid("owed answer A")
    assert adapter.sent == [] and adapter.attempted  # refused: nothing reached the chat

    far = time.time() + 10 ** 6
    assert dl.sweep_failed_for_runtime("slack", now=far) == []
    assert dl.pending_retries(now=far) == []
    assert _rows()[a]["state"] == "attempting"  # still owed
    with dl._connect() as conn:  # the next boot (another process) owns it
        conn.execute("UPDATE delivery_obligations SET owner_pid=999999999, owner_started_at=1")
    assert [r["obligation_id"] for r in dl.sweep_recoverable(deliverable_platforms={"slack"})] == [a]


def _model_owner_death(adapter):
    """The process that saw the refusal dies: its memory (the kept refusal, its background writes) is
    gone and its rows belong to a dead owner. A modelled restart in one test process, not a killed one."""
    for task in list(adapter._background_tasks):
        task.cancel()
    getattr(dl, "_UNRECORDED_REFUSALS", {}).clear()  # absent before G4-REFUSAL-01
    with dl._connect() as conn:
        conn.execute("UPDATE delivery_obligations SET owner_pid=999999999, owner_started_at=1")


def _new_process():
    adapter = _RefusingChats()
    adapter.gateway_runner = _runner({Platform.SLACK: adapter})
    return adapter


@pytest.mark.asyncio
async def test_a_spooled_refusal_keeps_its_original_wait_across_a_restart(adapter, monkeypatch):
    """The ledger refuses the outcome but the spool takes it: the next boot adopts the refusal with its
    original time before any claim, so the reply is held for the platform's wait (not resent at boot or at
    the stranded grace) and resent once the wait has passed."""
    adapter.refusals["C1"] = SendResult(success=False, error=FLOOD, retry_after=900)
    monkeypatch.setattr(dl, "mark_failed", _refuse_writes)
    monkeypatch.setattr(dl, "record_refusal", _refuse_writes, raising=False)
    before = time.time()
    await _turn(adapter, "mA", "owed answer A", "C1")
    after = time.time()
    a = _oid("owed answer A")
    [spooled] = dl.spooled_replies()
    assert (spooled["obligation_id"], spooled["last_error"]) == (a, FLOOD)
    assert before <= spooled["refused_at"] <= after

    _model_owner_death(adapter)
    booted = _new_process()
    claimed = await booted.gateway_runner._claim_pending_obligations()  # the real boot: adopt, then claim
    assert [(row["obligation_id"], row.get("adopted")) for row in claimed] == [(a, True)]
    await booted.gateway_runner._redeliver_claimed_obligations(claimed)
    assert booted.attempted == []  # held for the wait, not resent at boot
    await _turn(booted, "mB", "answer B", "C2")  # a later reply is not held back behind A
    assert [(chat, content) for chat, content, _meta in booted.sent] == [("C2", "answer B")]
    assert dl.spooled_replies() == []
    with dl._connect() as conn:
        [(state, error, stamp)] = conn.execute(
            "SELECT state, last_error, updated_at FROM delivery_obligations WHERE obligation_id=?", (a,))
    assert (state, error, stamp) == ("failed", FLOOD, spooled["refused_at"])  # the original absolute time

    assert dl.sweep_failed_for_runtime("slack", now=after + dl.STRANDED_ATTEMPT_SECONDS + 10) == []
    assert dl.sweep_failed_for_runtime("slack", now=before + 899) == []
    claimed = dl.sweep_failed_for_runtime("slack", now=after + 901)
    assert [(row["obligation_id"], row["marker"]) for row in claimed] == [(a, dl.FLOOD_MARKER)]
    assert await booted.gateway_runner._redeliver_claimed_obligations(claimed) == 1
    assert [content for _chat, content, _meta in booted.sent] == ["answer B", dl.FLOOD_MARKER + "owed answer A"]


@pytest.mark.asyncio
async def test_a_refusal_neither_store_records_is_reported_and_its_reply_is_still_resent_after_a_restart(
        adapter, monkeypatch, caplog):
    """Both the ledger and the spool refuse: the wait is kept in this process only, and that is reported.
    A restart in that window loses the wait, never the reply: the next boot resends it at once."""
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)  # no fallback copy either (r16 fallback spool)
    adapter.refusals["C1"] = SendResult(success=False, error=FLOOD, retry_after=900)
    monkeypatch.setattr(dl, "mark_failed", _refuse_writes)
    monkeypatch.setattr(dl, "record_refusal", _refuse_writes, raising=False)
    monkeypatch.setattr(dl, "spool_owed_reply", _refuse_writes)
    await _turn(adapter, "mA", "owed answer A", "C1")
    a = _oid("owed answer A")
    assert any("neither the ledger nor the spool recorded that" in r.getMessage() for r in caplog.records)
    assert dl.sweep_failed_for_runtime("slack", now=time.time() + dl.STRANDED_ATTEMPT_SECONDS + 10) == []

    _model_owner_death(adapter)
    booted = _new_process()
    claimed = await booted.gateway_runner._claim_pending_obligations()
    assert [(row["obligation_id"], bool(row.get("adopted"))) for row in claimed] == [(a, False)]
    assert await booted.gateway_runner._redeliver_claimed_obligations(claimed) == 1
    assert [content.endswith("owed answer A") for _chat, content, _meta in booted.sent] == [True]


async def _recovered_rows(runner, *chats):
    """Dead-owner rows A (chat C1), B (chat C2) ... claimed by the real boot claim."""
    for oid, chat in zip("AB", chats):
        dl.record_crash_left_reply(obligation_id=oid, session_key="", platform="slack", chat_id=chat,
                                   thread_id="original-thread", content="original " + oid, since=0)
    return await runner._claim_pending_obligations()


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [FLOOD, DEAD])
async def test_a_recovered_send_refusal_the_ledger_cannot_record_keeps_the_same_custody(adapter, monkeypatch, error):
    """G4-REFUSAL-02: the boot/runtime redelivery path (``_redeliver_claimed_obligations``) gets a refusal
    and its ``mark_failed`` fails. The refusal keeps the same custody as a live final send's: its own
    deadline (flood) or the boot sweep (dead chat), the spool for a restart, never the stranded grace."""
    runner = adapter.gateway_runner
    claimed = await _recovered_rows(runner, "C1", "C2")
    adapter.refusals["C1"] = SendResult(success=False, error=error, retry_after=900 if error == FLOOD else None)
    monkeypatch.setattr(dl, "mark_failed", _refuse_writes)
    monkeypatch.setattr(dl, "record_refusal", _refuse_writes, raising=False)
    before = time.time()
    assert await runner._redeliver_claimed_obligations(claimed) == 1
    after = time.time()
    assert [(chat, content) for chat, content, _meta in adapter.sent] == [("C2", dl.RECOVERED_MARKER + "original B")]
    [spooled] = dl.spooled_replies()
    assert (spooled["obligation_id"], spooled["last_error"], spooled["thread_id"]) == ("A", error, "original-thread")
    assert before <= spooled["refused_at"] <= after
    assert dl.sweep_failed_for_runtime("slack", now=after + dl.STRANDED_ATTEMPT_SECONDS + 10) == []
    if error == FLOOD:
        assert dl.sweep_failed_for_runtime("slack", now=before + 899) == []
        due = dl.sweep_failed_for_runtime("slack", now=after + 901)
        assert [row["obligation_id"] for row in due] == ["A"]
        del adapter.refusals["C1"]
        assert await runner._redeliver_claimed_obligations(due) == 1
        assert adapter.sent[-1][0] == "C1" and adapter.sent[-1][1].endswith("original A")
    else:
        assert dl.pending_retries(now=before + 10 ** 6) == []  # not hammered at runtime; owed for the boot sweep
        assert _rows()["A"]["state"] == "attempting"


@pytest.mark.asyncio
async def test_a_recovered_send_refusal_keeps_its_original_wait_across_a_restart(adapter, monkeypatch):
    """G4-REFUSAL-02 across a restart (modelled in one process): the spooled refusal of a recovered send is
    adopted at the next boot with its original time; B goes out, A only after the platform's wait."""
    runner = adapter.gateway_runner
    claimed = await _recovered_rows(runner, "C1", "C2")
    adapter.refusals["C1"] = SendResult(success=False, error=FLOOD, retry_after=900)
    monkeypatch.setattr(dl, "mark_failed", _refuse_writes)
    monkeypatch.setattr(dl, "record_refusal", _refuse_writes, raising=False)
    before = time.time()
    await runner._redeliver_claimed_obligations(claimed)
    after = time.time()
    [spooled] = dl.spooled_replies()

    for task in list(getattr(runner, "_refusal_record_tasks", ())):
        task.cancel()  # the dead process's background record dies with it
    _model_owner_death(adapter)
    booted = _new_process()
    reclaimed = await booted.gateway_runner._claim_pending_obligations()
    assert [(row["obligation_id"], row.get("adopted")) for row in reclaimed] == [("A", True)]
    await booted.gateway_runner._redeliver_claimed_obligations(reclaimed)
    assert booted.attempted == []  # held for the wait
    with dl._connect() as conn:
        [(state, stamp)] = conn.execute("SELECT state, updated_at FROM delivery_obligations WHERE obligation_id='A'")
    assert (state, stamp) == ("failed", spooled["refused_at"])
    assert dl.sweep_failed_for_runtime("slack", now=before + 899) == []
    due = dl.sweep_failed_for_runtime("slack", now=after + 901)
    assert [row["obligation_id"] for row in due] == ["A"]
    assert await booted.gateway_runner._redeliver_claimed_obligations(due) == 1
    assert [content for _chat, content, _meta in booted.sent] == [dl.FLOOD_MARKER + "original A"]
