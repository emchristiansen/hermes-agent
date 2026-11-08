"""G4-STARTUP-06 (t_034a540c, r7 review): an unreadable owed-reply spool file is not an empty spool.

Eric's controlling instruction (ERIC-AT-LEAST-ONCE-VERBATIM.md): every message is delivered at least once;
duplicates are accepted; uncertainty about one message must never strand the others, and an uncertain
message stays retryable.

Reply A exists only in its durable spool file, reply B in the ledger. When A's file cannot be read at boot,
the boot's adoption keeps A owed: a background adoption retry of this process (capped backoff) adopts A
once the file reads again, and the real retry worker delivers it to its exact bot, chat and thread, while
B goes out at boot. Each case runs the real boot sends (``_await_startup_boot_sends``), spool adoption,
ledger and retry worker; only the transport is fake, and the file read fails where a case says so.

G4-STARTUP-07 (r9 review): when the unreadable file is a refusal of A's send and A's original 'attempting'
row is in the ledger, the boot withholds that one row until the file reads, so the refusal's own deadline
governs; later replies go out meanwhile.
"""
import asyncio
import os
import threading
import time
from pathlib import Path

import pytest

from gateway import delivery_ledger as dl
from gateway.config import Platform
from gateway.platforms.base import SendResult
from tests.gateway.test_delivery_ledger_at_least_once import (  # _fresh_db: autouse
    Transport, _fresh_db, _rows, _runner)
from tests.gateway.test_delivery_refusal_persistence import (
    _model_owner_death, _new_process, _recovered_rows, _refuse_writes)
from tests.gateway.test_startup_spool_recovery import _GUARD_SECONDS, _real_retry_worker, _until_retry_workers_exit

pytest_plugins = ("tests.gateway.test_startup_spool_recovery",)  # the ``retries_due_at_once`` fixture

FLOOD = "flood_control:900"


class _ReadFault:
    """``Path.read_text`` of the named spool files raises while ``active``; every other read is real."""

    def __init__(self, monkeypatch, *obligation_ids):
        self.paths = {dl._spool_dir() / f"{oid}.json" for oid in obligation_ids}
        self.active, self.refused = True, 0
        real_read = Path.read_text

        def read_text(path, *args, **kwargs):
            if self.active and path in self.paths:
                self.refused += 1
                raise PermissionError(13, "synthetic spool read fault", str(path))
            return real_read(path, *args, **kwargs)
        monkeypatch.setattr(Path, "read_text", read_text)


class _TimedTransport(Transport):
    def __init__(self, profile):
        super().__init__(profile)
        self.sent_at = []

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.sent_at.append(time.time())
        return await super().send(chat_id, content, reply_to=reply_to, metadata=metadata)


def _booted_runner(monkeypatch, *profiles):
    bots = {profile: _TimedTransport(profile) for profile in profiles}
    runner = _runner({}, {profile: {Platform.SLACK: bot} for profile, bot in bots.items()})
    _real_retry_worker(runner)
    runner._SPOOL_ADOPT_BACKOFF_SECONDS = (0.001, 0.001)

    async def no_notifications():
        pass
    runner._send_restart_notification = no_notifications
    monkeypatch.setenv("HERMES_STARTUP_RESTORE_DRAIN_TIMEOUT", "0")  # boot sends run to their end inline
    return runner, bots


async def _boot(runner):
    await runner._await_startup_boot_sends(planned_restart_notification_pending=False)


def _spool(oid, chat, *, profile="profile-A", **extra):
    dl.spool_owed_reply(obligation_id=oid, session_key="", platform="slack", chat_id=chat,
                        thread_id=f"{chat}-thread", content=f"owed {oid}", adapter_profile=profile, **extra)


def _ledger(oid, chat, profile="profile-A"):
    dl.record_crash_left_reply(obligation_id=oid, session_key="", platform="slack", chat_id=chat,
                               thread_id=f"{chat}-thread", content=f"owed {oid}", adapter_profile=profile, since=0)


def _received(bot):
    """(chat, reply text without any recovery prefix, metadata) for every send the platform accepted."""
    return [(chat, content.split("\n\n", 1)[-1], meta) for chat, content, meta in bot.sent]


def _unfinished(runner):
    return [task for task in runner._background_tasks if not task.done()]


def _adoption_retries(runner):
    """Unfinished background tasks other than the retry workers: the spool adoption retry."""
    workers = set((getattr(runner, "_flood_redelivery_tasks", None) or {}).values())
    return [task for task in _unfinished(runner) if task not in workers]


@pytest.mark.asyncio
async def test_a_transiently_unreadable_spool_file_is_delivered_once_it_reads_again(monkeypatch, retries_due_at_once):
    """The repro: A's spool file read fails at boot, then reads work again. B goes out at boot while A is
    unreadable; A then reaches profile-A's bot, chat and thread through this process's own adoption retry
    and retry worker, with no reconnect, later reply, restart or manual adoption. Nothing is left owed."""
    runner, bots = _booted_runner(monkeypatch, "profile-A", "profile-B")
    _spool("A", "A-chat")
    _ledger("B", "B-chat")
    fault = _ReadFault(monkeypatch, "A")

    await _boot(runner)
    assert _received(bots["profile-A"]) == [("B-chat", "owed B", {"thread_id": "B-chat-thread"})]
    assert fault.refused >= 1 and (dl._spool_dir() / "A.json").exists()  # A kept, not taken for empty
    assert _unfinished(runner) == _adoption_retries(runner)
    (adoption,) = _adoption_retries(runner)  # A's continuation; no new trigger is ever given

    fault.active = False  # the file reads again; that by itself raises no event
    await asyncio.wait_for(adoption, _GUARD_SECONDS)
    await _until_retry_workers_exit(runner)

    assert _received(bots["profile-A"]) == [("B-chat", "owed B", {"thread_id": "B-chat-thread"}),
                                            ("A-chat", "owed A", {"thread_id": "A-chat-thread"})]
    assert bots["profile-B"].sent == []
    assert dl.spooled_replies() == [] and dl.pending_retries() == []


@pytest.mark.asyncio
async def test_a_spooled_refusal_keeps_its_original_deadline_across_the_read_fault(monkeypatch, retries_due_at_once):
    """A is a spooled platform refusal (flood, 900s, refused at ``refused_at``) and its file read fails at
    boot. Once adopted after the fault, its row carries the refusal's own time and its retry is armed for
    ``refused_at + 900``, not for the adoption time and not at once; it is sent only after that deadline."""
    runner, bots = _booted_runner(monkeypatch, "profile-A")
    refused_at = time.time() - 900 + 0.3  # the platform's wait ends shortly
    _spool("A", "A-chat", last_error=FLOOD, refused_at=refused_at)
    _ledger("B", "B-chat")
    fault = _ReadFault(monkeypatch, "A")
    armed = []
    schedule = runner._schedule_flood_redelivery

    def arm(platform, profile=None):
        with dl._connect() as conn:
            row = conn.execute("SELECT state, updated_at, last_error FROM delivery_obligations "
                               "WHERE obligation_id='A'").fetchone()
        armed.append((row, dl.pending_retries(), [c.split("\n\n", 1)[-1] for c in bots["profile-A"].attempted]))
        schedule(platform, profile=profile)
    runner._schedule_flood_redelivery = arm

    await _boot(runner)
    assert _received(bots["profile-A"]) == [("B-chat", "owed B", {"thread_id": "B-chat-thread"})]
    (adoption,) = _adoption_retries(runner)
    fault.active = False
    await asyncio.wait_for(adoption, _GUARD_SECONDS)
    await _until_retry_workers_exit(runner)

    (row, waiting, attempted_then) = armed[0]  # A's retry, armed by the adoption after the fault
    assert row == ("failed", refused_at, FLOOD)  # the original refusal time, never the adoption's
    assert waiting == [{"platform": "slack", "profile": "profile-A", "not_before": refused_at + 900}]
    assert attempted_then == ["owed B"]  # A not resent at adoption
    (_b_at, a_at) = bots["profile-A"].sent_at
    assert a_at >= refused_at + 900  # no early refusal retry
    assert bots["profile-A"].sent[-1] == ("A-chat", dl.FLOOD_MARKER + "owed A", {"thread_id": "A-chat-thread"})
    assert dl.spooled_replies() == [] and dl.pending_retries() == []


@pytest.mark.asyncio
async def test_a_permanently_unreadable_spool_file_stays_retried_and_never_holds_back_later_replies(
        monkeypatch, retries_due_at_once):
    """X's spool file never reads in this process. Ledgered B and readable spooled C still go out; X is
    retried with capped backoff for as long as this process owns it, never taken for an empty spool and
    never deleted or rewritten. When this owner ends (its background task is cancelled, as at shutdown),
    the successor's boot adopts X once the file reads, and delivers it to X's exact recipient."""
    runner, bots = _booted_runner(monkeypatch, "profile-A")
    _spool("X", "X-chat")
    _spool("C", "C-chat")
    _ledger("B", "B-chat")
    x_file = dl._spool_dir() / "X.json"
    x_bytes = x_file.read_bytes()
    fault = _ReadFault(monkeypatch, "X")
    real_adopt, attempts, retried = dl.adopt_spooled_replies, [], threading.Event()

    def counting_adopt():
        attempts.append(1)
        if len(attempts) >= 5:
            retried.set()
        return real_adopt()
    monkeypatch.setattr(dl, "adopt_spooled_replies", counting_adopt)

    await _boot(runner)
    (adoption,) = _adoption_retries(runner)
    await _until_retry_workers_exit(runner)  # C's retry worker, armed by the boot's partial adoption
    assert await asyncio.to_thread(retried.wait, _GUARD_SECONDS)  # X retried again and again meanwhile

    assert sorted(_received(bots["profile-A"])) == [("B-chat", "owed B", {"thread_id": "B-chat-thread"}),
                                                    ("C-chat", "owed C", {"thread_id": "C-chat-thread"})]
    assert not adoption.done()  # still retrying X: an unreadable file is never an empty spool
    assert [r["obligation_id"] for r in dl.spooled_replies()] == []  # X unreadable, C adopted
    assert x_file.read_bytes() == x_bytes  # kept as it was: never deleted or rewritten
    assert dl.pending_retries() == []

    adoption.cancel()  # this owner ends
    with pytest.raises(asyncio.CancelledError):
        await adoption
    assert x_file.read_bytes() == x_bytes

    successor, successor_bots = _booted_runner(monkeypatch, "profile-A")
    fault.active = False  # readable for the successor
    await _boot(successor)
    await _until_retry_workers_exit(successor)
    assert _received(successor_bots["profile-A"]) == [("X-chat", "owed X", {"thread_id": "X-chat-thread"})]
    assert _unfinished(successor) == []
    assert not x_file.exists() and dl.pending_retries() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("spool_dir", ["absent", "empty"])
async def test_a_genuinely_empty_spool_leaves_no_adoption_retry_running(monkeypatch, retries_due_at_once, spool_dir):
    """Control: with no spooled reply (no spool directory, or an empty one) the boot's adoption finds the
    spool empty and leaves no background retry or worker behind; B goes out at boot."""
    runner, bots = _booted_runner(monkeypatch, "profile-A")
    if spool_dir == "empty":
        dl._spool_dir().mkdir(parents=True)
    _ledger("B", "B-chat")

    await _boot(runner)

    assert _received(bots["profile-A"]) == [("B-chat", "owed B", {"thread_id": "B-chat-thread"})]
    assert _unfinished(runner) == [] and not getattr(runner, "_flood_redelivery_tasks", None)
    assert dl.pending_retries() == []


# G4-STARTUP-07 (r9 review): A's spooled refusal belongs to A's original 'attempting' ledger row. A real flood
# refusal whose wait passes inside the test, so its deadline can be shown honoured, not merely awaited.
WAIT, WAIT_SECONDS = "flood_control:1", 1.0


async def _refused_recovered_send_then_owner_death():
    """The real recovered-send producer: dead-owner rows A (chat C1) and B (chat C2) are claimed at boot, the
    platform refuses A's send (``WAIT``) and the ledger refuses both its outcome and the retried record, so
    the refusal is only in A's spool file while A's row stays 'attempting'. Then that process dies. Returns
    A's spooled row."""
    original = _new_process()
    runner = original.gateway_runner
    claimed = await _recovered_rows(runner, "C1", "C2")
    original.refusals["C1"] = SendResult(success=False, error=WAIT, retry_after=WAIT_SECONDS)
    with pytest.MonkeyPatch.context() as refused:
        refused.setattr(dl, "mark_failed", _refuse_writes)
        refused.setattr(dl, "record_refusal", _refuse_writes)
        assert await runner._redeliver_claimed_obligations(claimed) == 1  # B
        [spooled] = dl.spooled_replies()
        recording = list(getattr(runner, "_refusal_record_tasks", ()))
        for task in recording:
            task.cancel()  # the dead process's background record dies with it
        await asyncio.gather(*recording, return_exceptions=True)
    _model_owner_death(original)
    assert (spooled["obligation_id"], spooled["last_error"]) == ("A", WAIT)
    assert _rows()["A"]["state"] == "attempting"
    return spooled


def _booting_process(monkeypatch):
    """A new process over the same stores; the times of its accepted sends are kept in ``sent_at``."""
    process = _new_process()
    runner = process.gateway_runner
    _real_retry_worker(runner)
    runner._SPOOL_ADOPT_BACKOFF_SECONDS = (0.001, 0.001)

    async def no_notifications():
        pass
    runner._send_restart_notification = no_notifications
    monkeypatch.setenv("HERMES_STARTUP_RESTORE_DRAIN_TIMEOUT", "0")
    process.sent_at, send = [], process.send

    async def timed_send(chat_id, content, reply_to=None, metadata=None):
        result = await send(chat_id, content, reply_to=reply_to, metadata=metadata)
        process.sent_at.append((chat_id, time.time()))
        return result
    process.send = timed_send
    return process, runner


@pytest.mark.asyncio
@pytest.mark.parametrize("recovery", ["read-again-in-this-process", "read-at-next-boot"])
async def test_an_unreadable_refusal_spool_withholds_only_its_own_row_until_the_file_reads_again(
        monkeypatch, retries_due_at_once, recovery):
    """A's refusal is durable only in its spool file, and that file cannot be read at the next boot, while
    A's original 'attempting' row is in the ledger. The boot must not claim and send that row (it would
    bypass the refusal's deadline): A stays owed, its file kept, and no guessed deadline ever releases it
    while the file stays unreadable. Later reply B2 goes out at boot meanwhile. Once the file reads again (in
    this process's adoption retry, or at the next boot) the refusal is adopted with its original time, and A
    reaches C1 in its original thread only after ``refused_at + WAIT``."""
    spooled = await _refused_recovered_send_then_owner_death()
    deadline = spooled["refused_at"] + WAIT_SECONDS
    dl.record_crash_left_reply(obligation_id="B2", session_key="", platform="slack", chat_id="B2-chat",
                               thread_id="B2-thread", content="later B2", since=0)
    fault = _ReadFault(monkeypatch, "A")
    booted, runner = _booting_process(monkeypatch)

    await _boot(runner)
    assert [(chat, text.split("\n\n", 1)[-1], meta) for chat, text, meta in booted.sent] == [
        ("B2-chat", "later B2", {"thread_id": "B2-thread"})]
    assert len(booted.attempted) == 1  # A was never handed to the transport
    assert fault.refused >= 1 and (dl._spool_dir() / "A.json").exists() and _rows()["A"]["state"] == "attempting"
    far = deadline + 10 ** 6  # no bound, however late, stands in for the unreadable deadline
    assert dl.sweep_failed_for_runtime("slack", now=far) == [] and dl.pending_retries(now=far) == []
    (adoption,) = _adoption_retries(runner)  # still retrying A's file

    if recovery == "read-again-in-this-process":
        sender = booted
        fault.active = False
        await asyncio.wait_for(adoption, _GUARD_SECONDS)
        await _until_retry_workers_exit(runner)
    else:
        adoption.cancel()  # this owner ends with A's file still unreadable
        await asyncio.gather(adoption, return_exceptions=True)
        _model_owner_death(booted)
        sender, successor = _booting_process(monkeypatch)
        fault.active = False
        await _boot(successor)
        await _until_retry_workers_exit(successor)
        assert _unfinished(successor) == []

    assert [send for send in sender.sent if send[0] == "C1"] == [
        ("C1", dl.FLOOD_MARKER + "original A", {"thread_id": "original-thread"})]
    [(_chat, a_at)] = [send for send in sender.sent_at if send[0] == "C1"]
    assert a_at >= deadline  # the original refusal's deadline, honoured
    assert _rows()["A"]["state"] == "delivered" and dl.spooled_replies() == [] and dl.pending_retries() == []
    assert not (dl._spool_dir() / "A.json").exists()


# Owner 9128 follow-up: a spool DIRECTORY that cannot be listed is no empty spool. ``Path.glob`` returns
# nothing for a directory without read permission, so A's file -- the only record of its refusal -- was
# invisible: A's 'attempting' row was claimed and sent before its deadline, with no adoption retry.
needs_permissions = pytest.mark.skipif(os.geteuid() == 0, reason="root reads any directory")


@needs_permissions
@pytest.mark.asyncio
@pytest.mark.parametrize("recovery", ["listing-returns-in-this-process", "listing-returns-at-next-boot"])
async def test_an_unlistable_spool_directory_withholds_the_refused_row_until_it_lists_again(
        monkeypatch, retries_due_at_once, recovery):
    """A real fault: the spool directory loses read permission (0o300) before the next boot. A's row is
    withheld (its own file is still found by path) and B2 goes out; the listing failure is retried like an
    unreadable file. Once the directory lists again, A reaches C1 once, after its original deadline."""
    spooled = await _refused_recovered_send_then_owner_death()
    deadline = spooled["refused_at"] + WAIT_SECONDS
    dl.record_crash_left_reply(obligation_id="B2", session_key="", platform="slack", chat_id="B2-chat",
                               thread_id="B2-thread", content="later B2", since=0)
    spool = dl._spool_dir()
    spool.chmod(0o300)
    try:
        booted, runner = _booting_process(monkeypatch)
        await _boot(runner)
        assert [(chat, text.split("\n\n", 1)[-1]) for chat, text, _meta in booted.sent] == [("B2-chat", "later B2")]
        assert _rows()["A"]["state"] == "attempting"
        assert dl.sweep_failed_for_runtime("slack", now=deadline + 10 ** 6) == []
        (adoption,) = _adoption_retries(runner)  # the listing failure, retried like an unreadable file
        if recovery == "listing-returns-in-this-process":
            sender = booted
            spool.chmod(0o700)
            await asyncio.wait_for(adoption, _GUARD_SECONDS)
            await _until_retry_workers_exit(runner)
        else:
            adoption.cancel()
            await asyncio.gather(adoption, return_exceptions=True)
            _model_owner_death(booted)
            spool.chmod(0o700)
            sender, successor = _booting_process(monkeypatch)
            await _boot(successor)
            await _until_retry_workers_exit(successor)
    finally:
        spool.chmod(0o700)
    [(_chat, a_at)] = [send for send in sender.sent_at if send[0] == "C1"]
    assert a_at >= deadline
    assert _rows()["A"]["state"] == "delivered" and not (spool / "A.json").exists()


@needs_permissions
def test_a_spool_that_cannot_even_be_searched_withholds_every_row_it_cannot_rule_out():
    """Mode 0o000: neither listing nor a lookup by path works, so no row's file can be ruled out and each
    is withheld; a row whose file is known absent once the directory is searchable again is not."""
    spool_dir = dl._spool_dir()
    spool_dir.mkdir(parents=True, exist_ok=True)
    (spool_dir / "A.json").write_text("{}", encoding="utf-8")
    spool_dir.chmod(0o000)
    try:
        kept = dl._kept_spool_ids()
        assert "A" in kept and "B" in kept
        replies, unreadable = dl._read_spool()
        assert replies == [] and len(unreadable) == 1  # never taken for an empty spool
    finally:
        spool_dir.chmod(0o700)
    spool_dir.chmod(0o300)
    try:
        kept = dl._kept_spool_ids()
        assert "A" in kept and "B" not in kept
    finally:
        spool_dir.chmod(0o700)


@pytest.mark.asyncio
async def test_one_failed_spool_directory_listing_keeps_the_spooled_reply_owed(monkeypatch, retries_due_at_once):
    """G4-STARTUP-08 (r9 review): one listing of the spool directory fails (a single ``os.scandir`` error,
    not a permission that stays). That is not an empty spool: B goes out at boot, and A, in its spool file
    only, reaches its exact chat and thread through this process's own adoption retry, with no new trigger.
    Nothing is left owed."""
    runner, bots = _booted_runner(monkeypatch, "profile-A")
    _spool("A", "A-chat")
    _ledger("B", "B-chat")
    spool, real_scandir, faults = dl._spool_dir(), os.scandir, []

    def scandir(path):
        if Path(path) == spool and not faults:
            faults.append(path)
            raise PermissionError(13, "one synthetic spool listing failure", str(path))
        return real_scandir(path)
    monkeypatch.setattr(os, "scandir", scandir)

    await _boot(runner)
    await asyncio.wait_for(asyncio.gather(*_adoption_retries(runner)), _GUARD_SECONDS)
    await _until_retry_workers_exit(runner)

    assert faults, "the spool listing was never attempted"
    assert sorted(_received(bots["profile-A"])) == [("A-chat", "owed A", {"thread_id": "A-chat-thread"}),
                                                    ("B-chat", "owed B", {"thread_id": "B-chat-thread"})]
    assert dl.spooled_replies() == [] and dl.pending_retries() == []
