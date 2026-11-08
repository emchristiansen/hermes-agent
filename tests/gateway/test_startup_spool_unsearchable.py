"""G4-STARTUP-09 (t_034a540c, r14 review): a spool directory that cannot even be searched withholds a
ledger-only reply, and regaining searchability must recover it with no new trigger.

Eric's controlling instruction (ERIC-AT-LEAST-ONCE-VERBATIM.md): every message is delivered at least once;
duplicates are accepted; uncertainty about one message must never strand the others, and an uncertain
message stays retryable.

Reply B is owed only in the ledger: it has no spool file. With the owed-reply spool directory at mode 0o000,
neither a listing nor a lookup by path can rule out a file holding a refusal of B's last send, so B is
withheld rather than sent early. That lookup is UNKNOWN, not ABSENT and not KEPT (``SpoolFile``): no
adoption of a file will ever arm B's timer, so B's own retry worker stays its continuation and looks again
with its read backoff. Each case restores mode 0o700 on an independent signal (the real lookup has come
back UNKNOWN several times while the worker kept running), never by waiting for a worker to end, and gives
no new message, reconnect, restart or manual rearm. Only the transport is fake; the spool, ledger, boot
sends and retry worker are real, and the permission fault is a real one on the test's own spool.
"""
import asyncio
import os
import threading
import time

import pytest

from gateway import delivery_ledger as dl
from gateway.config import Platform
from tests.gateway.test_delivery_ledger_at_least_once import Transport, _rows, _runner
from tests.gateway.test_startup_spool_recovery import _GUARD_SECONDS, _real_retry_worker, _until_retry_workers_exit
from tests.gateway.test_startup_spool_unreadable import _boot, _booted_runner, _ledger, _received, _spool, _unfinished

pytest_plugins = ("tests.gateway.test_startup_spool_recovery",)  # ``retries_due_at_once`` and ``_fresh_db``

needs_permissions = pytest.mark.skipif(os.geteuid() == 0, reason="root searches any directory")
WAIT, WAIT_SECONDS = "flood_control:1", 1.0


class _UnknownLookups:
    """Observes the real lookups by path of row ``oid``'s spool file (``os.stat``); ``reached`` is set once
    ``n`` of them were refused (UNKNOWN). It changes no result: it is only the signal on which a case
    restores searchability."""

    def __init__(self, monkeypatch, oid, n):
        self.count, self.reached = 0, threading.Event()
        path, real = str(dl._spool_dir() / f"{oid}.json"), os.stat

        def stat(target, *args, **kwargs):
            try:
                return real(target, *args, **kwargs)
            except PermissionError:
                if str(target) == path:
                    self.count += 1
                    if self.count >= n:
                        self.reached.set()
                raise
        monkeypatch.setattr(os, "stat", stat)


def _unsearchable_spool():
    spool = dl._spool_dir()
    spool.mkdir(parents=True, exist_ok=True)
    spool.chmod(0o000)
    return spool


def _worker(runner, profile):
    return (getattr(runner, "_flood_redelivery_tasks", None) or {}).get(("slack", profile))


def _live_foreign_row(oid, profile):
    """An 'attempting' row owned by another live process (this test's parent, with its real start time)."""
    dl.record_obligation(obligation_id=oid, session_key="", platform="slack", chat_id=f"{oid}-chat",
                         thread_id=f"{oid}-chat-thread", content=f"owed {oid}", adapter_profile=profile,
                         state="attempting")
    owner = (os.getppid(), dl._start_time(os.getppid()))
    assert dl._owner_alive(*owner)
    with dl._transaction() as conn:
        conn.execute("UPDATE delivery_obligations SET owner_pid=?, owner_started_at=? WHERE obligation_id=?",
                     (*owner, oid))
    return owner


@needs_permissions
def test_a_spool_lookup_tells_absent_kept_and_unknown_apart():
    """The three states stay distinct: listed or found by path is KEPT, ruled out is ABSENT, and a lookup the
    directory refuses is UNKNOWN (never ABSENT, so never sent early; never KEPT, so never left to an
    adoption that has no file to take). ``in`` still means "not ruled out" for both held states."""
    spool = dl._spool_dir()
    spool.mkdir(parents=True)
    (spool / "A.json").write_text("{}", encoding="utf-8")
    try:
        for mode, a, b in [(0o700, dl.SpoolFile.KEPT, dl.SpoolFile.ABSENT),
                           (0o300, dl.SpoolFile.KEPT, dl.SpoolFile.ABSENT),
                           (0o000, dl.SpoolFile.UNKNOWN, dl.SpoolFile.UNKNOWN)]:
            spool.chmod(mode)
            kept = dl._kept_spool_ids()
            assert (mode, kept.lookup("A"), kept.lookup("B")) == (mode, a, b)
            assert ("A" in kept, "B" in kept) == (True, b is not dl.SpoolFile.ABSENT)
    finally:
        spool.chmod(0o700)


@needs_permissions
@pytest.mark.asyncio
async def test_normal_boot_with_an_empty_unsearchable_spool_delivers_the_ledger_only_reply_once_searchable(
        monkeypatch, retries_due_at_once):
    """The r14 repro at the ordinary boot: dead owner's ledger-only B, empty spool at mode 0o000. The boot
    withholds B (a refusal could be in its file) and its adoption retry finds the restored spool empty,
    yet B's retry worker, armed at boot, keeps looking and delivers B to its exact chat and thread once the
    directory is searchable again. A live process's row L beside it is never taken or sent."""
    runner, bots = _booted_runner(monkeypatch, "profile-B")
    runner._RETRY_READ_BACKOFF_SECONDS = (0.01, 0.05)
    _ledger("B", "B-chat", profile="profile-B")
    owner = _live_foreign_row("L", "profile-B")
    lookups = _UnknownLookups(monkeypatch, "B", 5)
    spool = _unsearchable_spool()
    try:
        await _boot(runner)
        assert bots["profile-B"].attempted == []  # withheld, not sent before its possible refusal is known
        assert _rows()["B"]["state"] == "attempting"
        worker = _worker(runner, "profile-B")
        assert worker is not None, "no continuation owns the withheld ledger-only reply"
        assert await asyncio.to_thread(lookups.reached.wait, _GUARD_SECONDS)  # it looked again and again
        assert not worker.done() and bots["profile-B"].attempted == []
    finally:
        spool.chmod(0o700)  # the only change: no new message, reconnect, restart or rearm
    await asyncio.wait_for(asyncio.gather(*_unfinished(runner)), _GUARD_SECONDS)
    await _until_retry_workers_exit(runner)

    assert _received(bots["profile-B"]) == [("B-chat", "owed B", {"thread_id": "B-chat-thread"})]
    assert _rows()["B"]["state"] == "delivered" and dl.pending_retries() == [] and _unfinished(runner) == []
    with dl._connect() as conn:  # the live owner keeps its row
        assert conn.execute("SELECT state, owner_pid, owner_started_at FROM delivery_obligations "
                            "WHERE obligation_id='L'").fetchone() == ("attempting", *owner)


@needs_permissions
@pytest.mark.asyncio
async def test_a_running_retry_worker_keeps_an_unknown_row_and_delivers_the_others_meanwhile(
        monkeypatch, retries_due_at_once):
    """The runtime companion: this process's own stranded B and failed C wait on profile-B's running retry
    worker while the spool is unsearchable. C is due and goes out at once (B's uncertainty holds nothing
    else back); the worker does not retire on B's unknown eligibility, and delivers B once the directory
    is searchable again. Then nothing is owed and the worker ends."""
    bot = Transport("profile-B")
    runner = _runner({}, {"profile-B": {Platform.SLACK: bot}})
    _real_retry_worker(runner)
    runner._RETRY_READ_BACKOFF_SECONDS = (0.01, 0.05)
    monkeypatch.setattr(dl, "STRANDED_ATTEMPT_SECONDS", 0.0)
    for oid, state, error in [("B", "attempting", None), ("C", "failed", "network down")]:
        dl.record_obligation(obligation_id=oid, session_key="", platform="slack", chat_id=f"{oid}-chat",
                             thread_id=f"{oid}-thread", content=f"owed {oid}", adapter_profile="profile-B",
                             state=state, last_error=error)
    lookups = _UnknownLookups(monkeypatch, "B", 4)
    spool = _unsearchable_spool()
    try:
        runner._schedule_flood_redelivery("slack", profile="profile-B")
        worker = _worker(runner, "profile-B")
        assert await asyncio.to_thread(lookups.reached.wait, _GUARD_SECONDS), "the worker stopped looking"
        assert not worker.done()
        assert _received(bot) == [("C-chat", "owed C", {"thread_id": "C-thread"})]  # C did not wait for B
    finally:
        spool.chmod(0o700)
    await asyncio.wait_for(worker, _GUARD_SECONDS)

    assert _received(bot) == [("C-chat", "owed C", {"thread_id": "C-thread"}),
                              ("B-chat", "owed B", {"thread_id": "B-thread"})]
    assert {oid: row["state"] for oid, row in _rows().items()} == {"B": "delivered", "C": "delivered"}
    assert dl.pending_retries() == [] and not runner._flood_redelivery_tasks


@needs_permissions
@pytest.mark.asyncio
async def test_a_ledger_only_reply_beside_another_profiles_real_spool_file_is_not_left_to_that_adoption(
        monkeypatch, retries_due_at_once):
    """profile-A's reply A exists only as a real spool file holding a platform refusal (``WAIT``); profile-B's
    reply B only in the ledger. Both are unknown at boot (mode 0o000). Restoring searchability lets the
    adoption take A's file, which arms profile-A's worker only; B is delivered by its own worker all the
    same. A keeps its refusal's original deadline and both go to their exact bot, chat and thread."""
    runner, bots = _booted_runner(monkeypatch, "profile-A", "profile-B")
    runner._RETRY_READ_BACKOFF_SECONDS = (0.01, 0.05)
    refused_at = time.time()
    _spool("A", "A-chat", profile="profile-A", last_error=WAIT, refused_at=refused_at)
    _ledger("B", "B-chat", profile="profile-B")
    lookups = _UnknownLookups(monkeypatch, "B", 5)
    spool = _unsearchable_spool()
    try:
        await _boot(runner)
        assert await asyncio.to_thread(lookups.reached.wait, _GUARD_SECONDS)
        assert bots["profile-A"].attempted == [] and bots["profile-B"].attempted == []
        assert not _worker(runner, "profile-B").done()
    finally:
        spool.chmod(0o700)
    await asyncio.wait_for(asyncio.gather(*_unfinished(runner)), _GUARD_SECONDS)
    await _until_retry_workers_exit(runner)

    assert bots["profile-A"].sent == [("A-chat", dl.FLOOD_MARKER + "owed A", {"thread_id": "A-chat-thread"})]
    assert bots["profile-A"].sent_at[0] >= refused_at + WAIT_SECONDS  # no early refusal retry
    assert _received(bots["profile-B"]) == [("B-chat", "owed B", {"thread_id": "B-chat-thread"})]
    assert {oid: row["state"] for oid, row in _rows().items()} == {"A": "delivered", "B": "delivered"}
    assert dl.spooled_replies() == [] and dl.pending_retries() == [] and _unfinished(runner) == []
