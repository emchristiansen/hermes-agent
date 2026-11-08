"""Both-store refusal deadline (t_034a540c, REMEDIES §4; owner13233 disposition item 3): a platform
refusal whose outcome neither the ledger nor the durable owed-reply spool could record keeps its deadline
in a fallback copy of the same spool file under the private runtime dir, so a process death no longer
resends the reply before the platform's deadline.

Eric's controlling instruction (ERIC-AT-LEAST-ONCE-VERBATIM.md): every message is delivered at least once;
duplicates are accepted; uncertainty about one message must never strand the others, and an uncertain
message stays retryable.

The reply goes through the normal ``_process_message_background`` -> ``send_final_ledgered`` path; the next
boot is the real ``_claim_pending_obligations`` (spool adoption, then the claim). Only the transport is
fake. Three outcomes are kept apart: a process death (closed by the fallback copy), no private runtime dir
and a host reboot (both still open: the reply is resent at once, never lost; that boundary is asserted as
it is, not passed). The fallback directory is tmpfs: it is never counted as power-loss durability.
"""
import os
import shutil
import stat
import threading
import time

import pytest

from gateway import delivery_ledger as dl
from gateway.config import Platform
from gateway.control_socket import _home_hash
from gateway.platforms.base import SendResult
from tests.gateway.test_delivery_ledger_at_least_once import _rows, _runner
from tests.gateway.test_delivery_refusal_persistence import _model_owner_death, _oid, _RefusingChats, _refuse_writes, _turn
from tests.waiting import async_wait_until

pytest_plugins = ("tests.gateway.test_delivery_ledger_at_least_once",)  # ``_fresh_db`` (autouse)

needs_permissions = pytest.mark.skipif(os.geteuid() == 0, reason="root searches any directory")
WAIT = 600
FLOOD = f"flood_control:{WAIT}"
_REAL_SPOOL_DIR = dl._spool_dir  # before ``_fresh_db`` points it at the test's home
_REAL_MARK_FAILED, _REAL_RECORD_REFUSAL = dl.mark_failed, dl.record_refusal


def _fallback_dir(runtime):
    """Where the fallback copy of this home's spool lives (named by the durable spool path's hash)."""
    return runtime / f"hermes-owed-replies-{_home_hash(dl._spool_dir())}"


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    """A private runtime dir (0700, this user's), as ``$XDG_RUNTIME_DIR`` promises."""
    path = tmp_path / "run-user"
    path.mkdir(mode=0o700)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(path))
    return path


class _Process:
    """One gateway process: the refusing transport and its runner. ``die`` models its death: a write a
    background thread of it has already started finishes, and none starts afterwards (a dead process writes
    nothing), then its memory and row ownership go (``_model_owner_death``)."""

    def __init__(self, monkeypatch):
        self.adapter = _RefusingChats()
        self.adapter.gateway_runner = _runner({Platform.SLACK: self.adapter})
        self._monkeypatch, self._lock, self._dead = monkeypatch, threading.Lock(), False
        self._real = getattr(dl, "_spool_refusal", None)  # absent before the fallback copy
        if self._real is not None:
            monkeypatch.setattr(dl, "_spool_refusal", self._spool_refusal)

    def _spool_refusal(self, *args, **kwargs):
        with self._lock:
            if self._dead:
                raise OSError("the process that kept this refusal is dead")
            return self._real(*args, **kwargs)

    def die(self):
        with self._lock:
            self._dead = True
        if self._real is not None:
            self._monkeypatch.setattr(dl, "_spool_refusal", self._real)  # for the next process
        _model_owner_death(self.adapter)


def _booted():
    adapter = _RefusingChats()
    adapter.gateway_runner = _runner({Platform.SLACK: adapter})
    return adapter


async def _refused_with_both_stores_down(process, monkeypatch, answer="owed answer A"):
    """A live final send to C1 refused for ``WAIT`` seconds; ``mark_failed``, the later record and the
    durable spool write all raise. Returns ``(obligation id, refusal time window)``."""
    process.adapter.refusals["C1"] = SendResult(success=False, error=FLOOD, retry_after=WAIT)
    monkeypatch.setattr(dl, "mark_failed", _refuse_writes)
    monkeypatch.setattr(dl, "record_refusal", _refuse_writes)
    monkeypatch.setattr(dl, "spool_owed_reply", _refuse_writes)
    before = time.time()
    await _turn(process.adapter, "mA", answer, "C1")
    return _oid(answer), (before, time.time())


def _stores_recover(monkeypatch):
    """The ledger accepts writes again (at the next boot)."""
    monkeypatch.setattr(dl, "mark_failed", _REAL_MARK_FAILED)
    monkeypatch.setattr(dl, "record_refusal", _REAL_RECORD_REFUSAL)


@pytest.mark.asyncio
async def test_a_process_death_keeps_the_refusal_deadline_from_the_fallback_copy(runtime, monkeypatch):
    """(a) Process death, closed. Both the ledger and the durable spool refuse; the fallback copy holds the
    exact row with the original refusal time. The next boot adopts it before any claim: A is not resent at
    the deadline minus one second, is resent at the deadline, and B to another chat goes out meanwhile. A
    resend whose acknowledgement is lost is sent again: the duplicate is accepted."""
    process = _Process(monkeypatch)
    a, (before, after) = await _refused_with_both_stores_down(process, monkeypatch)
    fallback = _fallback_dir(runtime)
    copy = fallback / f"{a}.json"
    assert copy.is_file(), "no fallback copy of the refusal: its deadline lives in process memory only"
    assert stat.S_IMODE(fallback.stat().st_mode) == 0o700 and stat.S_IMODE(copy.stat().st_mode) == 0o600
    assert not (dl._spool_dir() / f"{a}.json").exists()  # the durable spool refused it
    [spooled] = dl.spooled_replies()
    assert (spooled["obligation_id"], spooled["last_error"], spooled["chat_id"]) == (a, FLOOD, "C1")
    assert before <= spooled["refused_at"] <= after
    deadline = spooled["refused_at"] + WAIT

    process.die()
    _stores_recover(monkeypatch)
    booted = _booted()
    claimed = await booted.gateway_runner._claim_pending_obligations()  # the real boot: adopt, then claim
    assert [(row["obligation_id"], row.get("adopted")) for row in claimed] == [(a, True)]
    await booted.gateway_runner._redeliver_claimed_obligations(claimed)
    assert booted.attempted == []  # held for the platform's wait, not resent at boot
    await _turn(booted, "mB", "answer B", "C2")  # B is not held back behind A
    assert [(chat, content) for chat, content, _meta in booted.sent] == [("C2", "answer B")]
    assert dl.spooled_replies() == [] and not copy.exists()  # the ledger holds it now
    assert (_rows()[a]["state"], _rows()[a]["last_error"]) == ("failed", FLOOD)

    assert dl.sweep_failed_for_runtime("slack", now=after + dl.STRANDED_ATTEMPT_SECONDS + 10) == []
    assert dl.sweep_failed_for_runtime("slack", now=deadline - 1) == []
    due = dl.sweep_failed_for_runtime("slack", now=deadline)
    assert [(row["obligation_id"], row["marker"]) for row in due] == [(a, dl.FLOOD_MARKER)]
    booted.outcomes["owed answer A"] = [TimeoutError("the platform took it; the acknowledgement was lost")]
    await booted.gateway_runner._redeliver_claimed_obligations(due)
    again = dl.sweep_failed_for_runtime("slack", now=deadline + 10 ** 5)
    assert [row["obligation_id"] for row in again] == [a]  # the uncertain resend stays owed
    assert await booted.gateway_runner._redeliver_claimed_obligations(again) == 1
    assert [content.endswith("owed answer A") for chat, content, _meta in booted.sent if chat == "C1"] == [True, True]
    assert _rows()[a]["state"] == "delivered"


@pytest.mark.asyncio
async def test_without_a_private_runtime_dir_the_reply_is_resent_at_once_after_a_death(monkeypatch, caplog):
    """(b) No ``XDG_RUNTIME_DIR``: an OPEN boundary, today's behaviour. No fallback copy exists, the log says
    why, and after a process death the next boot resends A at once, before the platform's deadline. The
    reply itself is never lost; the deadline is."""
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    process = _Process(monkeypatch)
    a, (_before, after) = await _refused_with_both_stores_down(process, monkeypatch)
    assert dl.spooled_replies() == []
    assert any("no private runtime dir: XDG_RUNTIME_DIR is unset or not private" in r.getMessage()
               for r in caplog.records), "the missing fallback is not reported"
    # This process still keeps the wait.
    assert dl.sweep_failed_for_runtime("slack", now=after + dl.STRANDED_ATTEMPT_SECONDS + 10) == []

    process.die()
    _stores_recover(monkeypatch)
    booted = _booted()
    claimed = await booted.gateway_runner._claim_pending_obligations()
    assert [(row["obligation_id"], bool(row.get("adopted"))) for row in claimed] == [(a, False)]
    assert await booted.gateway_runner._redeliver_claimed_obligations(claimed) == 1
    assert time.time() < after + WAIT  # resent inside the platform's wait: the open boundary, as it is
    assert [content.endswith("owed answer A") for _chat, content, _meta in booted.sent] == [True]


@pytest.mark.asyncio
async def test_a_host_reboot_wipes_the_fallback_copy_and_the_reply_is_resent_at_once(runtime, monkeypatch):
    """(c) Host reboot, modelled by wiping the runtime dir: an OPEN boundary. The fallback copy is tmpfs, so
    it is gone with the process; the next boot finds neither the refusal nor its deadline and resends A at
    once, before the platform's deadline. The reply itself is never lost."""
    process = _Process(monkeypatch)
    a, (_before, after) = await _refused_with_both_stores_down(process, monkeypatch)
    fallback = _fallback_dir(runtime)
    assert (fallback / f"{a}.json").is_file()  # the copy existed before the reboot

    process.die()
    shutil.rmtree(fallback)  # the reboot clears tmpfs
    _stores_recover(monkeypatch)
    booted = _booted()
    claimed = await booted.gateway_runner._claim_pending_obligations()
    assert [(row["obligation_id"], bool(row.get("adopted"))) for row in claimed] == [(a, False)]
    assert await booted.gateway_runner._redeliver_claimed_obligations(claimed) == 1
    assert time.time() < after + WAIT  # resent inside the platform's wait: the open boundary, as it is
    assert [content.endswith("owed answer A") for _chat, content, _meta in booted.sent] == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("later", ["delivered", "claimed again"])
async def test_a_stale_fallback_copy_never_overrides_a_later_ledger_state(runtime, monkeypatch, later):
    """Control: after the copy was written, the ledger moved on (the reply was delivered, or the row was
    claimed again for a new attempt). Adopting the old copy must not bring back its refusal: a delivered row
    stays delivered and unsent; a re-claimed row keeps its later state and is resent as an ordinary dead
    owner's row (a possible duplicate, accepted), and the copy is cleaned up."""
    process = _Process(monkeypatch)
    a, _window = await _refused_with_both_stores_down(process, monkeypatch)
    copy = _fallback_dir(runtime) / f"{a}.json"
    assert copy.is_file()
    process.die()
    _stores_recover(monkeypatch)
    (dl.mark_delivered if later == "delivered" else dl.mark_attempting)(a)

    booted = _booted()
    claimed = await booted.gateway_runner._claim_pending_obligations()
    assert not copy.exists() and dl.spooled_replies() == []
    if later == "delivered":
        assert claimed == [] and _rows()[a]["state"] == "delivered"
        await booted.gateway_runner._redeliver_claimed_obligations(claimed)
        assert booted.attempted == []
    else:
        assert [(row["obligation_id"], bool(row.get("adopted"))) for row in claimed] == [(a, False)]
        assert _rows()[a]["last_error"] is None  # the stale refusal was not applied over the later attempt
        assert await booted.gateway_runner._redeliver_claimed_obligations(claimed) == 1
        assert [content for _chat, content, _meta in booted.sent] == [dl.RECOVERED_MARKER + "owed answer A"]


@pytest.mark.asyncio
async def test_two_profiles_never_read_each_others_fallback_copies(runtime, tmp_path, monkeypatch):
    """Control: the fallback directory follows the launch home, like the durable spool. A copy kept by
    profile one is invisible to profile two's readers, adoption and lookups, and vice versa."""
    monkeypatch.setattr(dl, "_spool_dir", _REAL_SPOOL_DIR)
    monkeypatch.setattr(dl, "spool_owed_reply", _refuse_writes)
    monkeypatch.setattr(dl, "_UNRECORDED_REFUSALS", {})
    homes = {name: tmp_path / name for name in ("one", "two")}
    for name, home in homes.items():
        monkeypatch.setenv("HERMES_HOME", str(home))
        assert dl.keep_unrecorded_refusal(
            {"obligation_id": f"ob-{name}", "session_key": f"agent:main:slack:channel:{name}", "platform": "slack",
             "chat_id": name, "thread_id": None, "content": f"answer {name}", "adapter_profile": None},
            FLOOD, time.time()) is False
    assert len(list(runtime.glob("hermes-owed-replies-*"))) == 2  # one fallback directory per home
    for name, other in (("one", "two"), ("two", "one")):
        monkeypatch.setenv("HERMES_HOME", str(homes[name]))
        assert [r["obligation_id"] for r in dl.spooled_replies()] == [f"ob-{name}"]
        kept = dl._kept_spool_ids()
        assert (kept.lookup(f"ob-{name}"), kept.lookup(f"ob-{other}")) == (dl.SpoolFile.KEPT, dl.SpoolFile.ABSENT)
    monkeypatch.setenv("HERMES_HOME", str(homes["two"]))
    assert [r["obligation_id"] for r in dl.adopt_spooled_replies()] == ["ob-two"]
    monkeypatch.setenv("HERMES_HOME", str(homes["one"]))
    assert [r["obligation_id"] for r in dl.spooled_replies()] == ["ob-one"]  # untouched by profile two


@needs_permissions
@pytest.mark.asyncio
async def test_an_unreadable_fallback_directory_withholds_the_row_until_it_reads_again(runtime, monkeypatch):
    """Control: the fallback directory cannot be listed or searched at the next boot. Its copy may hold a
    refusal no other store has, so A is withheld (UNKNOWN, its retry flagged ``eligibility_unknown``), never
    sent early; B to another chat is delivered. Once the directory reads again, the boot's own adoption retry
    takes the copy, and the original deadline governs."""
    process = _Process(monkeypatch)
    a, (_before, after) = await _refused_with_both_stores_down(process, monkeypatch)
    fallback = _fallback_dir(runtime)
    [spooled] = dl.spooled_replies()
    deadline = spooled["refused_at"] + WAIT
    process.die()
    _stores_recover(monkeypatch)
    booted = _booted()
    booted.gateway_runner._SPOOL_ADOPT_BACKOFF_SECONDS = (0.01, 0.05)
    fallback.chmod(0o000)
    try:
        claimed = await booted.gateway_runner._claim_pending_obligations()
        assert [(row["obligation_id"], row.get("adopted"), row.get("spool_file")) for row in claimed] == [
            (a, True, "unknown")]
        await booted.gateway_runner._redeliver_claimed_obligations(claimed)
        await _turn(booted, "mB", "answer B", "C2")
        assert booted.attempted == ["answer B"]  # A withheld, B delivered
        assert dl.sweep_failed_for_runtime("slack", now=after + 10 ** 6) == []
        assert dl.pending_retries(now=after + 10 ** 6) == [
            {"platform": "slack", "profile": "default", "not_before": None, "eligibility_unknown": True}]
        assert _rows()[a]["state"] == "attempting"
    finally:
        fallback.chmod(0o700)
    await async_wait_until(lambda: _rows()[a]["state"] == "failed", what="the copy adopted once readable")
    assert _rows()[a]["last_error"] == FLOOD and not (fallback / f"{a}.json").exists()
    assert dl.sweep_failed_for_runtime("slack", now=deadline - 1) == []
    assert [row["obligation_id"] for row in dl.sweep_failed_for_runtime("slack", now=deadline)] == [a]
