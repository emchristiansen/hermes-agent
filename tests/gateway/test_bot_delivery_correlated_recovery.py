"""G34's callsite of Bot Chat's correlated recovery of a lost delivery (t_034a540c, direction (b) of
t_bf535340's G34-DECISION, typed per RB's G34-RB-Q2-TYPED-CONTRACT-v1).

A lost ``bot:<key>`` delivery (its turn fenced ``unknown``) is never copied by G34 while Bot Chat can
correlate it: ``gateway.session_bot.recover_lost_delivery(authority, row) -> RecoveryOutcome`` decides,
BEFORE G34 settles the row, and G34 maps the typed outcome: ``RetryAdmitted`` -> settle interrupted,
no copy (the receipt follows the retry); ``AlreadyAnswered`` -> settle, no copy, nothing re-run;
``NotEligible(NotEligibleReason)`` -> the generic copy (delivered at least once, its reply unrouted:
the documented residual). Anything else -- a storage fault, another refusal, a broken contract --
keeps the row ``unknown``, never guessed: retried in place by this base build's drain, or -- for the
authority's claim that steps past its deferrals (``step_past=True``) -- its turn's transcript closed
and the failure handed to the authority's one deferral owner (``defer_lost_recovery``). Boot leaves the
row ``unknown`` for its first drain; an owner stop fences it ``unknown`` instead of settling.

These tests replace only the recovery function with a recording stand-in; the outcome types are RB's
own when this build exports them (the RB tree) and otherwise exact copies of contract v1 (this base
build has none). The composed producer+waiter test with RB's real function is
``test_bot_delivery_lost_redelivery``.
"""
import asyncio
import enum
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from gateway import session_bot
from hermes_state_runtime import RuntimeStoreError, admit_session_input
from tests.gateway.test_unattended_message_redelivery import (
    AUTOMATION, BOT_CHAT, _drain, _lose_head_across_restart, _owner, _recording_executor, _rows,
)
from tests.waiting import async_wait_until


class _NotEligibleReason(enum.Enum):
    NOT_BOT_DELIVERY_ROW = "not_bot_delivery_row"
    NO_RECEIPT = "no_receipt"
    FOREIGN_RECEIPT = "foreign_receipt"
    IDENTITY_MISMATCH = "identity_mismatch"
    OPEN_USER_TAIL = "open_user_tail"
    RETRY_LOST = "retry_lost"
    RETRY_REFUSED = "retry_refused"


@dataclass(frozen=True)
class _AlreadyAnswered:
    original_admission_id: str


@dataclass(frozen=True)
class _RetryAdmitted:
    retry_admission_id: str
    newly_admitted: bool


@dataclass(frozen=True)
class _NotEligible:
    reason: _NotEligibleReason


_V1 = {'NotEligibleReason': _NotEligibleReason, 'AlreadyAnswered': _AlreadyAnswered,
       'RetryAdmitted': _RetryAdmitted, 'NotEligible': _NotEligible}
REAL_RB_TYPES = all(hasattr(session_bot, name) for name in _V1)


@pytest.fixture
def v1(monkeypatch):
    """The contract-v1 outcome types this test constructs: RB's exports when present, never a lookalike
    beside them; in a build without them, the exact v1 copies installed where the callsite reads them."""
    if not REAL_RB_TYPES:
        for name, cls in _V1.items():
            monkeypatch.setattr(session_bot, name, cls, raising=False)
    return SimpleNamespace(**{name: getattr(session_bot, name) for name in _V1})


def _contract(monkeypatch, decide):
    """Install the recording stand-in ``recover_lost_delivery``; ``decide(authority, row)`` returns the
    outcome (or raises). Records the lost row's status at each call: it must still be ``unknown``."""
    calls = []

    async def recover_lost_delivery(authority, row):
        current = _rows(authority.db)[row['admission_id']]
        calls.append((row['request_id'], current['status']))
        return decide(authority, row)
    monkeypatch.setattr(session_bot, 'recover_lost_delivery', recover_lost_delivery, raising=False)
    return calls


def _admit_retry(v1, newly_admitted=True):
    """What Bot Chat's recovery does when eligible: admit the delivery's derived retry."""
    def decide(authority, row):
        payload = {**row['payload'], 'local_automation_v1': {**row['payload']['local_automation_v1'],
                                                             'identity': row['request_id'] + ':retry'}}
        retry = admit_session_input(authority.db, epoch=authority.epoch, principal_id=row['principal_id'],
                                    session_id='s', request_id=row['request_id'] + ':retry', payload=payload)
        return v1.RetryAdmitted(retry_admission_id=retry['admission_id'], newly_admitted=newly_admitted)
    return decide


async def _lost_bot_delivery(tmp_path, monkeypatch):
    store, runner, head_id, _follower_id = await _lose_head_across_restart(
        tmp_path, monkeypatch, AUTOMATION, 'bot:key-1', BOT_CHAT)
    ran = []
    _recording_executor(monkeypatch, ran)
    second = await _owner(runner, 'owner-2')
    # Boot left the delivery ``unknown``: Bot Chat recovers it from the owner loop, at its first drain.
    assert _rows(second.db)[head_id]['status'] == 'unknown'
    return store, second, head_id, ran


def _notices(db):
    return [m['content'] for m in db.get_messages('s') if m.get('display_kind') == 'failed_turn']


def _copies(rows):
    return [r for r in rows.values() if '|recovered:' in r['request_id']]


@pytest.mark.asyncio
@pytest.mark.parametrize('newly_admitted', [True, False])
async def test_retry_admitted_settles_the_lost_delivery_without_a_g34_copy(tmp_path, monkeypatch, v1, newly_admitted):
    """``newly_admitted=False`` is RB's idempotent repeat (an existing proven retry): settled alike."""
    from agent.turn_failure_copy import AUTOMATION_REDELIVERED_NOTICE
    calls = _contract(monkeypatch, _admit_retry(v1, newly_admitted))
    store, owner, head_id, ran = await _lost_bot_delivery(tmp_path, monkeypatch)
    try:
        await _drain(owner)
        assert calls == [('bot:key-1', 'unknown')]  # asked before the row settled
        rows = _rows(owner.db)
        assert (rows[head_id]['status'], rows[head_id]['outcome']) == ('terminal', 'interrupted')
        assert not _copies(rows)
        assert [r for _p, r, _pl in ran] == ['follower', 'bot:key-1:retry']
        assert _notices(owner.db) == [AUTOMATION_REDELIVERED_NOTICE]
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_already_answered_settles_without_a_copy_or_a_rerun(tmp_path, monkeypatch, v1):
    """The sender already holds the original's selected answer (even with no captured execution
    result in this owner): nothing is copied or re-run, and nothing claims it was queued again (the
    discarded partial turn gets the owner's ordinary transcript boundary)."""
    from agent.turn_failure_copy import AUTOMATION_REDELIVERED_NOTICE
    calls = _contract(monkeypatch, lambda authority, row: v1.AlreadyAnswered(row['admission_id']))
    store, owner, head_id, ran = await _lost_bot_delivery(tmp_path, monkeypatch)
    try:
        await _drain(owner)
        assert calls == [('bot:key-1', 'unknown')]
        rows = _rows(owner.db)
        assert rows[head_id]['status'] == 'terminal' and len(rows) == 2
        assert [r for _p, r, _pl in ran] == ['follower']
        assert AUTOMATION_REDELIVERED_NOTICE not in _notices(owner.db)
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('reason', [*_NotEligibleReason.__members__, 'no_recovery_in_build'])
async def test_not_eligible_falls_back_to_the_generic_copy(tmp_path, monkeypatch, v1, reason):
    """No correlated route (each ``NotEligibleReason``, or a build without Bot Chat's recovery): the
    message is still delivered at least once, as the generic copy -- whose reply has no receipt to
    reach (the documented residual)."""
    if reason == 'no_recovery_in_build':
        monkeypatch.delattr(session_bot, 'recover_lost_delivery', raising=False)
    else:
        _contract(monkeypatch, lambda authority, row: v1.NotEligible(v1.NotEligibleReason[reason]))
    store, owner, head_id, ran = await _lost_bot_delivery(tmp_path, monkeypatch)
    try:
        await _drain(owner)
        rows = _rows(owner.db)
        assert rows[head_id]['status'] == 'terminal'
        assert [r for _p, r, _pl in ran] == ['follower', f'bot:key-1|recovered:{head_id}']
    finally:
        store.close_all_db_handles()


def _faulting(v1, faults):
    def decide(authority, row):
        if faults:
            raise faults.pop(0)
        return _admit_retry(v1)(authority, row)
    return decide


# A real Bot Chat delivery key (``bot:<32-64 hex>``, ``tools.bot_live_delivery._delivery_id``): the composed
# authority's claim steps past only that shape (``hermes_state_runtime.steppable_lost_bot_row``), and RB's real
# ``recover_lost_delivery`` answers ``NotEligible`` for any other before it can fault.
HEX_KEY = 'bot:' + '1f' * 16
HEX_BOT_CHAT = {**BOT_CHAT, 'local_automation_v1': {**BOT_CHAT['local_automation_v1'], 'identity': HEX_KEY}}


def _claim_steps_past():
    """The composed authority (RB's H) owns the deferral and its claim steps past it (``step_past=True``)."""
    from gateway.session_authority import SessionAuthority
    return hasattr(SessionAuthority, 'defer_lost_recovery')


async def _lost_hex_bot_delivery(tmp_path, monkeypatch):
    store, runner, head_id, _follower_id = await _lose_head_across_restart(
        tmp_path, monkeypatch, AUTOMATION, HEX_KEY, HEX_BOT_CHAT)
    ran = []
    _recording_executor(monkeypatch, ran)
    second = await _owner(runner, 'owner-2')
    assert _rows(second.db)[head_id]['status'] == 'unknown'
    return store, second, head_id, ran


@pytest.mark.asyncio
async def test_a_storage_fault_in_the_recovery_is_retried_never_dropped(tmp_path, monkeypatch, v1):
    """A storage fault keeps the row ``unknown`` and it is retried until its recovery succeeds: in place by
    this base build's drain, or when due (the deferral's wake) by a claim that steps past it. Either way
    Bot Chat is asked exactly once per fault plus once to succeed, always before the row settled."""
    import gateway.session_unattended_unknown as unattended
    monkeypatch.setattr(unattended, '_OWED_RETRY_MIN_S', 0.01)
    calls = _contract(monkeypatch, _faulting(v1, [RuntimeStoreError('storage_unavailable'), OSError('disk I/O error')]))
    store, owner, head_id, ran = await _lost_hex_bot_delivery(tmp_path, monkeypatch)
    try:
        await _drain(owner)
        await async_wait_until(lambda: HEX_KEY + ':retry' in [r for _p, r, _pl in ran], what='the retry delivered')
        assert len(calls) == 3 and all(status == 'unknown' for _r, status in calls)
        assert [r for _p, r, _pl in ran] == ['follower', HEX_KEY + ':retry']
        rows = _rows(owner.db)
        assert (rows[head_id]['status'], rows[head_id]['outcome']) == ('terminal', 'interrupted')
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_backing_off_head_never_holds_another_session_and_is_delivered_once_the_fault_clears(
        tmp_path, monkeypatch, v1):
    """While Bot Chat's recovery of a lost head keeps failing on storage, another session's messages are
    delivered and the head stays ``unknown`` and retried. Without a step-past claim (this base build,
    ``step_past=False``) this session's follower waits behind its head; with it (RB's H, ``step_past=True``)
    the follower and a later message are delivered WHILE the fault persists. When it clears, the head's
    retry is delivered. Nothing is dropped."""
    import gateway.session_unattended_unknown as unattended
    from gateway.config import Platform
    from gateway.session import SessionSource
    from gateway.session_authority import LiveSession
    from gateway.session_contract import SessionRef
    monkeypatch.setattr(unattended, '_OWED_RETRY_MIN_S', 0.01)
    monkeypatch.setattr(unattended, '_OWED_RETRY_MAX_S', 0.02)
    failing = asyncio.Event()
    steps_past = _claim_steps_past()

    def decide(authority, row):
        if not failing.is_set():
            raise RuntimeStoreError('storage_unavailable')
        return _admit_retry(v1)(authority, row)
    calls = _contract(monkeypatch, decide)
    store, owner, head_id, ran = await _lost_hex_bot_delivery(tmp_path, monkeypatch)
    delivered = lambda: [r for _p, r, _pl in ran]
    try:
        owner._schedule(SessionRef('p', 's'))
        await async_wait_until(lambda: len(calls) >= 3, what='the head backing off')
        if steps_past:
            admit_session_input(owner.db, epoch=owner.epoch, principal_id=AUTOMATION, session_id='s',
                                request_id='later-1', payload={'text': 'LATER'})
            owner._schedule(SessionRef('p', 's'))
            await async_wait_until(lambda: 'later-1' in delivered(), what='a later message delivered past the head')
        store._db.create_session('s2', source='telegram')
        owner.sessions['s2'] = LiveSession(SessionSource(platform=Platform.TELEGRAM, chat_id='g34-2'), 's2')
        admit_session_input(owner.db, epoch=owner.epoch, principal_id=AUTOMATION, session_id='s2',
                            request_id='other-1', payload={'text': 'OTHER SESSION'})
        owner._schedule(SessionRef('p', 's2'))
        await async_wait_until(lambda: 'other-1' in delivered(), what='other session delivered')
        # The follower waits behind its head only where the claim cannot step past it.
        assert delivered() == (['follower', 'later-1', 'other-1'] if steps_past else ['other-1'])
        assert _rows(owner.db)[head_id]['status'] == 'unknown'
        asked = len(calls)
        await async_wait_until(lambda: len(calls) > asked, what='the head still retried')
        failing.set()
        await async_wait_until(lambda: HEX_KEY + ':retry' in delivered(), what='the head delivered')
        assert sorted(delivered()) == sorted(['other-1', 'follower', HEX_KEY + ':retry']
                                             + (['later-1'] if steps_past else []))
        rows = _rows(owner.db)
        assert (rows[head_id]['status'], rows[head_id]['outcome']) == ('terminal', 'interrupted')
    finally:
        store.close_all_db_handles()


def _failing_close(monkeypatch, faults):
    """The lost turn's transcript close (``close_lost_bot_turn``) raises each of ``faults`` once, then works."""
    import gateway.session_unattended_unknown as unattended
    real_close = unattended.close_lost_bot_turn

    def close(db, epoch, row):
        if faults:
            raise faults.pop(0)
        return real_close(db, epoch, row)
    monkeypatch.setattr(unattended, 'close_lost_bot_turn', close)


@pytest.mark.asyncio
async def test_a_storage_outage_failing_the_recovery_and_the_turn_close_is_delivered_with_no_new_input(
        tmp_path, monkeypatch, v1):
    """G34-CLOSE-STORAGE-01: one storage outage fails Bot Chat's recovery AND the lost turn's transcript
    close. Once storage recovers, this session's follower and the head's retry are delivered and the head
    settles, with no later input, reconnect or restart to wake it (no ``_schedule`` after the first drain).
    With a step-past claim (RB's H) the close is retried in place until it lands, then deferred."""
    import gateway.session_unattended_unknown as unattended
    monkeypatch.setattr(unattended, '_OWED_RETRY_MIN_S', 0.01)
    calls = _contract(monkeypatch, _faulting(v1, [RuntimeStoreError('storage_unavailable')]))
    close_faults = [OSError('disk I/O error')]
    _failing_close(monkeypatch, close_faults)
    store, owner, head_id, ran = await _lost_hex_bot_delivery(tmp_path, monkeypatch)
    delivered = lambda: [r for _p, r, _pl in ran]
    try:
        await _drain(owner)
        await async_wait_until(lambda: sorted(delivered()) == sorted(['follower', HEX_KEY + ':retry']),
                               what='the follower and the retry delivered with no new input')
        await async_wait_until(lambda: _rows(owner.db)[head_id]['status'] == 'terminal', what='the head settled')
        assert _rows(owner.db)[head_id]['outcome'] == 'interrupted'
        assert len(calls) == 2  # asked once per fault plus once to succeed
        # Only a step-past claim closes the turn before the recovery succeeds (this base build retries in place).
        assert len(close_faults) == (0 if _claim_steps_past() else 1)
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('close_fault', [OSError('disk I/O error'), RuntimeStoreError('storage_unavailable')],
                         ids=['os-error', 'storage-unavailable'])
async def test_step_past_retries_a_turn_close_storage_fault_in_place_then_defers(tmp_path, monkeypatch, v1,
                                                                                 close_fault):
    """G34-CLOSE-STORAGE-01 at the claim-loop boundary: a storage fault in the transcript close is retried
    in place (never left paused with no wake) until the close lands; then the failure is deferred and a due
    retry settles the head. A non-storage refusal or an ending owner still leaves it undeferred
    (``test_step_past_never_defers_past_a_turn_it_could_not_close``, the owner-ending case below)."""
    import gateway.session_unattended_unknown as unattended
    from agent.turn_failure_copy import FAILED_TURN_DISPLAY_KIND
    monkeypatch.setattr(unattended, '_OWED_RETRY_MIN_S', 0.01)
    calls = _contract(monkeypatch, _faulting(v1, [RuntimeStoreError('storage_unavailable')]))
    close_faults = [close_fault, close_fault]
    _failing_close(monkeypatch, close_faults)
    store, owner, head_id, _ran = await _lost_bot_delivery(tmp_path, monkeypatch)
    state = _authority_deferrals(owner)
    try:
        assert await _settle(owner) is False and len(calls) == 1
        assert close_faults == [] and [aid for _s, aid, _c in state.deferred] == [head_id]
        assert _tail(owner.db) == ('assistant', FAILED_TURN_DISPLAY_KIND)
        state.due = True
        assert await _settle(owner) is True and len(calls) == 2
        assert _rows(owner.db)[head_id]['status'] == 'terminal'
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_step_past_leaves_a_turn_close_storage_fault_to_the_next_owner_when_this_one_ends(
        tmp_path, monkeypatch, v1):
    _contract(monkeypatch, _faulting(v1, [RuntimeStoreError('storage_unavailable')]))
    store, owner, head_id, _ran = await _lost_bot_delivery(tmp_path, monkeypatch)

    def close(db, epoch, row):
        owner.runner._draining = True
        raise OSError('disk I/O error')
    monkeypatch.setattr('gateway.session_unattended_unknown.close_lost_bot_turn', close)
    state = _authority_deferrals(owner)
    try:
        assert await _settle(owner) is False
        rows = _rows(owner.db)
        assert rows[head_id]['status'] == 'unknown' and not _copies(rows) and state.deferred == []
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_an_owner_ending_during_a_storage_fault_leaves_the_delivery_unknown_for_the_next_owner(
        tmp_path, monkeypatch, v1):
    def decide(authority, row):
        authority.runner._draining = True
        raise RuntimeStoreError('storage_unavailable')
    _contract(monkeypatch, decide)
    store, owner, head_id, ran = await _lost_bot_delivery(tmp_path, monkeypatch)
    try:
        await _drain(owner)
        rows = _rows(owner.db)
        assert rows[head_id]['status'] == 'unknown' and not _copies(rows) and ran == []
    finally:
        store.close_all_db_handles()


def _broken(v1, broken):
    def decide(authority, row):
        if broken == 'refused':
            raise RuntimeStoreError('admission_conflict')
        if broken == 'raises_type_error':
            raise TypeError('unexpected argument')
        return None if broken == 'none' else v1.NotEligible('no_receipt')
    return decide


BROKEN = ['none', 'str_reason', 'refused', 'raises_type_error']


@pytest.mark.asyncio
@pytest.mark.parametrize('broken', BROKEN)
async def test_a_refused_or_broken_recovery_keeps_the_delivery_unknown_never_guessed(tmp_path, monkeypatch, v1, broken):
    """No typed outcome (a contract breach, or a refusal other than a storage fault) may stand for a
    selected answer or an issued retry: nothing is copied, retried or settled; the row stays
    ``unknown`` with a diagnostic (a claim that steps past it keeps later inputs moving)."""
    _contract(monkeypatch, _broken(v1, broken))
    store, owner, head_id, ran = await _lost_bot_delivery(tmp_path, monkeypatch)
    try:
        await _drain(owner)
        rows = _rows(owner.db)
        assert rows[head_id]['status'] == 'unknown'
        assert not _copies(rows) and not [r for r in rows.values() if r['request_id'].endswith(':retry')]
        assert ran == []  # this caller does not step past: the session pauses, as before r2
    finally:
        store.close_all_db_handles()


async def _settle(owner, *, step_past=True):
    from gateway.session_contract import SessionRef
    from gateway.session_unattended_unknown import settle_unattended_unknown
    return await settle_unattended_unknown(owner, SessionRef('p', 's'), step_past=step_past)


def _authority_deferrals(owner, *, accept=True):
    """Recording stand-ins for the authority's ONE deferral owner (RB's ``defer_lost_recovery`` and its
    read-only ``lost_recovery_due``), which this base build's SessionAuthority does not have. ``due``
    is what the authority answers for every deferred row."""
    state = SimpleNamespace(deferred=[], due=False)

    def defer_lost_recovery(ref, row, cause):
        state.deferred.append((ref.session_id, row['admission_id'], cause))
        return accept

    def lost_recovery_due(ref, row):
        return state.due or row['admission_id'] not in {aid for _s, aid, _c in state.deferred}
    owner.defer_lost_recovery, owner.lost_recovery_due = defer_lost_recovery, lost_recovery_due
    return state


def _tail(db):
    """The transcript's last conversational row: (role, display_kind)."""
    rows = [m for m in db.get_messages('s') if m['role'] in ('user', 'assistant')]
    return rows[-1]['role'], rows[-1].get('display_kind')


@pytest.mark.asyncio
async def test_step_past_closes_the_lost_turn_and_defers_a_faulting_recovery(tmp_path, monkeypatch, v1):
    """The claim-loop boundary (``step_past=True``): a storage fault (the receipt file unreadable) is
    attempted once; the lost turn's open user tail gets its hedged transcript boundary -- no answer,
    no result, the admission still ``unknown`` -- and the failure goes to the authority's deferral.
    Not due: Bot Chat is not asked again. Due, fault cleared: settled by its typed outcome."""
    from agent.turn_failure_copy import FAILED_TURN_DISPLAY_KIND
    from gateway.session_results import admission_result
    faults = [OSError('receipt file unreadable')]
    calls = _contract(monkeypatch, _faulting(v1, faults))
    store, owner, head_id, _ran = await _lost_bot_delivery(tmp_path, monkeypatch)
    state = _authority_deferrals(owner)
    try:
        assert _tail(owner.db) == ('user', None)  # the lost turn got as far as its user row
        assert await _settle(owner) is False and len(calls) == 1
        assert [(s, aid) for s, aid, _c in state.deferred] == [('s', head_id)]
        assert 'receipt file unreadable' in state.deferred[0][2]
        assert _rows(owner.db)[head_id]['status'] == 'unknown' and admission_result(owner.db, head_id) is None
        assert _tail(owner.db) == ('assistant', FAILED_TURN_DISPLAY_KIND)  # closed: a later input cannot merge
        boundaries = len(owner.db.get_messages('s'))
        assert await _settle(owner) is False and len(calls) == 1  # not due: Bot Chat is not asked
        state.due = True
        assert await _settle(owner) is True and len(calls) == 2
        rows = _rows(owner.db)
        assert (rows[head_id]['status'], rows[head_id]['outcome']) == ('terminal', 'interrupted')
        assert [r['request_id'] for r in rows.values() if r['status'] == 'queued'] == ['follower', 'bot:key-1:retry']
        assert len(owner.db.get_messages('s')) == boundaries + 1  # the settlement's redelivered notice
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('broken', BROKEN)
async def test_step_past_keeps_a_broken_recovery_unknown_and_deferred(tmp_path, monkeypatch, v1, broken):
    _contract(monkeypatch, _broken(v1, broken))
    store, owner, head_id, _ran = await _lost_bot_delivery(tmp_path, monkeypatch)
    state = _authority_deferrals(owner)
    try:
        assert await _settle(owner) is False
        rows = _rows(owner.db)
        assert rows[head_id]['status'] == 'unknown' and not _copies(rows) and len(rows) == 2
        assert [aid for _s, aid, _c in state.deferred] == [head_id]
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_step_past_already_answered_without_a_captured_final_never_copies(tmp_path, monkeypatch, v1):
    _contract(monkeypatch, lambda authority, row: v1.AlreadyAnswered(row['admission_id']))
    store, owner, head_id, ran = await _lost_bot_delivery(tmp_path, monkeypatch)
    state = _authority_deferrals(owner)
    try:
        assert head_id not in owner.pending_results
        assert await _settle(owner) is True
        rows = _rows(owner.db)
        assert rows[head_id]['status'] == 'terminal' and not _copies(rows) and len(rows) == 2 and ran == []
        assert state.deferred == []
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('blocker', ['managed_worker', 'declined'])
async def test_step_past_never_defers_past_a_turn_it_could_not_close(tmp_path, monkeypatch, v1, blocker):
    """The transcript is closed only when nothing else may write it (a managed worker on the session
    blocks the closure, and nothing is deferred: the open tail keeps the session paused); a deferral
    the authority declines leaves the row ``unknown``, never settled or copied."""
    from agent.turn_failure_copy import FAILED_TURN_DISPLAY_KIND
    _contract(monkeypatch, _faulting(v1, [RuntimeStoreError('storage_unavailable')]))
    store, owner, head_id, _ran = await _lost_bot_delivery(tmp_path, monkeypatch)
    if blocker == 'managed_worker':
        monkeypatch.setattr('hermes_state_runtime_workers.worker_states', lambda conn, session_id: {'w1': 'unknown'})
        # A runtime that tells epochs apart (RB's ``worker_custody``) sees this worker as this epoch's.
        monkeypatch.setattr('hermes_state_runtime_workers.worker_custody',
                            lambda conn, session_id, epoch, stepped=(): 'current', raising=False)
    state = _authority_deferrals(owner, accept=blocker != 'declined')
    try:
        assert await _settle(owner) is False
        rows = _rows(owner.db)
        assert rows[head_id]['status'] == 'unknown' and not _copies(rows)
        if blocker == 'managed_worker':
            assert state.deferred == [] and _tail(owner.db) == ('user', None)
        else:
            assert len(state.deferred) == 1 and _tail(owner.db) == ('assistant', FAILED_TURN_DISPLAY_KIND)
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('custody', ['prior_epoch', 'current'])
async def test_step_past_leaves_a_prior_epoch_workers_turn_to_the_fencing_claim(tmp_path, monkeypatch, v1, custody):
    """UNKNOWN-WORKER-DECISION8713 (i), G34's side. When only a PRIOR owner epoch's workers hold the session,
    the drain defers the faulted recovery WITHOUT writing the boundary: such a worker may still hold a
    writer, so the claim stepping past the row must fence that generation and close the tail in ONE
    transaction (``_close_stepped``). The row stays ``unknown``, nothing is copied or settled, and the
    worker is untouched. This epoch's worker still refuses the deferral (open, not waived)."""
    from gateway.session_unattended_unknown import LostTurnClose, close_lost_bot_turn
    _contract(monkeypatch, _faulting(v1, [RuntimeStoreError('unknown_execution')]))
    store, owner, head_id, _ran = await _lost_bot_delivery(tmp_path, monkeypatch)
    monkeypatch.setattr('hermes_state_runtime_workers.worker_states', lambda conn, session_id: {'unknown'})
    asked = []

    def worker_custody(conn, session_id, epoch, stepped=()):
        # RB's rule links a worker to a stepped row by that row's generation and owner epoch.
        asked.append((session_id, epoch, tuple((r['admission_id'], r['generation'], r['owner_epoch'])
                                               for r in stepped)))
        return custody
    monkeypatch.setattr('hermes_state_runtime_workers.worker_custody', worker_custody, raising=False)
    state = _authority_deferrals(owner)
    try:
        assert await _settle(owner) is False
        rows = _rows(owner.db)
        assert rows[head_id]['status'] == 'unknown' and not _copies(rows) and len(rows) == 2
        assert _tail(owner.db) == ('user', None)  # no boundary written by G34 in either case
        # Asked for the claim that would step past exactly this row, under this owner's epoch.
        head = rows[head_id]
        assert asked and set(asked) == {('s', owner.epoch, ((head_id, head['generation'], head['owner_epoch']),))}
        if custody == 'prior_epoch':
            assert [aid for _s, aid, _c in state.deferred] == [head_id]
            assert close_lost_bot_turn(owner.db, owner.epoch, rows[head_id]) is LostTurnClose.AT_CLAIM
        else:
            assert state.deferred == []
            with pytest.raises(RuntimeStoreError, match='unknown_execution'):
                close_lost_bot_turn(owner.db, owner.epoch, rows[head_id])
    finally:
        store.close_all_db_handles()


def test_a_build_without_epoch_custody_treats_any_live_worker_as_current(tmp_path, monkeypatch):
    """Without the runtime's ``worker_custody`` rule no prior-epoch fence is known: r7's refusal holds."""
    import hermes_state_runtime_workers
    from gateway.session_unattended_unknown import _session_worker_custody
    monkeypatch.delattr(hermes_state_runtime_workers, 'worker_custody', raising=False)
    monkeypatch.setattr(hermes_state_runtime_workers, 'worker_states', lambda conn, session_id: {'registered'})
    assert _session_worker_custody(None, 's', 1, ({'generation': 1, 'owner_epoch': 0},)) == 'current'
    monkeypatch.setattr(hermes_state_runtime_workers, 'worker_states', lambda conn, session_id: set())
    assert _session_worker_custody(None, 's', 1, ({'generation': 1, 'owner_epoch': 0},)) == 'none'


def _park_waiter(owner, admission_id):
    """A process-local waiter parked on the lost row (a ``/v1/runs`` peer or Bot Chat's reply watcher)."""
    waiter = owner.waiters[admission_id] = asyncio.get_running_loop().create_future()
    return waiter


@pytest.mark.asyncio
@pytest.mark.parametrize('outcome', ['retry_repeat', 'already_answered', 'not_eligible'])
async def test_a_settled_lost_delivery_releases_its_parked_waiter(tmp_path, monkeypatch, v1, outcome):
    """RB L2: the owner's resolution does not release the settled row's process-local waiter; G34's
    settlement does, with ``unknown_execution`` (no answer committed), so the waiter re-reads its receipt
    instead of waiting forever. (A newly admitted retry is released by RB's recovery itself.)"""
    decide = {'retry_repeat': _admit_retry(v1, newly_admitted=False),
              'already_answered': lambda authority, row: v1.AlreadyAnswered(row['admission_id']),
              'not_eligible': lambda authority, row: v1.NotEligible(v1.NotEligibleReason.NO_RECEIPT)}[outcome]
    _contract(monkeypatch, decide)
    store, owner, head_id, _ran = await _lost_bot_delivery(tmp_path, monkeypatch)
    try:
        waiter = _park_waiter(owner, head_id)
        await _drain(owner)
        assert _rows(owner.db)[head_id]['status'] == 'terminal'
        assert waiter.done() and isinstance(waiter.exception(), RuntimeStoreError)
        assert waiter.exception().reason == 'unknown_execution' and head_id not in owner.waiters
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_deferred_lost_delivery_keeps_its_waiter_parked(tmp_path, monkeypatch, v1):
    """Deferred is not settled: the waiter stays parked (RB's recovery releases it when it binds the retry)."""
    _contract(monkeypatch, _faulting(v1, [OSError('receipt file unreadable')]))
    store, owner, head_id, _ran = await _lost_bot_delivery(tmp_path, monkeypatch)
    _authority_deferrals(owner)
    try:
        waiter = _park_waiter(owner, head_id)
        assert await _settle(owner) is False
        assert not waiter.done() and owner.waiters[head_id] is waiter
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_settled_lost_message_releases_its_parked_waiter(tmp_path, monkeypatch):
    """The generic path (a lost unattended message copied and settled): its waiter is released too."""
    from tests.gateway.test_unattended_message_redelivery import LOCAL_COMPLETION
    store, runner, head_id, _f = await _lose_head_across_restart(tmp_path, monkeypatch, AUTOMATION, 'proc-1',
                                                                 LOCAL_COMPLETION)
    ran = []
    _recording_executor(monkeypatch, ran)
    owner = await _owner(runner, 'owner-2')
    try:
        # Boot settled it already (no waiter can exist across a restart); lose a live one in this owner.
        assert _rows(owner.db)[head_id]['status'] == 'terminal'
        live_head = admit_session_input(owner.db, epoch=owner.epoch, principal_id=AUTOMATION, session_id='s',
                                        request_id='proc-2', payload={**LOCAL_COMPLETION, 'local_automation_v1': {
                                            'identity': 'proc-2', 'owner': 's'}})
        waiter = _park_waiter(owner, live_head['admission_id'])
        _recording_executor(monkeypatch, ran, lose={live_head['admission_id']})
        await _drain(owner)
        assert _rows(owner.db)[live_head['admission_id']]['status'] == 'terminal'
        assert waiter.done() and waiter.exception().reason == 'unknown_execution'
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_the_owner_stop_fences_a_bot_chat_delivery_unknown_for_its_correlated_recovery(tmp_path, monkeypatch):
    """The graceful-restart interrupt: the owner's real settlement entry (``settle_with_retry``) does
    not settle a Bot Chat delivery (no copy, its partial reply not kept as an answer); it is fenced
    ``unknown`` so a drain's unknown exit (here the next owner's) makes the correlated recovery."""
    from gateway.session_authority import LiveSession
    from gateway.session_contract import SessionRef
    from gateway.session_settlement_recovery import settle_with_retry
    from hermes_state import SessionDB
    from hermes_state_runtime import begin_runtime_epoch, claim_session_input
    from gateway.session_authority import SessionAuthority
    runner = SimpleNamespace(_draining=False, _running=True, _restart_requested=True)
    db = SessionDB(db_path=tmp_path / 'state.db')
    db.create_session('s', source='test')
    epoch = begin_runtime_epoch(db, instance_id='owner')
    authority = SessionAuthority(runner, profile_id='owned', instance_id='owner', db=db, epoch=epoch)
    live = authority.sessions['s'] = LiveSession(None, 'route')
    ref = SessionRef('owned', 's')
    admit_session_input(db, epoch=epoch, principal_id=AUTOMATION, session_id='s', request_id='bot:key-1', payload=BOT_CHAT)
    row = claim_session_input(db, epoch=epoch, session_id='s')
    authority._stamp_claim(ref, live, row)
    result = {'final_response': 'partial reply', 'messages': [], 'interrupted': True, 'completed': False,
              'interrupt_message': 'Gateway restarting'}
    captured = authority.pending_results[row['admission_id']] = {'result': result, 'usage': {}}
    settlement = {}
    with db:
        await settle_with_retry(authority, live, ref, row, 'partial reply', 'interrupted', captured, settlement)
        assert 'settled' not in settlement and row['admission_id'] not in authority.pending_results
        rows = _rows(db)
        assert rows[row['admission_id']]['status'] == 'unknown' and len(rows) == 1
