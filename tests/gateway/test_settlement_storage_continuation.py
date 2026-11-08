"""G3A-SETTLEMENT-STORAGE-01: a committed recovery copy keeps its continuation when the lost row's
terminal resolution fails on storage.

Eric's controlling instruction (t_034a540c, ERIC-AT-LEAST-ONCE-VERBATIM.md): every message is delivered
at least once, duplicates are accepted, and one uncertain message never strands the ones behind it.

A lost unattended message A (its user tail persisted, its turn fenced ``unknown``) has a later message B
queued behind it. The drain commits A's copy (or Bot Chat's retry), then the original's terminal
resolution (``resolve_unknown_as_owner``, whose same-transaction transcript write is
``gateway.session_results.close_discarded_turn``) fails on storage. While the owner serves, that
resolution is retried in place, so once storage returns B and A's copy execute and the original settles,
with no new input, wake or restart (one ``_schedule``, the test's first drain). An owner ending during the
fault leaves the original ``unknown`` with its copy kept for its successor; a refusal other than
``storage_unavailable`` (a fence) keeps its existing behaviour.

Real ``SessionStore`` SQLite, real owner epochs, real drain and resolution; only the turn executor is a
recorder, Bot Chat's recovery a typed stand-in, and the terminal write fails a set number of times.
"""
import asyncio

import pytest

from gateway.session_contract import SessionRef, Submission
from gateway.session_controls import AuthorityConnection
from hermes_state_runtime import RuntimeStoreError, admit_session_input
from tests.gateway.test_bot_delivery_correlated_recovery import (
    _admit_retry, _authority_deferrals, _claim_steps_past, _contract, _copies, _lost_bot_delivery, _settle,
)
from tests.gateway.test_unattended_message_redelivery import (
    MESSAGES, Peer, _drain, _lose_head_across_restart, _owner, _recording_executor, _rows, _store,
)

pytest_plugins = ("tests.gateway.test_bot_delivery_correlated_recovery",)  # the ``v1`` fixture

STORAGE_FAULTS = {'os-error': lambda: OSError('disk I/O error'),
                  'storage-unavailable': lambda: RuntimeStoreError('storage_unavailable')}


@pytest.fixture(autouse=True)
def _fast_backoff(monkeypatch):
    import gateway.session_unattended_unknown as unattended
    monkeypatch.setattr(unattended, '_OWED_RETRY_MIN_S', 0.01)
    monkeypatch.setattr(unattended, '_OWED_RETRY_MAX_S', 0.02)


def _failing_terminal_write(monkeypatch, admission_id, faults, before=None):
    """The terminal resolution of ``admission_id`` (still ``unknown``) raises each of ``faults`` once, then
    writes. ``before()`` runs just before a fault. Returns the list of attempts."""
    import gateway.session_results as results
    real, attempts = results.close_discarded_turn, []

    def close(db, conn, lost, *args, **kwargs):
        if lost['admission_id'] == admission_id and lost['status'] == 'unknown':
            attempts.append(admission_id)
            if faults:
                if before is not None:
                    before()
                raise faults.pop(0)
        return real(db, conn, lost, *args, **kwargs)
    monkeypatch.setattr(results, 'close_discarded_turn', close)
    return attempts


async def _live_owner_loses_a_with_b_behind(tmp_path, monkeypatch):
    """Owner 1 admits automation message A, then a person's B; A's managed worker dies after A's user
    row is written (fenced ``unknown`` under the live owner). Nothing has drained yet."""
    import gateway.session_finite as finite
    store, runner = _store(tmp_path, monkeypatch)
    owner = await _owner(runner, 'owner-1')
    owner._schedule = lambda ref: None
    principal, request_id, payload = MESSAGES['native_wake']
    a = admit_session_input(owner.db, epoch=owner.epoch, principal_id=principal, session_id='s',
                            request_id=request_id, payload=payload)
    actor = AuthorityConnection(owner, Peer(), {'user_id': 'human'}).actor
    b = await owner.submit(actor, Submission('follower', SessionRef('p', 's'), {'text': 'FOLLOWER'}, 'queue'))
    del owner._schedule
    ran = []
    _recording_executor(monkeypatch, ran, lose={a['admission_id']})
    inner = finite.execute_finite_admission

    async def execute(authority, ref, row):
        if row['admission_id'] == a['admission_id']:
            await asyncio.to_thread(authority.db.append_message, 's', 'user', payload['text'])
        return await inner(authority, ref, row)
    monkeypatch.setattr(finite, 'execute_finite_admission', execute)
    copy_request = f"{request_id}|recovered:{a['admission_id']}"
    return store, runner, owner, a['admission_id'], b.admission_id, copy_request, ran


@pytest.mark.asyncio
@pytest.mark.parametrize('fault', sorted(STORAGE_FAULTS))
async def test_a_failed_terminal_write_after_the_copy_still_runs_the_copy_and_the_later_message(
        tmp_path, monkeypatch, fault):
    store, _runner, owner, a_id, b_id, copy_request, ran = await _live_owner_loses_a_with_b_behind(tmp_path, monkeypatch)
    attempts = _failing_terminal_write(monkeypatch, a_id, [STORAGE_FAULTS[fault](), STORAGE_FAULTS[fault]()])
    try:
        await _drain(owner)  # the only wake: no later input, reconnect or restart
        assert owner.sessions['s'].task.exception() is None
        assert attempts == [a_id] * 3  # two faults, then the write that landed
        assert [(r, p['text']) for _pr, r, p in ran] == [('follower', 'FOLLOWER'), (copy_request, 'WAKE')]
        rows = _rows(owner.db)
        assert (rows[a_id]['status'], rows[a_id]['outcome']) == ('terminal', 'interrupted')
        (copy,) = _copies(rows)
        assert copy['status'] == rows[b_id]['status'] == 'terminal'
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_an_owner_ending_during_the_terminal_write_fault_leaves_a_unknown_with_its_copy_for_the_successor(
        tmp_path, monkeypatch):
    store, runner, owner, a_id, b_id, copy_request, ran = await _live_owner_loses_a_with_b_behind(tmp_path, monkeypatch)

    def owner_stops():
        runner._draining = True
    attempts = _failing_terminal_write(monkeypatch, a_id, [OSError('disk I/O error')], before=owner_stops)
    try:
        await _drain(owner)
        assert attempts == [a_id]  # not retried by an ending owner
        rows = _rows(owner.db)
        assert rows[a_id]['status'] == 'unknown'
        (copy,) = _copies(rows)
        assert copy['status'] == rows[b_id]['status'] == 'queued' and ran == []
        # The successor's boot settles A (its copy already there: none added) and delivers B and the copy.
        runner._draining = False
        successor = await _owner(runner, 'owner-2')
        rows = _rows(successor.db)
        assert rows[a_id]['status'] == 'terminal' and len(_copies(rows)) == 1
        await _drain(successor)
        assert [r for _pr, r, _p in ran] == ['follower', copy_request]
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_fenced_terminal_write_keeps_its_refusal_and_is_not_retried(tmp_path, monkeypatch):
    """A refusal other than ``storage_unavailable`` is not a storage outage: unchanged, A stays ``unknown``
    (its copy kept) and the session pauses; nothing retries it."""
    store, _runner, owner, a_id, b_id, _copy_request, ran = await _live_owner_loses_a_with_b_behind(tmp_path, monkeypatch)
    attempts = _failing_terminal_write(monkeypatch, a_id, [RuntimeStoreError('stale_generation')])
    try:
        await _drain(owner)
        assert owner.sessions['s'].task.exception() is None
        assert attempts == [a_id]
        rows = _rows(owner.db)
        assert rows[a_id]['status'] == 'unknown'
        (copy,) = _copies(rows)
        assert copy['status'] == rows[b_id]['status'] == 'queued' and ran == []
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('fault', ['os-error', 'storage-unavailable'])
async def test_a_failed_terminal_write_at_boot_leaves_the_copy_and_the_first_drain_settles_it(
        tmp_path, monkeypatch, fault):
    """Boot recovery: the copy is committed, the terminal write fails; the row stays ``unknown`` for the
    drain (boot does not fail), which settles it and delivers the follower and the copy."""
    principal, request_id, payload = MESSAGES['local_completion']
    store, runner, head_id, follower_id = await _lose_head_across_restart(tmp_path, monkeypatch, principal,
                                                                          request_id, payload)
    ran = []
    _recording_executor(monkeypatch, ran)
    attempts = _failing_terminal_write(monkeypatch, head_id, [STORAGE_FAULTS[fault]()])
    try:
        second = await _owner(runner, 'owner-2')
        rows = _rows(second.db)
        assert rows[head_id]['status'] == 'unknown' and [c['status'] for c in _copies(rows)] == ['queued']
        await _drain(second)
        assert attempts == [head_id] * 2
        assert [r for _pr, r, _p in ran] == ['follower', f'{request_id}|recovered:{head_id}']
        rows = _rows(second.db)
        assert rows[head_id]['status'] == rows[follower_id]['status'] == 'terminal' and len(_copies(rows)) == 1
    finally:
        store.close_all_db_handles()


# The correlated (Bot Chat) boundary: the terminal resolution AFTER Bot Chat's disposition.

def _disposition(v1, name):
    return {'retry_admitted': _admit_retry(v1),
            'already_answered': lambda authority, row: v1.AlreadyAnswered(row['admission_id']),
            'not_eligible': lambda authority, row: v1.NotEligible(v1.NotEligibleReason.NO_RECEIPT)}[name]


def _expected_runs(name, head_id):
    return {'retry_admitted': ['follower', 'bot:key-1:retry'], 'already_answered': ['follower'],
            'not_eligible': ['follower', f'bot:key-1|recovered:{head_id}']}[name]


@pytest.mark.asyncio
@pytest.mark.parametrize('fault', ['os-error', 'storage-unavailable'])
@pytest.mark.parametrize('name', ['retry_admitted', 'already_answered', 'not_eligible'])
async def test_a_failed_terminal_write_after_bot_chats_disposition_still_delivers(tmp_path, monkeypatch, v1,
                                                                                  name, fault):
    calls = _contract(monkeypatch, _disposition(v1, name))
    store, owner, head_id, ran = await _lost_bot_delivery(tmp_path, monkeypatch)
    attempts = _failing_terminal_write(monkeypatch, head_id, [STORAGE_FAULTS[fault](), STORAGE_FAULTS[fault]()])
    try:
        await _drain(owner)  # the only wake
        assert owner.sessions['s'].task.exception() is None
        assert attempts == [head_id] * 3 and len(calls) == 1  # the resolution is retried, not the recovery
        assert [r for _p, r, _pl in ran] == _expected_runs(name, head_id)
        rows = _rows(owner.db)
        assert (rows[head_id]['status'], rows[head_id]['outcome']) == ('terminal', 'interrupted')
        assert all(r['status'] == 'terminal' for r in rows.values())
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_an_owner_ending_during_the_bot_chat_terminal_write_fault_leaves_it_to_the_successor(
        tmp_path, monkeypatch, v1):
    _contract(monkeypatch, _admit_retry(v1))
    store, owner, head_id, ran = await _lost_bot_delivery(tmp_path, monkeypatch)

    def owner_stops():
        owner.runner._draining = True
    attempts = _failing_terminal_write(monkeypatch, head_id, [OSError('disk I/O error')], before=owner_stops)
    try:
        await _drain(owner)
        assert attempts == [head_id]
        rows = _rows(owner.db)
        (retry,) = [r for r in rows.values() if r['request_id'] == 'bot:key-1:retry']
        assert rows[head_id]['status'] == 'unknown' and retry['status'] == 'queued' and ran == []
        owner.runner._draining = False
        successor = await _owner(owner.runner, 'owner-3')
        await _drain(successor)
        assert [r for _p, r, _pl in ran] == ['follower', 'bot:key-1:retry']
        rows = _rows(successor.db)
        assert rows[head_id]['status'] == 'terminal'
        assert len([r for r in rows.values() if r['request_id'] == 'bot:key-1:retry']) == 1
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_fenced_bot_chat_terminal_write_keeps_its_refusal(tmp_path, monkeypatch, v1):
    _contract(monkeypatch, _admit_retry(v1))
    store, owner, head_id, ran = await _lost_bot_delivery(tmp_path, monkeypatch)
    attempts = _failing_terminal_write(monkeypatch, head_id, [RuntimeStoreError('stale_generation')])
    try:
        await _drain(owner)
        # The fenced resolution is never retried. Where the claim steps past (RB's H), the refusal is
        # deferred, and the deferral first closes the lost turn's transcript (``close_lost_bot_turn``):
        # that idempotent boundary is the one further ``close_discarded_turn`` call, not a retry.
        assert attempts == [head_id] * (2 if _claim_steps_past() else 1) and ran == []
        assert _rows(owner.db)[head_id]['status'] == 'unknown'
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('fault', ['os-error', 'storage-unavailable'])
async def test_step_past_retries_the_terminal_write_storage_fault_in_place(tmp_path, monkeypatch, v1, fault):
    """The claim that steps past its deferrals: Bot Chat's retry is bound, so a storage fault of the
    terminal write is retried in place until it lands (not deferred, not raised)."""
    calls = _contract(monkeypatch, _admit_retry(v1))
    store, owner, head_id, _ran = await _lost_bot_delivery(tmp_path, monkeypatch)
    state = _authority_deferrals(owner)
    attempts = _failing_terminal_write(monkeypatch, head_id, [STORAGE_FAULTS[fault]()])
    try:
        assert await _settle(owner) is True
        assert attempts == [head_id] * 2 and len(calls) == 1 and state.deferred == []
        assert _rows(owner.db)[head_id]['status'] == 'terminal'
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_step_past_still_defers_a_fenced_terminal_write(tmp_path, monkeypatch, v1):
    _contract(monkeypatch, _admit_retry(v1))
    store, owner, head_id, _ran = await _lost_bot_delivery(tmp_path, monkeypatch)
    state = _authority_deferrals(owner)
    _failing_terminal_write(monkeypatch, head_id, [RuntimeStoreError('stale_generation')])
    try:
        assert await _settle(owner) is False
        assert [(aid, cause) for _s, aid, cause in state.deferred] == [
            (head_id, 'settlement refused (stale_generation)')]
        assert _rows(owner.db)[head_id]['status'] == 'unknown'
    finally:
        store.close_all_db_handles()
