"""A managed worker's turn lease survives its periodic refresh (the store is the agent's session_db)."""
import time
from types import SimpleNamespace

import pytest

from agent.runtime_session_store import RuntimeSessionStore
from agent.turn_facade_lease import LEASE_TTL_SECONDS, DurableTurnLease


def test_managed_worker_turn_survives_lease_refresh_tick(tmp_path):
    sent = []

    def rpc(method, **params):
        sent.append((method, params['operation'], params['payload']))
        return {'value': True}

    store = RuntimeSessionStore(rpc, {'session_id': 's'}, tmp_path / 'private')
    interrupts = []
    agent = SimpleNamespace(session_id='s', interrupt=lambda message, **kwargs: interrupts.append(message))
    lease = DurableTurnLease(agent, store, 's', 'holder', expires_at=time.time() + LEASE_TTL_SECONDS)
    lease.turn_active = True
    try:
        before = lease._authority_deadline
        assert lease.refresh_tick() is None
        assert interrupts == [] and lease.interrupt_message is None
        assert sent == [('worker.persist', 'turn.renew', {'holder': 'holder', 'ttl_seconds': LEASE_TTL_SECONDS})]
        assert lease._authority_deadline >= before
    finally:
        store.close()


def _owner(replies):
    """A fake owner answering ``worker.persist`` from ``replies`` in order (an exception is raised)."""
    sent = []

    def rpc(method, **params):
        sent.append((params['sequence'], params['operation']))
        reply = replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply

    return rpc, sent


def _leased(store):
    interrupts = []
    agent = SimpleNamespace(session_id='s', interrupt=lambda message, **kwargs: interrupts.append(message))
    lease = DurableTurnLease(agent, store, 's', 'holder', expires_at=time.time() + LEASE_TTL_SECONDS)
    lease.turn_active = True
    return lease, interrupts


def _no_pause(monkeypatch):
    import agent.runtime_session_store as module
    monkeypatch.setattr(module, '_CONTENTION_RESEND_PAUSE_S', 0.0)


def test_a_writer_mutex_timeout_is_resent_within_the_lease_not_an_interrupt(tmp_path, monkeypatch):
    """The owner's writer stalled past its patience (``cause: locked``): the refresh resends the same
    entry while the lease holds and the turn keeps running."""
    from agent.runtime_session_store import WorkerStoreContention
    _no_pause(monkeypatch)
    contended = WorkerStoreContention('storage_unavailable')
    rpc, sent = _owner([contended, contended, {'value': True}])
    store = RuntimeSessionStore(rpc, {'session_id': 's'}, tmp_path / 'private')
    lease, interrupts = _leased(store)
    try:
        assert lease.refresh_tick() is None
        assert interrupts == [] and lease.interrupt_message is None
        assert sent == [(1, 'turn.renew')] * 3  # one entry, resent under its own sequence
        assert store.failure is None and store.journal['pending'] == []
    finally:
        store.close()


def test_a_real_storage_failure_still_interrupts_the_turn(tmp_path, monkeypatch):
    """A bare ``storage_unavailable`` (unwritable disk, corruption) is not contention: no resend, the
    refresh stops the turn as before."""
    from agent.runtime_session_store import WorkerPersistenceError
    _no_pause(monkeypatch)
    rpc, sent = _owner([WorkerPersistenceError('storage_unavailable')])
    store = RuntimeSessionStore(rpc, {'session_id': 's'}, tmp_path / 'private')
    lease, interrupts = _leased(store)
    try:
        assert lease.refresh_tick() is False
        assert interrupts == ['Session turn lease could not be refreshed; stopping to protect the transcript.']
        assert sent == [(1, 'turn.renew')]
    finally:
        store._outbox_owner.close()


def test_contention_past_the_lease_authority_stops_the_turn(tmp_path, monkeypatch):
    """Resends never run past the authority the lease holds: once it is spent the turn stops."""
    import agent.runtime_session_store as module
    from agent.runtime_session_store import WorkerStoreContention
    monkeypatch.setattr(module, '_CONTENTION_RESEND_PAUSE_S', 0.1)
    rpc, sent = _owner([WorkerStoreContention('storage_unavailable')] * 50)
    store = RuntimeSessionStore(rpc, {'session_id': 's'}, tmp_path / 'private')
    lease, interrupts = _leased(store)
    lease._authority_deadline = time.time() + 2.5  # resends may start for about half a second more
    lease.refresh_interval = 60.0
    try:
        assert lease.refresh_tick() is False
        assert interrupts == ['Session turn lease could not be refreshed; stopping to protect the transcript.']
        assert 1 < len(sent) < 10 and set(sent) == {(1, 'turn.renew')}
    finally:
        store._outbox_owner.close()


def test_a_transcript_save_hitting_contention_is_resent_within_the_lease(tmp_path, monkeypatch):
    """A transcript append refused on writer contention lands on a resend of the same entry (one receipt,
    no duplicate) and the caller gets its annotations; no session_persistence_failed."""
    from agent.runtime_session_store import WorkerStoreContention
    _no_pause(monkeypatch)
    rpc, sent = _owner([WorkerStoreContention('storage_unavailable'),
                        {'count': 1, 'annotations': [{'_row_id': 7}]}])
    store = RuntimeSessionStore(rpc, {'session_id': 's'}, tmp_path / 'private')
    lease, _ = _leased(store)
    try:
        rows = [{'role': 'assistant', 'content': 'saved'}]
        assert store.append_messages_batch('s', rows, turn_lease_holder='holder') == 1
        assert rows[0]['_row_id'] == 7
        assert sent == [(1, 'transcript.append'), (1, 'transcript.append')]
        assert store.failure is None
    finally:
        store.close()


def test_without_a_lease_contention_is_typed_and_an_identical_retry_resends_the_pending_entry(tmp_path):
    """Outside a turn (the turn-lease wait) the refusal is raised as contention; the waiter's identical
    retry resends the pending entry instead of failing on it, and a different request still refuses."""
    from agent.runtime_session_store import WorkerPersistenceError, WorkerStoreContention
    from storage_errors import is_lock_contention
    rpc, sent = _owner([WorkerStoreContention('storage_unavailable'), {'value': True}])
    store = RuntimeSessionStore(rpc, {'session_id': 's'}, tmp_path / 'private')
    try:
        with pytest.raises(WorkerStoreContention) as refused:
            store.try_acquire_session_turn_lease('s', 'holder')
        assert is_lock_contention(refused.value)
        with pytest.raises(WorkerPersistenceError, match='storage_unavailable'):
            store.queue_token_counts('s', input_tokens=1)
        assert store.try_acquire_session_turn_lease('s', 'holder') is True
        assert sent == [(1, 'turn.acquire'), (1, 'turn.acquire')]
    finally:
        store.close()
