"""The fork's runtime-authority semantics on the SQLite admission ledger and worker executions.

At-least-once delivery (a person's lost turn that reached no tool is queued again), a follower claimed past an
unknown head, steering transfers queued again unless confirmed consumed, the Kanban owner-restart cause, one worker
reservation per claim, and child ancestry from stored rows only.
"""
import json

import pytest

from persistence.authority.admissions import TurnBoundary
from persistence.authority.vocabulary import ADMISSION_QUEUE_MAX, OWNER_RESTART
from persistence.conversation.sessions import NewSession
from persistence.core.errors import AuthorityRefusal
from persistence.workers.vocabulary import WorkerOwnershipConflict
from tests.fixtures.storage_seed import seed_messages

_TOOL = {'role': 'tool', 'content': 'done', 'tool_call_id': 'c1', 'tool_name': 'terminal'}


def _store(store):
    store.sessions.create(NewSession(session_id='s', source='test'))
    return store


def _admit(store, epoch, request_id, payload=None, principal_id='human'):
    record, _ = store.admissions.admit(epoch=epoch, principal_id=principal_id, session_id='s', request_id=request_id,
                                       payload=payload or {'text': request_id})
    return record


def _status(store, admission_id):
    record = store.admissions.get(admission_id=admission_id)
    return record.status, record.outcome


def _active_tail(store):
    return store.holder()._conn.execute(
        "SELECT role, content, display_kind FROM messages WHERE session_id='s' AND active=1 "
        "AND role NOT IN ('session_meta','system') ORDER BY id DESC LIMIT 1").fetchone()


def _new_owner(store, name):
    epoch = store.runtime.begin_epoch(instance_id=name)
    store.admissions.recover(epoch=epoch)
    return epoch


def test_a_follower_runs_past_an_unknown_head_and_closes_its_open_tool_tail(store):
    store = _store(store)
    epoch = store.runtime.begin_epoch(instance_id='one')
    head, follower = _admit(store, epoch, 'head'), _admit(store, epoch, 'follower')
    assert store.admissions.claim(epoch=epoch, session_id='s').admission_id == head.admission_id
    seed_messages(store, 's', {'role': 'user', 'content': 'HEAD'}, _TOOL)
    epoch = _new_owner(store, 'two')
    # The head ran a tool: never run again, it stays unknown and is owed nothing.
    assert _status(store, head.admission_id) == ('unknown', None)
    assert store.admissions.owes_redelivery(admission_id=head.admission_id) is False
    claimed = store.admissions.claim(epoch=epoch, session_id='s')
    assert claimed.admission_id == follower.admission_id
    assert _status(store, head.admission_id) == ('unknown', None)
    # The lost turn's trailing tool row was an open tail: the claim's own write closed it.
    role, _content, kind = _active_tail(store)
    assert (role, kind) == ('assistant', 'failed_turn')


def test_a_lost_turn_that_ran_no_tool_is_queued_again_at_boot(store):
    store = _store(store)
    epoch = store.runtime.begin_epoch(instance_id='one')
    head = _admit(store, epoch, 'head')
    first = store.admissions.claim(epoch=epoch, session_id='s')
    seed_messages(store, 's', {'role': 'user', 'content': 'HEAD'})
    epoch = _new_owner(store, 'two')
    assert _status(store, head.admission_id) == ('unknown', None)
    assert store.admissions.owes_redelivery(admission_id=head.admission_id) is True
    assert store.admissions.redeliver_recovered(epoch=epoch, notice='RUNS AGAIN') == 1
    assert _status(store, head.admission_id) == ('queued', None)
    assert _active_tail(store)[1] == 'RUNS AGAIN'
    again = store.admissions.claim(epoch=epoch, session_id='s')
    assert again.admission_id == head.admission_id and again.generation > first.generation
    assert store.admissions.redeliver_recovered(epoch=epoch, notice='RUNS AGAIN') == 0


def test_an_automation_turn_is_never_queued_again(store):
    store = _store(store)
    epoch = store.runtime.begin_epoch(instance_id='one')
    card = _admit(store, epoch, 'card', {'text': 'work', 'kanban_card_v1': {'task_id': 't'}})
    store.admissions.claim(epoch=epoch, session_id='s')
    epoch = _new_owner(store, 'two')
    # A card attempt its owner left running carries the owner-restart cause, committed with the fence.
    assert _status(store, card.admission_id) == ('unknown', OWNER_RESTART)
    assert store.admissions.redeliver_recovered(epoch=epoch, notice='N') == 0


@pytest.mark.parametrize('tool_step', [False, True])
def test_an_owner_stop_settlement_owes_the_redelivery_in_its_own_write(store, tool_step):
    store = _store(store)
    epoch = store.runtime.begin_epoch(instance_id='one')
    head = _admit(store, epoch, 'head')
    claimed = store.admissions.claim(epoch=epoch, session_id='s')
    seed_messages(store, 's', {'role': 'user', 'content': 'HEAD'}, *([_TOOL] if tool_step else []))
    store.admissions.settle(epoch=epoch, admission_id=head.admission_id, generation=claimed.generation,
                            outcome='interrupted', boundary=TurnBoundary(notice='STOPPED', redelivery_notice='AGAIN'))
    assert store.admissions.owes_redelivery(admission_id=head.admission_id) is (not tool_step)
    assert _active_tail(store)[1] == ('STOPPED' if tool_step else 'AGAIN')
    epoch = _new_owner(store, 'two')
    assert store.admissions.redeliver_recovered(epoch=epoch, notice='N') == (0 if tool_step else 1)
    assert _status(store, head.admission_id) == (('terminal', 'interrupted') if tool_step else ('queued', None))


def test_a_failed_settlement_fence_keeps_the_owner_stop_redelivery(store):
    store = _store(store)
    epoch = store.runtime.begin_epoch(instance_id='one')
    head = _admit(store, epoch, 'head')
    claimed = store.admissions.claim(epoch=epoch, session_id='s')
    assert store.admissions.mark_unknown(epoch=epoch, admission_id=head.admission_id, generation=claimed.generation,
                                         owe_redelivery=True) == 'unknown'
    assert store.admissions.owes_redelivery(admission_id=head.admission_id) is True


def test_an_unconfirmed_steer_is_queued_again_after_an_owner_restart(store):
    store = _store(store)
    epoch = store.runtime.begin_epoch(instance_id='one')
    _admit(store, epoch, 'head')
    unconfirmed, confirmed = _admit(store, epoch, 'b'), _admit(store, epoch, 'c')
    claimed = store.admissions.claim(epoch=epoch, session_id='s')
    for row in (unconfirmed, confirmed):
        store.admissions.steer(epoch=epoch, admission_id=row.admission_id, generation=claimed.generation)
    assert store.admissions.confirm_steer(epoch=epoch, admission_id=confirmed.admission_id,
                                          generation=claimed.generation) is True
    assert store.admissions.confirm_steer(epoch=epoch, admission_id=confirmed.admission_id,
                                          generation=claimed.generation + 1) is False
    _new_owner(store, 'two')
    assert _status(store, unconfirmed.admission_id) == ('queued', None)
    assert _status(store, confirmed.admission_id) == ('terminal', 'interrupted')


def test_settle_transfers_settles_a_fenced_claims_transfers_in_their_own_write(store):
    store = _store(store)
    epoch = store.runtime.begin_epoch(instance_id='one')
    _admit(store, epoch, 'head')
    undelivered, delivered = _admit(store, epoch, 'b'), _admit(store, epoch, 'c')
    claimed = store.admissions.claim(epoch=epoch, session_id='s')
    for row in (undelivered, delivered):
        store.admissions.steer(epoch=epoch, admission_id=row.admission_id, generation=claimed.generation)
    store.admissions.settle_transfers(epoch=epoch, generation=claimed.generation, outcome='unknown',
                                      transfers={undelivered.admission_id: False, delivered.admission_id: True})
    assert _status(store, undelivered.admission_id) == ('queued', None)
    assert _status(store, delivered.admission_id) == ('terminal', 'interrupted')


def test_a_replacement_of_a_full_queue_needs_only_the_room_it_leaves(store):
    store = _store(store)
    epoch = store.runtime.begin_epoch(instance_id='one')
    rows = [_admit(store, epoch, f'r{i}') for i in range(ADMISSION_QUEUE_MAX)]
    with pytest.raises(AuthorityRefusal) as exc:
        _admit(store, epoch, 'over')
    assert exc.value.reason == 'queue_full'
    record, created = store.admissions.admit(epoch=epoch, principal_id='human', session_id='s', request_id='fold',
                                             payload={'text': 'fold'}, supersedes=rows[-1].admission_id)
    assert created and _status(store, rows[-1].admission_id) == ('terminal', 'cancelled')


def _reserve(store, epoch, admission_id):
    return store.worker_executions.reserve_for_admission(
        epoch=epoch, admission_id=admission_id, principal_id='human', profile_id='p', pid=4242, birth=1.0,
        secret='s' * 32, owner=None)


def test_a_rerun_of_a_lost_turn_reserves_its_own_claim_scoped_worker(store):
    from persistence.sqlite.workers._admission_workers import admission_worker_rows
    store = _store(store)
    epoch = store.runtime.begin_epoch(instance_id='one')
    head = _admit(store, epoch, 'head')
    first = store.admissions.claim(epoch=epoch, session_id='s')
    scope = _reserve(store, epoch, head.admission_id)
    assert scope.execution_id == 'admission-worker:' + head.admission_id
    with pytest.raises(AuthorityRefusal) as exc:  # one execution per claim
        _reserve(store, epoch, head.admission_id)
    assert exc.value.reason == 'admission_conflict'
    store.worker_executions.lose_reservation(epoch=epoch, admission_id=head.admission_id,
                                             execution_id=scope.execution_id, generation=first.generation)
    # The lost turn reached no tool and its worker is terminal: the next boot queues it again.
    store.holder()._execute_write(lambda conn: conn.execute(
        'INSERT OR REPLACE INTO state_meta(key,value) VALUES(?,?)',
        ('gateway.admission.redeliver.v1.' + head.admission_id,
         json.dumps({'epoch': epoch, 'generation': first.generation, 'status': 'unknown'}))))
    epoch = _new_owner(store, 'two')
    assert store.admissions.redeliver_recovered(epoch=epoch, notice='N') == 1
    again = store.admissions.claim(epoch=epoch, session_id='s')
    rerun = _reserve(store, epoch, head.admission_id)
    assert rerun.execution_id == f'admission-worker:{head.admission_id}:g{again.generation}'
    with store.holder()._read_ctx() as conn:
        assert sorted(row[0] for row in admission_worker_rows(conn, head.admission_id)) == sorted(
            [scope.execution_id, rerun.execution_id])


def test_an_unreadable_claim_link_is_a_worker_ownership_conflict(store):
    from persistence.sqlite.workers._admission_workers import admission_worker_rows
    store = _store(store)
    store.holder()._execute_write(lambda conn: conn.execute(
        "INSERT INTO state_meta(key,value) VALUES('gateway.admission_worker_claims.v1.x', 'not json')"))
    with store.holder()._read_ctx() as conn, pytest.raises(WorkerOwnershipConflict) as exc:
        admission_worker_rows(conn, 'x')
    assert exc.value.reason == 'admission_conflict' and exc.value.field == 'worker_ownership'


def test_a_lost_card_worker_of_an_ending_owner_records_the_restart_cause(store):
    store = _store(store)
    epoch = store.runtime.begin_epoch(instance_id='one')
    card = _admit(store, epoch, 'card', {'text': 'work', 'kanban_card_v1': {'task_id': 't'}})
    claimed = store.admissions.claim(epoch=epoch, session_id='s')
    scope = _reserve(store, epoch, card.admission_id)
    store.worker_executions.lose_reservation(epoch=epoch, admission_id=card.admission_id,
                                             execution_id=scope.execution_id, generation=claimed.generation,
                                             owner_restart=True)
    assert _status(store, card.admission_id) == ('unknown', OWNER_RESTART)


def test_a_child_root_is_read_from_stored_rows_never_from_its_spelling(store):
    store = _store(store)
    store.sessions.create(NewSession(session_id='c', source='subagent'))

    def seed(conn):
        for execution_id, session_id, kind in (('compute/child:opaque', 's', 'compute'),
                                               ('compute/child:opaque/child:k1', 'c', 'child'),
                                               ('gone/child:k2', 'c', 'child')):
            conn.execute("INSERT INTO worker_executions(execution_id,session_id,kind,owner_epoch,generation,status,"
                         "adoption_digest) VALUES(?,?,?,1,0,'running','d')", (execution_id, session_id, kind))
    store.holder()._execute_write(seed)
    workers = store.worker_executions
    assert workers.execution_root_session(execution_id='compute/child:opaque') == 's'
    assert workers.execution_root_session(execution_id='compute/child:opaque/child:k1') == 's'
    with pytest.raises(AuthorityRefusal) as exc:  # its parent row is missing: no provable root
        workers.execution_root_session(execution_id='gone/child:k2')
    assert exc.value.reason == 'admission_conflict'


def test_an_owed_redelivery_holds_its_media(store, tmp_path):
    store = _store(store)
    epoch = store.runtime.begin_epoch(instance_id='one')
    media = [{'path': str(tmp_path / 'a.png'), 'sha256': 'f' * 64}]
    head = _admit(store, epoch, 'head', {'text': 'look', 'attachments_v1': {'media': media}})
    claimed = store.admissions.claim(epoch=epoch, session_id='s')
    store.admissions.settle(epoch=epoch, admission_id=head.admission_id, generation=claimed.generation,
                            outcome='interrupted', boundary=TurnBoundary(notice='STOPPED', redelivery_notice='AGAIN'))
    held = store.admissions.unheld_media(media, after_id=0, retain_history=False, media_root=str(tmp_path))
    assert held.candidates == () and media[0]['path'] in held.held
