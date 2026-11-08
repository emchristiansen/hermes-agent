"""G3: a lost unattended MESSAGE is delivered at least once; a scheduler-owned execution is not re-run.

Eric's controlling instruction (t_034a540c, ERIC-AT-LEAST-ONCE-VERBATIM.md): every message is delivered
at least once, duplicates are accepted, and one uncertain message never strands the ones behind it.

A process completion, heartbeat, wake, Bot Chat delivery or webhook event whose turn was lost (fenced
``unknown`` across an owner restart or a lost managed worker, or interrupted by the owner's own
stop) gets a copy queued at its session's FIFO tail: same principal, target, lineage and payload,
request id ``<root>|recovered:<lost admission>`` (a Bot Chat delivery: its derived retry ``bot:<key>:retry``,
which its receipt follows). Inputs already queued behind it run first. A cron
run (the scheduler's execution) and a Kanban card attempt (OWNER_RESTART) are never copied.

Real ``SessionStore`` SQLite and real owner epochs; only the turn executor is a recorder.
"""
import queue
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.session import SessionSource, SessionStore
from gateway.session_authority import LiveSession, initialize_session_authority
from gateway.session_contract import SessionRef, Submission
from gateway.session_controls import AuthorityConnection
from hermes_state_keys import CRON_PRINCIPAL_ID
from hermes_state_runtime import admit_session_input, claim_session_input, list_session_admissions
from tests.waiting import async_wait_until

AUTOMATION = 'automation:agent:main:telegram:dm:g34'
LOCAL_COMPLETION = {'text': 'PROCESS DONE', 'local_automation_v1': {'identity': 'proc-1', 'owner': 's'}}
NATIVE_WAKE = {'text': 'WAKE', 'native_text_v1': {'automation': {'identity': 'wake-1', 'owner': 's'}}}
WEBHOOK = {'text': 'HOOK', 'native_text_v1': {'event': {'message_id': 'delivery-1'},
                                              'webhook_delivery': {'deliver': 'log'}, 'webhook_route': 'digest'}}
BOT_CHAT = {'text': 'BOT CHAT RESULT', 'local_automation_v1': {'identity': 'bot:key-1', 'owner': 's'}}

MESSAGES = {
    'local_completion': (AUTOMATION, 'proc-1', LOCAL_COMPLETION),
    'native_wake': (AUTOMATION, 'wake-1', NATIVE_WAKE),
    'webhook': ('messaging:[null,"webhook","r",null,null]', 'delivery-1', WEBHOOK),
}
EXECUTIONS = {
    'cron_run': (CRON_PRINCIPAL_ID, 'cron:job:exec-1', {'text': 'CRON JOB PROMPT'}),
    'kanban_attempt': (AUTOMATION, 'attempt-1', {'text': 'CARD WORK', 'kanban_card_v1': {
        'board': 'b', 'task_id': 't', 'run_id': 1}}),
}


class Peer:
    def __init__(self):
        self.frames = queue.Queue()

    def write(self, frame):
        self.frames.put(frame)
        return True


def _store(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(_session_db=store._db, session_store=store, _draining=False,
                             _handle_message=None, _adapter_for_source=lambda source: None)
    store._db.create_session('s', source='telegram')
    return store, runner


def _recording_executor(monkeypatch, ran, lose=()):
    """The turn executor: records what each claimed row delivered; a row whose admission id is in
    ``lose`` is lost like a dead managed worker (``ManagedExecutionUnknown``)."""
    from gateway.session_managed_worker import ManagedExecutionUnknown
    from gateway.session_settlement_recovery import recover_failed_settlement

    async def execute(owner, ref, row):
        if row['admission_id'] in lose:
            await recover_failed_settlement(owner, row)
            raise ManagedExecutionUnknown('managed_worker_unknown')
        ran.append((row['principal_id'], row['request_id'], row['payload']))
        return 'ACK'
    monkeypatch.setattr('gateway.session_finite.execute_finite_admission', execute)

    async def route_ok(runner, payload, session_id, available_source, adapter):
        # The native route preflight needs a live platform adapter; these synthetic envelopes have
        # none, and the preflight (unchanged here) is not what this file tests.
        return available_source, 'route'
    monkeypatch.setattr('gateway.session_envelope.check_native_route', route_ok)


async def _owner(runner, name):
    authority = await initialize_session_authority(runner, profile_id='p', instance_id=name)
    authority.sessions['s'] = LiveSession(SessionSource(platform=Platform.TELEGRAM, chat_id='g34'), 's')
    return authority


async def _drain(authority):
    authority._schedule(SessionRef('p', 's'))
    live = authority.sessions['s']
    await async_wait_until(lambda: live.task is not None and live.task.done(), what='drain finished')


def _rows(db):
    return {r['admission_id']: r for r in list_session_admissions(db, session_id='s', pending_only=False)}


async def _lose_head_across_restart(tmp_path, monkeypatch, principal, request_id, payload):
    """Owner 1 admits the head and a person's follower, claims the head and dies mid-turn.
    Returns (store, runner, head_id, follower_id) before any successor starts."""
    store, runner = _store(tmp_path, monkeypatch)
    first = await _owner(runner, 'owner-1')
    first._schedule = lambda ref: None
    head = admit_session_input(first.db, epoch=first.epoch, principal_id=principal, session_id='s',
                               request_id=request_id, payload=payload)
    actor = AuthorityConnection(first, Peer(), {'user_id': 'human'}).actor
    follower = await first.submit(actor, Submission('follower', SessionRef('p', 's'), {'text': 'FOLLOWER'}, 'queue'))
    assert claim_session_input(first.db, epoch=first.epoch, session_id='s')['admission_id'] == head['admission_id']
    first.db.append_message('s', 'user', payload['text'])  # the lost turn got as far as its user row
    return store, runner, head['admission_id'], follower.admission_id


@pytest.mark.asyncio
@pytest.mark.parametrize('kind', sorted(MESSAGES))
async def test_lost_message_is_redelivered_after_the_restart_without_stranding_its_follower(tmp_path, monkeypatch, kind):
    principal, request_id, payload = MESSAGES[kind]
    store, runner, head_id, follower_id = await _lose_head_across_restart(tmp_path, monkeypatch, principal, request_id, payload)
    ran = []
    _recording_executor(monkeypatch, ran)
    try:
        second = await _owner(runner, 'owner-2')  # boot recovery runs here
        rows = _rows(second.db)
        assert (rows[head_id]['status'], rows[head_id]['outcome']) == ('terminal', 'interrupted')
        (copy,) = [r for r in rows.values() if r['request_id'] == f'{request_id}|recovered:{head_id}']
        assert copy['status'] == 'queued'
        # Same source occurrence: principal, target and payload bytes unchanged.
        assert (copy['principal_id'], copy['target_session_id'], copy['payload']) == (principal, 's', payload)
        await _drain(second)
        # The follower is not stranded behind the uncertain message, and the message arrives after it.
        assert [text for _p, _r, p in ran for text in [p['text']]] == ['FOLLOWER', payload['text']]
        assert ran[1] == (principal, copy['request_id'], payload)
        rows = _rows(second.db)
        assert rows[follower_id]['status'] == rows[copy['admission_id']]['status'] == 'terminal'
        from agent.turn_failure_copy import AUTOMATION_REDELIVERED_NOTICE
        notices = [m['content'] for m in second.db.get_messages('s') if m.get('display_kind') == 'failed_turn']
        assert notices == [AUTOMATION_REDELIVERED_NOTICE]
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('kind', sorted(EXECUTIONS))
async def test_a_lost_cron_run_or_kanban_attempt_is_never_rerun_here(tmp_path, monkeypatch, kind):
    """The class boundary: the cron scheduler and the Kanban dispatcher own these executions. Their
    lost turn settles interrupted with no copy; the follower still runs."""
    principal, request_id, payload = EXECUTIONS[kind]
    store, runner, head_id, _follower = await _lose_head_across_restart(tmp_path, monkeypatch, principal, request_id, payload)
    ran = []
    _recording_executor(monkeypatch, ran)
    try:
        second = await _owner(runner, 'owner-2')
        rows = _rows(second.db)
        assert (rows[head_id]['status'], rows[head_id]['outcome']) == ('terminal', 'interrupted')
        assert not [r for r in rows.values() if '|recovered:' in r['request_id']]
        await _drain(second)
        assert [p['text'] for _pr, _r, p in ran] == ['FOLLOWER']
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_copy_lost_again_is_recovered_again_on_every_restart(tmp_path, monkeypatch):
    """Repeated uncertainty stays retryable: the copy is lost across two more restarts and each
    recovery queues a fresh copy (``<root>|recovered:<the copy just lost>``, never a growing chain)."""
    principal, request_id, payload = MESSAGES['local_completion']
    store, runner, head_id, _follower = await _lose_head_across_restart(tmp_path, monkeypatch, principal, request_id, payload)
    ran = []
    _recording_executor(monkeypatch, ran)
    try:
        lost = head_id
        for n in range(2, 5):
            owner = await _owner(runner, f'owner-{n}')
            (copy,) = [r for r in _rows(owner.db).values()
                       if r['request_id'] == f'{request_id}|recovered:{lost}']
            if n < 4:
                owner._schedule = lambda ref: None
                # The follower (first pass only) runs; then the copy is claimed and this owner dies.
                while True:
                    row = claim_session_input(owner.db, epoch=owner.epoch, session_id='s')
                    if row['admission_id'] == copy['admission_id']:
                        break
                    from hermes_state_runtime import settle_session_input
                    settle_session_input(owner.db, epoch=owner.epoch, admission_id=row['admission_id'],
                                         generation=row['generation'], outcome='completed', result={})
                lost = copy['admission_id']
            else:
                await _drain(owner)
        assert [p['text'] for _pr, _r, p in ran] == [payload['text']]
        assert ran[0][1] == f'{request_id}|recovered:{lost}'
        copies = [r for r in _rows(owner.db).values() if r['request_id'].startswith(request_id + '|recovered:')]
        assert len(copies) == 3 and all(r['status'] == 'terminal' for r in copies)
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_crash_between_the_copy_and_the_settlement_leaves_exactly_one_copy(tmp_path, monkeypatch):
    from gateway.session_unattended_unknown import readmit_lost_message
    from hermes_state_runtime import begin_runtime_epoch, get_session_admission, recover_session_inputs
    principal, request_id, payload = MESSAGES['webhook']
    store, runner, head_id, _follower = await _lose_head_across_restart(tmp_path, monkeypatch, principal, request_id, payload)
    try:
        db = store._db
        # A successor that fenced the head and queued its copy, then died before settling it.
        epoch = begin_runtime_epoch(db, instance_id='owner-2')
        recover_session_inputs(db, epoch=epoch)
        readmit_lost_message(db, epoch, get_session_admission(db, admission_id=head_id))
        third = await _owner(runner, 'owner-3')
        copies = [r for r in _rows(third.db).values() if r['request_id'] == f'{request_id}|recovered:{head_id}']
        assert len(copies) == 1 and copies[0]['status'] == 'queued'
        assert _rows(third.db)[head_id]['status'] == 'terminal'
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_copy_that_cannot_be_written_leaves_the_message_unknown_not_dropped(tmp_path, monkeypatch):
    """Persistence failure at boot: the row is NOT settled without its copy (that would drop the
    message); the next owner queues the copy and delivers it."""
    import gateway.session_unattended_unknown as unattended
    principal, request_id, payload = MESSAGES['webhook']
    store, runner, head_id, _follower = await _lose_head_across_restart(tmp_path, monkeypatch, principal, request_id, payload)
    ran = []
    _recording_executor(monkeypatch, ran)
    real = unattended.readmit_lost_message

    def disk_full(db, epoch, row):
        raise sqlite3.OperationalError('database or disk is full')
    try:
        monkeypatch.setattr(unattended, 'readmit_lost_message', disk_full)
        second = await _owner(runner, 'owner-2')
        assert _rows(second.db)[head_id]['status'] == 'unknown'
        monkeypatch.setattr(unattended, 'readmit_lost_message', real)
        third = await _owner(runner, 'owner-3')
        assert _rows(third.db)[head_id]['status'] == 'terminal'
        await _drain(third)
        assert [p['text'] for _pr, _r, p in ran] == ['FOLLOWER', payload['text']]
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_lost_worker_in_a_live_owner_redelivers_after_a_transient_storage_failure(tmp_path, monkeypatch):
    """The drain path (a managed worker lost under a live owner): a storage failure writing the copy is
    retried in place, the follower and then the copy run in that same drain."""
    import gateway.session_unattended_unknown as unattended
    monkeypatch.setattr(unattended, '_OWED_RETRY_MIN_S', 0.01)
    store, runner = _store(tmp_path, monkeypatch)
    authority = await _owner(runner, 'owner-1')
    ran = []
    try:
        authority._schedule = lambda ref: None
        principal, request_id, payload = MESSAGES['native_wake']
        head = admit_session_input(authority.db, epoch=authority.epoch, principal_id=principal, session_id='s',
                                   request_id=request_id, payload=payload)
        actor = AuthorityConnection(authority, Peer(), {'user_id': 'human'}).actor
        await authority.submit(actor, Submission('follower', SessionRef('p', 's'), {'text': 'FOLLOWER'}, 'queue'))
        _recording_executor(monkeypatch, ran, lose={head['admission_id']})
        real, failures = unattended.readmit_lost_message, []

        def flaky(db, epoch, row):
            if len(failures) < 2:
                failures.append(row['admission_id'])
                raise sqlite3.OperationalError('database is locked')
            return real(db, epoch, row)
        monkeypatch.setattr(unattended, 'readmit_lost_message', flaky)
        del authority._schedule
        await _drain(authority)
        assert failures == [head['admission_id']] * 2
        assert [p['text'] for _pr, _r, p in ran] == ['FOLLOWER', payload['text']]
        assert ran[1][1] == f"{request_id}|recovered:{head['admission_id']}"
    finally:
        store.close_all_db_handles()


def _settle_interrupted_by_owner_stop(tmp_path, principal, request_id, payload, cause='Gateway restarting'):
    """A turn that ran (its reply partly written) and was interrupted by the owner's stop, settled
    through the owner's real settlement (``commit_and_publish`` -> ``finish_result``)."""
    from gateway.session_authority import SessionAuthority
    from gateway.session_settlement_recovery import commit_and_publish
    from hermes_state import SessionDB
    from hermes_state_runtime import begin_runtime_epoch
    runner = SimpleNamespace(_draining=False, _running=True, _restart_requested=True)
    db = SessionDB(db_path=tmp_path / 'state.db')
    db.create_session('s', source='test')
    epoch = begin_runtime_epoch(db, instance_id='owner')
    authority = SessionAuthority(runner, profile_id='owned', instance_id='owner', db=db, epoch=epoch)
    live = authority.sessions['s'] = LiveSession(None, 'route')
    ref = SessionRef('owned', 's')
    admit_session_input(db, epoch=epoch, principal_id=principal, session_id='s', request_id=request_id, payload=payload)
    row = claim_session_input(db, epoch=epoch, session_id='s')
    authority._stamp_claim(ref, live, row)
    db.append_message('s', 'user', payload['text'])
    db.append_message('s', 'assistant', 'partial reply')  # the message was partly handled
    result = {'final_response': 'partial reply', 'messages': [], 'interrupted': True, 'completed': False,
              'interrupt_message': cause}
    commit_and_publish(authority, live, ref, row, 'partial reply', 'interrupted', {'result': result}, {})
    return db, row


@pytest.mark.parametrize('cause', ['Gateway restarting', 'Gateway shutting down'])
@pytest.mark.parametrize('kind', sorted(MESSAGES))
def test_a_message_the_owner_stop_interrupted_is_queued_again_in_the_same_write(tmp_path, kind, cause):
    """The graceful restart path (``agent.restart_drain_timeout: 0`` interrupts in-flight turns): the
    message ran partly and will run again, a duplicate accepted for at-least-once delivery. The next
    owner claims the copy."""
    from agent.turn_failure_copy import AUTOMATION_REDELIVERED_NOTICE
    from hermes_state_runtime import begin_runtime_epoch, recover_session_inputs
    principal, request_id, payload = MESSAGES[kind]
    db, row = _settle_interrupted_by_owner_stop(tmp_path, principal, request_id, payload, cause)
    with db:
        rows = _rows(db)
        assert (rows[row['admission_id']]['status'], rows[row['admission_id']]['outcome']) == ('terminal', 'interrupted')
        (copy,) = [r for r in rows.values() if r['request_id'] == f"{request_id}|recovered:{row['admission_id']}"]
        assert (copy['status'], copy['principal_id'], copy['payload']) == ('queued', principal, payload)
        assert [m['content'] for m in db.get_messages('s') if m.get('display_kind') == 'failed_turn'] == [
            AUTOMATION_REDELIVERED_NOTICE]
        epoch = begin_runtime_epoch(db, instance_id='next-owner')
        recover_session_inputs(db, epoch=epoch)
        assert claim_session_input(db, epoch=epoch, session_id='s')['admission_id'] == copy['admission_id']


@pytest.mark.parametrize('kind', sorted(EXECUTIONS))
def test_a_cron_run_or_kanban_attempt_the_owner_stop_interrupted_is_not_requeued(tmp_path, kind):
    from agent.turn_failure_copy import AUTOMATION_INTERRUPTED_NOTICE
    principal, request_id, payload = EXECUTIONS[kind]
    db, row = _settle_interrupted_by_owner_stop(tmp_path, principal, request_id, payload)
    with db:
        assert [r['admission_id'] for r in _rows(db).values()] == [row['admission_id']]
        assert [m['content'] for m in db.get_messages('s') if m.get('display_kind') == 'failed_turn'] == [
            AUTOMATION_INTERRUPTED_NOTICE]


def test_a_person_or_a_user_stop_is_never_requeued(tmp_path):
    db, _row = _settle_interrupted_by_owner_stop(tmp_path, 'person', 'r', {'text': 'please work'})
    with db:
        assert len(_rows(db)) == 1
    db2, _row2 = _settle_interrupted_by_owner_stop(tmp_path / 'u', AUTOMATION, 'proc-9', LOCAL_COMPLETION,
                                                   cause='User requested stop')
    with db2:
        assert len(_rows(db2)) == 1


def test_local_automation_check_accepts_its_redelivered_copy_and_nothing_else():
    """``check_local_automation`` binds a row's request id to its producer identity; a copy's derived
    id keeps that binding through its root, a different root is still refused."""
    from gateway.session_automation import check_local_automation
    from hermes_state_runtime import RuntimeStoreError
    entry = SimpleNamespace(suspended=False, session_id='s')
    authority = SimpleNamespace(
        sessions={'s': SimpleNamespace(route='route-1')},
        runner=SimpleNamespace(session_store=SimpleNamespace(lookup_by_session_key=lambda key: entry)),
        db=None)
    payload = {'text': 'x', 'local_automation_v1': {'identity': 'proc-1', 'owner': 's', 'route': 'route-1', 'target': 's'}}
    ref = SessionRef('p', 's')
    for request_id in ('proc-1', 'proc-1|recovered:abc', 'proc-1|recovered:def'):
        check_local_automation(authority, ref, {'payload': payload, 'principal_id': 'automation:route-1',
                                                'request_id': request_id})
    for request_id in ('proc-2', 'proc-2|recovered:abc', 'x|recovered:proc-1'):
        with pytest.raises(RuntimeStoreError):
            check_local_automation(authority, ref, {'payload': payload, 'principal_id': 'automation:route-1',
                                                    'request_id': request_id})


def test_recovered_request_id_is_bounded_and_rooted():
    from gateway.session_unattended_unknown import parse_recovered_request_id, recovered_request_id
    assert recovered_request_id({'request_id': 'a', 'admission_id': 'x'}) == 'a|recovered:x'
    assert recovered_request_id({'request_id': 'a|recovered:x', 'admission_id': 'y'}) == 'a|recovered:y'
    long = recovered_request_id({'request_id': 'r' * 1024, 'admission_id': 'z' * 32})
    assert len(long) <= 1024 and long.endswith('|recovered:' + 'z' * 32)
    assert parse_recovered_request_id('a|recovered:x') == ('a', 'x')


def test_only_a_bot_chat_delivery_admission_takes_the_correlated_route():
    from gateway.session_unattended_unknown import correlated_bot_delivery
    def row(request_id, identity):
        return {'request_id': request_id, 'payload': {'local_automation_v1': {'identity': identity}}}
    assert correlated_bot_delivery(row('bot:k', 'bot:k'))
    assert not correlated_bot_delivery(row('bot:k:retry', 'bot:k:retry'))  # a delivery has one retry
    assert not correlated_bot_delivery(row('bot:k|recovered:x', 'bot:k'))
    assert not correlated_bot_delivery(row('bot:k', 'other'))
    assert not correlated_bot_delivery(row('proc-1', 'proc-1'))


@pytest.mark.asyncio
async def test_a_redelivered_copy_keeps_its_media_readable_after_the_original_is_released(tmp_path, monkeypatch):
    """Recovery releases the lost original's media at settlement; the queued copy names the same
    content-addressed files, so it is a live holder: the bytes stay readable until the copy itself
    settles, and are collected then (no leak)."""
    from gateway.platforms.base import get_image_cache_dir
    from gateway.session_ingress_media import _media_root, capture_native_media, restore_attachments
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    staged = get_image_cache_dir() / 'chart.png'
    staged.parent.mkdir(parents=True, exist_ok=True)
    staged.write_bytes(b'\x89PNG\r\n\x1a\n' + b'\x01' * 56)
    media = capture_native_media([staged])
    payload = {'text': 'WEBHOOK WITH CHART', 'attachments_v1': {'media': media, 'media_types': ['image/png']}}
    store, runner, head_id, _follower = await _lose_head_across_restart(
        tmp_path, monkeypatch, AUTOMATION, 'hook-media-1', payload)
    ran = []
    _recording_executor(monkeypatch, ran)
    retained = Path(media[0]['path'])
    try:
        second = await _owner(runner, 'owner-2')  # boot: copy queued, original settled and released
        rows = _rows(second.db)
        assert rows[head_id]['status'] == 'terminal'
        (copy,) = [r for r in rows.values() if r['request_id'] == f'hook-media-1|recovered:{head_id}']
        assert copy['payload'] == payload and retained.exists()
        restored = restore_attachments(copy['payload'])  # size + sha256 checked against the reference
        assert restored['media_urls'] == [str(retained)] and restored['media_types'] == ['image/png']
        await _drain(second)
        assert [p['text'] for _pr, _r, p in ran] == ['FOLLOWER', 'WEBHOOK WITH CHART']
        assert not retained.exists() and list(_media_root().iterdir()) == []
    finally:
        store.close_all_db_handles()
