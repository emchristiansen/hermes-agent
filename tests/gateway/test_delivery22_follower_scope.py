"""Later accepted messages progress without replaying an unknown business claim (MR-DELIVERY22).

Essential: real authority admission/boot/drain, SQLite, reservation/adoption/persistence and store.
Incidental: EOF-only identity children, context expansion, scripted worker wire conversation;
no provider, recipient or protected business operation is invoked.
"""
import asyncio
import json
import queue
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.session import SessionSource, SessionStore
from gateway.session_authority import LiveSession, admission_row, initialize_session_authority
from gateway.session_contract import SessionRef, Submission
from gateway.session_message_redelivery import CLAIM_MARK_PREFIX
from gateway.session_worker_reservation import reserve_admission_worker, owner_worker_subject
from persistence.core.errors import AuthorityRefusal
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import transcript_rows
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.test_managed_worker_turn_author import _policy
from tests.waiting import async_wait_until

# Local copies (ported onto the storage interface) of the helpers this cluster used to import from
# test_person_message_redelivery, test_redelivery_worker_fence, test_redelivery_claim_scoped_reservation,
# test_unknown_automation_settles and test_managed_identity_collision.


class Peer:
    def __init__(self):
        self.frames = queue.Queue()

    def write(self, frame):
        self.frames.put(frame)
        return True


def _runner(tmp_path, monkeypatch, executed):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())

    async def answer(event):
        from gateway.session_results import execution_result
        executed.append(event.text)
        execution_result.get()['result'] = {'final_response': 'ACK_' + event.text, 'completed': True, 'messages': []}
        return 'ACK_' + event.text

    runner = SimpleNamespace(_session_db=store.persistence, session_store=store, _draining=False,
                             _handle_message=answer, _adapter_for_source=lambda source: None)
    return store, runner


async def _owner(runner, name):
    authority = await initialize_session_authority(runner, profile_id='p', instance_id=name)
    authority.sessions['s'] = LiveSession(SessionSource(platform=Platform.TELEGRAM, chat_id='gw10'), 's')
    return authority


async def _drained(authority):
    authority._schedule(SessionRef('p', 's'))
    live = authority.sessions['s']
    await async_wait_until(lambda: live.task is not None and live.task.done(), what='drain finished')


async def _person_head(authority, actor, ref):
    receipt = await authority.submit(actor, Submission('head', ref, {'text': 'HEAD'}, 'queue'))
    return receipt.admission_id


def _statuses(db):
    return {r.admission_id: (r.status, r.outcome) for r in db.admissions.list(session_id='s', pending_only=False)}


def _read_one(db, sql, params=()):
    with raw_holder(db)._read_ctx() as conn:
        return conn.execute(sql, params).fetchone()


def _write(db, fn):
    return raw_holder(db)._execute_write(fn)


def _inert_child():
    return subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'], stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _hello(process):
    import os
    import psutil
    from hermes_cli.process_identity import worker_birth
    return {'type': 'hello', 'pid': process.pid, 'birth': worker_birth(psutil.Process(process.pid)),
            'ancestors': [os.getpid()]}


def _end_child(child):
    """The inert child exits on stdin EOF; nothing signals it."""
    child.stdin.close()
    return child.wait(timeout=30)


async def _claimed_head(tmp_path, monkeypatch, executed):
    """Owner 1 admits a person's HEAD and FOLLOWER, claims HEAD and writes its user row (no tool row)."""
    from gateway.session_controls import AuthorityConnection
    store, runner = _runner(tmp_path, monkeypatch, executed)
    db = store.persistence
    seed_session(db, 's', 'telegram')
    first = await _owner(runner, 'owner-1')
    first._schedule = lambda ref: None
    ref = SessionRef('p', 's')
    actor = AuthorityConnection(first, Peer(), {'user_id': 'human'}).actor
    head_id = await _person_head(first, actor, ref)
    follower = await first.submit(actor, Submission('follower', ref, {'text': 'FOLLOWER'}, 'queue'))
    claimed = admission_row(db.admissions.claim(epoch=first.epoch, session_id='s'))
    assert claimed['admission_id'] == head_id
    seed_messages(db, 's', {'role': 'user', 'content': 'HEAD'})
    return store, runner, first, claimed, follower.admission_id


def _secret(scope, principal):
    from persistence.authority.vocabulary import admission_fingerprint
    identity = {k: v for k, v in scope.items() if k != 'epoch'}
    return admission_fingerprint(canonical_target=scope['session_id'], payload=identity | {'principal': principal})


def _reserve(first, claimed, child, *, state):
    """The real owner-side reservation; ``running``: then the real authenticated adoption; ``finished``:
    then the worker's own real ``execution.finish``."""
    scope = reserve_admission_worker(first, admission_id=claimed['admission_id'], process=child,
                                     principal_id=claimed['principal_id'], hello=_hello(child))
    workers = first.persistence.worker_executions
    if state in ('running', 'finished'):
        workers.adopt(epoch=first.epoch, execution_id=scope['execution_id'], session_id=scope['session_id'],
                      generation=scope['generation'], adoption_secret=_secret(scope, claimed['principal_id']))
    if state == 'finished':
        workers.finish(epoch=first.epoch, execution_id=scope['execution_id'], session_id=scope['session_id'],
                       generation=scope['generation'], sequence=1)
    return scope


def _worker(db, head_id):
    row = _read_one(db, 'SELECT status, owner_epoch FROM worker_executions WHERE execution_id=?',
                    ('admission-worker:' + head_id,))
    return None if row is None else row[0]


def _rpc(db):
    def persist(method, **args):
        assert method == 'worker.persist'
        return db.worker_executions.persist_operation(**{k: args[k] for k in (
            'epoch', 'execution_id', 'session_id', 'generation', 'sequence', 'operation', 'payload')})
    return persist


def _forget_new_links(db, scopes):
    """Private fixture: reproduce retained PRE-MR23 rows with no new ownership records."""
    from persistence.sqlite.workers._admission_workers import _CLAIMS_KEY, _OWNER_KEY

    def write(conn):
        for admission_id, scope in scopes:
            conn.execute('DELETE FROM state_meta WHERE key IN (?,?)',
                         (_CLAIMS_KEY + admission_id, _OWNER_KEY + scope['execution_id']))
    _write(db, write)


def _retained(db, admission_id, execution_id):
    with raw_holder(db)._read_ctx() as conn:
        return {
            'admission': tuple(conn.execute('SELECT * FROM session_admissions WHERE admission_id=?',
                                           (admission_id,)).fetchone()),
            'worker': tuple(conn.execute('SELECT * FROM worker_executions WHERE execution_id=?',
                                        (execution_id,)).fetchone()),
            'receipts': [tuple(row) for row in conn.execute('SELECT * FROM worker_receipts WHERE execution_id=?',
                                                           (execution_id,))],
            'mark': tuple(conn.execute('SELECT * FROM state_meta WHERE key=?',
                                      (CLAIM_MARK_PREFIX + admission_id,)).fetchone()),
        }


def _late_refusals(db, first, current, old, principal):
    """Both old-authenticated and new-owner attempts hit real production fences."""
    reasons = []
    for epoch in (first.epoch, current.epoch):
        for operation in ('transcript.append', 'execution.finish'):
            with pytest.raises(AuthorityRefusal) as caught:
                db.worker_executions.persist_operation(epoch=epoch, execution_id=old['execution_id'],
                    session_id=old['session_id'], generation=old['generation'], sequence=2,
                    operation=operation, payload={'messages': [{'role': 'tool', 'content': 'LATE'}]}
                    if operation == 'transcript.append' else {})
            assert caught.value.reason in ('stale_epoch', 'stale_generation')
            reasons.append(caught.value.reason)
        with pytest.raises(AuthorityRefusal) as caught:
            db.worker_executions.adopt(epoch=epoch, execution_id=old['execution_id'],
                session_id=old['session_id'], generation=old['generation'], adoption_secret=_secret(old, principal))
        assert caught.value.reason in ('stale_epoch', 'stale_generation')
        reasons.append(caught.value.reason)
    return reasons


@pytest.mark.asyncio
@pytest.mark.parametrize('legacy', [False, True], ids=['mr23-links', 'retained-legacy'])
@pytest.mark.parametrize('tool', [False, True], ids=['no-transcript-tool', 'prior-tool-intent'])
async def test_follower_keeps_old_scope_unknown_and_byte_unchanged(tmp_path, monkeypatch, legacy, tool):
    executed = []
    store, runner, first, claimed, follower = await _claimed_head(tmp_path, monkeypatch, executed)
    child = _inert_child()
    try:
        old = _reserve(first, claimed, child, state='running')
        first.persistence.worker_executions.persist_operation(epoch=first.epoch, execution_id=old['execution_id'],
            session_id=old['session_id'], generation=old['generation'], sequence=1,
            operation='usage.main', payload={'input_tokens': 1})
        if legacy:
            _forget_new_links(first.persistence, [(claimed['admission_id'], old)])
        if tool:
            seed_messages(first.persistence, 's', {'role': 'assistant', 'content': None, 'tool_calls': [{
                'id': 'unknown-business', 'type': 'function', 'function': {'name': 'terminal', 'arguments': '{}'}}]})
        second = await _owner(runner, 'owner-2')
        before = _retained(second.persistence, claimed['admission_id'], old['execution_id'])
        refusals = _late_refusals(second.persistence, first, second, old, claimed['principal_id'])
        await _drained(second)
        refusals += _late_refusals(second.persistence, first, second, old, claimed['principal_id'])
        assert executed == ['FOLLOWER']
        assert _statuses(second.persistence)[claimed['admission_id']] == ('unknown', None)
        assert _statuses(second.persistence)[follower] == ('terminal', 'completed')
        assert _retained(second.persistence, claimed['admission_id'], old['execution_id']) == before
        assert _worker(second.persistence, claimed['admission_id']) == 'unknown'
        assert child.poll() is None  # no fake physical exit/retirement was needed
        assert second._handle(SessionRef('p', 's')).execution_state == 'unknown'
        assert all(message.get('content') != 'LATE' for message in transcript_rows(second.persistence, 's'))
        with pytest.raises(AuthorityRefusal) as caught:
            reserve_admission_worker(second, admission_id=claimed['admission_id'], process=child,
                principal_id=claimed['principal_id'], hello=_hello(child))
        assert caught.value.reason == 'producer_not_started'
        print('MR22_RETAINED', json.dumps({'legacy': legacy, 'tool': tool, 'executed': executed,
            'head': 'unknown', 'worker': 'unknown', 'old_scope_unchanged': True, 'late_refusals': refusals}), flush=True)
    finally:
        assert _end_child(child) == 0
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('blocker', ['orphan', 'foreign-link', 'current-epoch', 'running', 'started'])
async def test_claim_refuses_unproven_or_still_authorized_work(tmp_path, monkeypatch, blocker):
    executed = []
    store, runner, first, claimed, follower = await _claimed_head(tmp_path, monkeypatch, executed)
    child = _inert_child()
    try:
        old = _reserve(first, claimed, child, state='running')
        second = await _owner(runner, 'owner-2')
        from persistence.sqlite.workers._admission_workers import _OWNER_KEY
        corrupt_or_active = {
            'orphan': lambda conn: conn.execute('UPDATE worker_executions SET execution_id=? WHERE execution_id=?',
                                                ('unlinked-orphan', old['execution_id'])),
            'foreign-link': lambda conn: conn.execute('UPDATE state_meta SET value=? WHERE key=?',
                                                      (json.dumps('another-admission'), _OWNER_KEY + old['execution_id'])),
            'current-epoch': lambda conn: conn.execute('UPDATE worker_executions SET owner_epoch=?', (second.epoch,)),
            'running': lambda conn: conn.execute("UPDATE worker_executions SET status='running'"),
            'started': lambda conn: conn.execute(
                "UPDATE session_admissions SET status='started',owner_epoch=? WHERE admission_id=?",
                (second.epoch, claimed['admission_id'])),
        }[blocker]
        _write(second.persistence, corrupt_or_active)
        before = _statuses(second.persistence)
        try:
            result = second.persistence.admissions.claim(epoch=second.epoch, session_id='s', head=follower)
        except AuthorityRefusal as exc:
            assert exc.reason in ('unknown_execution', 'admission_conflict')
        else:
            assert result is None
        assert _statuses(second.persistence) == before
        assert executed == []
    finally:
        assert _end_child(child) == 0
        store.close_all_db_handles()


class _BenignWorker:
    """Wire-only substitute; persistence, adoption, outbox, bootstrap and finalizer stay real."""
    def __init__(self, child, authority, observations):
        self.child, self.authority, self.observations = child, authority, observations
        self.stop = asyncio.Event()
        self.stop_cause = None
        self.secrets = []
        self.transferred = []
        self.writer = SimpleNamespace(start=lambda: None)
        self.frames = asyncio.Queue()
        self.frames.put_nowait(_hello(child))
        self.scope = self.policy = self.session_id = self.worker = None
        self.ready = False
        self.store = None

    async def next_frame(self, *args, **kwargs):
        return await self.frames.get()

    def send(self, frame):
        from agent.managed_worker import outbox_dir
        from agent.runtime_session_store import RuntimeSessionStore
        if frame.get('type') == 'finish':
            self.store.finish()
            self.store.close()
            self.store = None
            assert _end_child(self.child) == 0
            self.frames.put_nowait({'type': 'finished'})
            return
        scope = frame['scope']
        assert frame['text'] == 'FOLLOWER' and frame['api_key'] is None
        assert self.authority._handle(SessionRef(self.authority.profile_id, 's')).execution_state == 'running'
        self.authority.check_approval_generation('s', scope['generation'])
        adopted = self.authority.persistence.worker_executions.adopt(epoch=scope['epoch'],
            execution_id=scope['execution_id'], session_id=scope['session_id'], generation=scope['generation'],
            adoption_secret=_secret(scope, owner_worker_subject()))
        path = outbox_dir(frame['home'], scope['execution_id'])
        self.store = RuntimeSessionStore(_rpc(self.authority.persistence), scope, path, asdict(adopted))
        self.store.append_messages_batch('s', [{'role': 'user', 'content': 'FOLLOWER'}])
        self.observations.append({'scope': scope, 'outbox': str(path), 'real_bootstrap': True})
        self.frames.put_nowait({'type': 'ready', 'pid': scope['pid']})
        self.frames.put_nowait({'type': 'result', 'result': {'final_response': 'ACK_FOLLOWER'}})

    def answer_correction(self, frame):
        return False

    def answer_peer_message(self, frame):
        return False

    async def settle_peer_message(self, frame):
        return False

    def abandon_corrections(self, **kwargs):
        pass

    def close(self):
        if self.store is not None:
            self.store.close()
        if self.child.poll() is None:
            assert _end_child(self.child) == 0


@pytest.mark.asyncio
async def test_follower_normal_drain_real_managed_bootstrap_store_and_settlement(tmp_path, monkeypatch):
    from gateway import session_managed_worker as managed
    executed = []
    observations = []
    store, runner, first, claimed, follower = await _claimed_head(tmp_path, monkeypatch, executed)
    old_child, fresh_child = _inert_child(), _inert_child()
    worker = None
    try:
        old = _reserve(first, claimed, old_child, state='running')
        second = await _owner(runner, 'owner-2')
        second.profile_id = str(tmp_path)
        before = _retained(second.persistence, claimed['admission_id'], old['execution_id'])
        policy = _policy(tmp_path)
        assert policy.credential_ref is None and policy.config_secret_ref is None
        worker = _BenignWorker(fresh_child, second, observations)
        async def context(authority, row, policy):
            return row['payload']['text'], None
        async def spawn(authority, ref, row):
            authority._managed_workers = {ref.session_id: worker}
            return worker, fresh_child
        monkeypatch.setattr('gateway.session_context_refs.managed_turn_text', context)
        monkeypatch.setattr(managed, '_spawn_registered_worker', spawn)
        # Real validated bypass policy; only selection is substituted for this Telegram fixture.
        # execute_admission itself takes its ordinary managed branch (no handler/finalizer replacement).
        monkeypatch.setattr('gateway.session_policy.policy_for_source', lambda runner, source: policy)
        # No executing-stamp, claim, reader, bootstrap, store or finalizer substitution.
        await _drained(second)
        assert executed == []  # the in-process fallback handler was not used
        assert len(observations) == 1
        assert observations[0]['scope']['execution_id'] != old['execution_id']
        assert _statuses(second.persistence)[follower] == ('terminal', 'completed')
        assert _statuses(second.persistence)[claimed['admission_id']] == ('unknown', None)
        assert _retained(second.persistence, claimed['admission_id'], old['execution_id']) == before
        assert old_child.poll() is None and fresh_child.returncode == 0
        assert (Path(observations[0]['outbox']) / 'pending.json').exists()
        _late_refusals(second.persistence, first, second, old, claimed['principal_id'])
        print('MR22_MANAGED', json.dumps({'managed_delivered': ['FOLLOWER'], 'fallback_executed': executed,
            'head': 'unknown', 'old_worker': 'unknown',
            'follower': 'terminal/completed', 'real_bootstrap_store_finish_settlement': True}), flush=True)
    finally:
        if worker is not None:
            worker.close()
        for child in (old_child, fresh_child):
            if child.poll() is None:
                assert _end_child(child) == 0
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_same_drain_rechecks_preaccepted_follower_after_managed_loss(tmp_path, monkeypatch):
    """Real managed loss/unknown producer; no claim or settlement substitution.

    The existing loss writer revokes this own known-inert worker. MR22 does not
    invent terminality for a prior owner's unknown worker (covered above).
    """
    from gateway import session_managed_worker as managed
    from gateway.session_controls import AuthorityConnection
    executed, observations, children = [], [], []
    store, runner = _runner(tmp_path, monkeypatch, executed)
    db = store.persistence
    seed_session(db, 's', 'telegram')
    authority = await _owner(runner, 'owner-1')
    authority.profile_id = str(tmp_path)
    authority._schedule = lambda ref: None
    ref = SessionRef(authority.profile_id, 's')
    actor = AuthorityConnection(authority, Peer(), {'user_id': 'human'}).actor
    head = await _person_head(authority, actor, ref)
    follower = await authority.submit(actor, Submission('follower', ref, {'text': 'FOLLOWER'}, 'queue'))
    policy = _policy(tmp_path)

    class LostWorker(_BenignWorker):
        def send(self, frame):
            scope = frame['scope']
            assert frame['text'] == 'HEAD'
            db.worker_executions.adopt(epoch=scope['epoch'], execution_id=scope['execution_id'],
                session_id=scope['session_id'], generation=scope['generation'],
                adoption_secret=_secret(scope, owner_worker_subject()))
            self.frames.put_nowait({'type': 'error', 'reason': 'managed_worker_failed'})

    async def context(authority, row, policy):
        return row['payload']['text'], None

    async def spawn(owner, ref, row):
        child = _inert_child()
        children.append(child)
        worker_type = LostWorker if row['admission_id'] == head else _BenignWorker
        worker = worker_type(child, owner, observations)
        owner._managed_workers = {ref.session_id: worker}
        return worker, child

    monkeypatch.setattr('gateway.session_context_refs.managed_turn_text', context)
    monkeypatch.setattr('gateway.session_policy.policy_for_source', lambda runner, source: policy)
    monkeypatch.setattr(managed, '_spawn_registered_worker', spawn)
    try:
        del authority._schedule
        await _drained(authority)  # one schedule only, both admissions already committed
        assert _statuses(db)[head] == ('unknown', None)
        assert _statuses(db)[follower.admission_id] == ('terminal', 'completed')
        assert len(children) == 2 and all(child.returncode == 0 for child in children)
        assert len(observations) == 1 and executed == []
        assert _read_one(db, 'SELECT status FROM worker_executions WHERE execution_id=?',
                            ('admission-worker:' + head,))[0] == 'terminal'
        print('MR22_SAME_DRAIN', json.dumps({'head': 'unknown', 'follower': 'terminal/completed',
            'schedules': 1, 'managed_consumer': True, 'old_loss_writer_unchanged': True}), flush=True)
    finally:
        for child in children:
            if child.poll() is None:
                assert _end_child(child) == 0
        store.close_all_db_handles()
