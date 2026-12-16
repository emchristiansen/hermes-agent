"""At-least-once ``kanban.run``: a resent request for the same attempt never runs the card twice.

The dispatcher worker re-sends ``kanban.run`` when its answer was lost (a dropped socket, a restart;
hermes_cli/kanban_worker_client.py). Duplicates are allowed; duplicate execution is not. The owner
keys the attempt (board, task, run) to one session and one durable admission request id, so a resend
on a new connection, while the first turn still runs, or after it settled returns the original
admission, and the drain executes the turn once.
"""
import asyncio
from contextlib import closing
from types import SimpleNamespace

import pytest

from tests.waiting import async_wait_until

_CONFIG = {'model': {'default': 'loop-model', 'provider': 'custom'}, 'platform_toolsets': {'cli': ['terminal']}}


@pytest.fixture
def kanban_owner(tmp_path, monkeypatch):
    """A real owner authority and a claimed card on its board (as tests/gateway/test_kanban_finite_admission.py)."""
    import json
    from gateway import run
    from gateway.session_controls import AuthorityConnection
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect
    from tests.gateway.test_session_follow_profile_config import _owner

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('HERMES_KANBAN_HOME', str(tmp_path))
    for name in ('HERMES_KANBAN_DB', 'HERMES_DELEGATED_CHILD', 'HERMES_SINGLE_QUERY_SESSION', 'HERMES_YOLO_MODE'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(run, '_hermes_home', tmp_path)
    monkeypatch.setattr('hermes_cli.profiles.resolve_profile_env', lambda name: str(tmp_path))

    def build(config):
        (tmp_path / 'config.yaml').write_text(json.dumps(config))
        kb.create_board('owned')
        with closing(connect(board='owned')) as conn:
            task_id = kb.create_task(conn, title='Headless work', assignee='default',
                                    workspace_kind='dir', workspace_path=str(tmp_path))
            kb.recompute_ready(conn)
            task = kb.claim_task(conn, task_id)
        store, runner, authority, dashboard = _owner(tmp_path)
        authority.profile_id = str(tmp_path)
        monkeypatch.setattr(authority, '_schedule', lambda ref: None)
        connection = _second_connection(authority)

        async def close():
            await connection.close()
            await dashboard.close()
            store.close_all_db_handles()

        params = dict(board='owned', task_id=task.id, run_id=task.current_run_id, claim_lock=task.claim_lock)
        return SimpleNamespace(runner=runner, authority=authority, connection=connection, params=params, close=close)
    return build


def _second_connection(authority):
    """A redial: a new socket to the same owner, authenticated as the same dispatcher."""
    from gateway.session_controls import AuthorityConnection
    return AuthorityConnection(authority, object(), {
        'user_id': 'owner', 'provider': 'local', 'profile_id': authority.profile_id,
        'instance_id': authority.instance_id, 'native_bootstrap': True,
        'capabilities': ['session:create', 'session:read', 'session:submit', 'session:control']})


def _real_drain(owner, monkeypatch, gate=None):
    """Restore the authority's real FIFO scheduling and count executions per admission."""
    from gateway.session_authority import SessionAuthority
    authority = owner.authority
    monkeypatch.setattr(authority, '_schedule', SessionAuthority._schedule.__get__(authority))
    executed = []

    async def execute(authority_, ref, row):
        executed.append(row['admission_id'])
        if gate is not None:
            await gate.wait()
        return 'card done'

    monkeypatch.setattr('gateway.session_ingress.execute_admission', execute)
    return executed


async def _drained(authority, sid):
    """The session's FIFO drain has nothing scheduled: a copy that had been admitted anew would have run by now."""
    def idle():
        live = authority.sessions.get(sid)
        return live is None or live.task is None or live.task.done()
    await async_wait_until(idle, timeout=10, what='the card session drain to go idle')


async def _settle(owner, sid, admission_id):
    """Wait for the admission's receipt to turn terminal (the drain executed and settled it)."""
    from gateway.session_contract import SessionRef
    authority = owner.authority
    ref = SessionRef(authority.profile_id, sid)

    async def terminal():
        receipt = await authority.receipt(owner.connection.actor, ref, admission_id)
        return receipt if receipt.status == 'terminal' else None
    return await async_wait_until(terminal, timeout=10, what='the card turn to settle')


def test_a_resend_after_the_turn_settled_returns_the_original_admission_and_never_reruns(kanban_owner, monkeypatch):
    from gateway.session_kanban import run_task

    owner = kanban_owner(_CONFIG)
    authority = owner.authority
    executed = _real_drain(owner, monkeypatch)

    async def scenario():
        redial = _second_connection(authority)
        try:
            first = await run_task(owner.connection, owner.params)  # its answer is "lost"
            sid, admission_id = first['session_id'], first['receipt']['admission_id']
            await _settle(owner, sid, admission_id)
            assert executed == [admission_id]
            resent = await run_task(redial, owner.params)  # the worker's resend on a new socket
            assert resent['session_id'] == sid
            assert resent['receipt']['admission_id'] == admission_id
            await _drained(authority, sid)
            assert executed == [admission_id], 'a resend must never execute the card again'
            rows = authority.persistence.admissions.list(session_id=sid, pending_only=False)
            assert [row.admission_id for row in rows] == [admission_id]
        finally:
            await redial.close()
            await owner.close()

    asyncio.run(scenario())


def test_a_resend_while_the_first_turn_runs_joins_it(kanban_owner, monkeypatch):
    from gateway.session_kanban import run_task

    owner = kanban_owner(_CONFIG)
    authority = owner.authority

    async def scenario():
        gate = asyncio.Event()
        executed = _real_drain(owner, monkeypatch, gate)
        redial = _second_connection(authority)
        try:
            first, resent = await asyncio.gather(run_task(owner.connection, owner.params),
                                                 run_task(redial, owner.params))
            sid, admission_id = first['session_id'], first['receipt']['admission_id']
            assert resent['session_id'] == sid and resent['receipt']['admission_id'] == admission_id
            again = await run_task(redial, owner.params)  # a third copy mid-turn
            assert again['receipt']['admission_id'] == admission_id
            gate.set()
            await _settle(owner, sid, admission_id)
            await _drained(authority, sid)
            assert executed == [admission_id], 'concurrent copies of one attempt run it once'
            rows = authority.persistence.admissions.list(session_id=sid, pending_only=False)
            assert [row.admission_id for row in rows] == [admission_id]
        finally:
            gate.set()
            await redial.close()
            await owner.close()

    asyncio.run(scenario())


@pytest.mark.parametrize('cut', ['before_resume', 'before_submit'])
def test_a_resend_after_an_owner_side_cut_admits_the_attempt_once(kanban_owner, monkeypatch, cut):
    """The first request died inside the owner (session created and claim marked, no admission yet):
    the resend completes that same attempt, once."""
    from gateway.session_kanban import run_task

    owner = kanban_owner(_CONFIG)
    authority = owner.authority
    executed = _real_drain(owner, monkeypatch)

    class Cut(Exception):
        pass

    async def scenario():
        redial = _second_connection(authority)
        try:
            if cut == 'before_resume':
                real = owner.connection.resume

                async def resume(ref, params):
                    raise Cut
                monkeypatch.setattr(owner.connection, 'resume', resume)
            else:
                real = authority.submit

                async def submit(actor, submission, **kwargs):
                    raise Cut
                monkeypatch.setattr(authority, 'submit', submit)
            with pytest.raises(Cut):
                await run_task(owner.connection, owner.params)
            monkeypatch.setattr(owner.connection if cut == 'before_resume' else authority,
                                'resume' if cut == 'before_resume' else 'submit', real)
            resent = await run_task(redial, owner.params)
            sid, admission_id = resent['session_id'], resent['receipt']['admission_id']
            await _settle(owner, sid, admission_id)
            again = await run_task(redial, owner.params)
            assert again['receipt']['admission_id'] == admission_id
            await _drained(authority, sid)
            assert executed == [admission_id]
            rows = authority.persistence.admissions.list(session_id=sid, pending_only=False)
            assert [row.admission_id for row in rows] == [admission_id]
        finally:
            await redial.close()
            await owner.close()

    asyncio.run(scenario())


def _record_gone_worker(owner):
    import psutil
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect
    pid = 3_500_000
    while psutil.pid_exists(pid):
        pid += 1
    with closing(connect(board='owned')) as conn, kb.write_txn(conn):
        conn.execute('UPDATE tasks SET worker_pid=? WHERE id=?', (pid, owner.params['task_id']))


def test_reaped_pre_submit_receipt_cannot_restart_its_old_attempt(kanban_owner, monkeypatch):
    from gateway.session_acp_lifecycle import end_idle_viewer_session
    from gateway.session_kanban import run_task
    from persistence.core.errors import AuthorityRefusal

    owner = kanban_owner(_CONFIG)
    _record_gone_worker(owner)
    async def scenario():
        async def disconnect(ref, params):
            raise ConnectionError(ref.session_id)

        try:
            with monkeypatch.context() as m:
                m.setattr(owner.connection, 'resume', disconnect)
                with pytest.raises(ConnectionError) as dropped:
                    await run_task(owner.connection, owner.params)
            sid = dropped.value.args[0]
            assert end_idle_viewer_session(owner.authority, sid, 'ws_orphan_reap')
            with pytest.raises(AuthorityRefusal, match='stale_kanban_claim'):
                await run_task(owner.connection, owner.params)
            assert owner.authority.persistence.admissions.list(session_id=sid, pending_only=False) == []
        finally:
            await owner.close()

    asyncio.run(scenario())


@pytest.mark.parametrize('reclaim', ['orphan', 'expired', 'after_stamp_crash'])
def test_inflight_first_submit_cannot_outlive_reclaim(kanban_owner, monkeypatch, reclaim):
    from gateway.session_acp_lifecycle import end_idle_viewer_session
    from gateway.session_kanban import run_task
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect
    from persistence.core.errors import AuthorityRefusal

    owner = kanban_owner(_CONFIG)
    _record_gone_worker(owner)
    tid = owner.params['task_id']
    store = owner.authority.persistence

    async def scenario():
        checked = asyncio.get_running_loop().create_future()
        proceed = asyncio.Event()
        resume = owner.connection.resume

        async def pause(ref, params):
            checked.set_result(ref.session_id)
            await proceed.wait()
            return await resume(ref, params)

        monkeypatch.setattr(owner.connection, 'resume', pause)
        attempt = asyncio.create_task(run_task(owner.connection, owner.params))
        try:
            done, _ = await asyncio.wait((checked, attempt), return_when=asyncio.FIRST_COMPLETED)
            if attempt in done:
                await attempt
                pytest.fail("first submit completed before resume")
            sid = checked.result()
            if reclaim == 'expired':
                with closing(connect(board='owned')) as conn:
                    with kb.write_txn(conn):
                        conn.execute('UPDATE tasks SET claim_expires=0 WHERE id=?', (tid,))
                    assert kb.release_stale_claims(conn) == 1
            elif reclaim == 'after_stamp_crash':
                assert store.bindings.end_idle(epoch=owner.authority.epoch, session_id=sid,
                                               target_id=sid, reason='ws_orphan_reap')
            else:
                assert end_idle_viewer_session(owner.authority, sid, 'ws_orphan_reap')
            proceed.set()
            with pytest.raises(AuthorityRefusal, match='stale_kanban_claim'):
                await attempt
            assert store.admissions.list(session_id=sid, pending_only=False) == []
            with closing(connect(board='owned')) as conn:
                if reclaim == 'after_stamp_crash':
                    with kb.write_txn(conn):
                        conn.execute('UPDATE tasks SET claim_expires=0 WHERE id=?', (tid,))
                    assert kb.release_stale_claims(conn) == 1
                row = conn.execute('SELECT outcome FROM task_runs WHERE id=?', (owner.params['run_id'],)).fetchone()
                assert row[0] == ('reclaimed' if reclaim == 'expired' else 'lost')
                assert kb.get_task(conn, tid).current_run_id is None
        finally:
            proceed.set()
            await asyncio.gather(attempt, return_exceptions=True)
            await owner.close()

    asyncio.run(scenario())


def test_admitted_turn_keeps_its_outcome_when_orphan_close_follows(kanban_owner, monkeypatch):
    from gateway.session_acp_lifecycle import end_idle_viewer_session
    from gateway.session_kanban import run_task
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect

    owner = kanban_owner(_CONFIG)
    _record_gone_worker(owner)
    executed = _real_drain(owner, monkeypatch)

    async def scenario():
        try:
            result = await run_task(owner.connection, owner.params)
            sid, admission = result['session_id'], result['receipt']['admission_id']
            terminal = await _settle(owner, sid, admission)
            await _drained(owner.authority, sid)
            await owner.connection.close()
            assert end_idle_viewer_session(owner.authority, sid, 'ws_orphan_reap')
            rows = owner.authority.persistence.admissions.list(session_id=sid, pending_only=False)
            assert [(r.admission_id, r.status, r.outcome) for r in rows] == [(admission, 'terminal', terminal.outcome)]
            assert executed == [admission]
            with closing(connect(board='owned')) as conn:
                assert kb.get_task(conn, owner.params['task_id']).current_run_id == owner.params['run_id']
                assert not conn.execute("SELECT 1 FROM task_events WHERE run_id=? AND kind='worker_lost'",
                                        (owner.params['run_id'],)).fetchone()
        finally:
            await owner.close()

    asyncio.run(scenario())


def test_a_failed_first_ledger_write_leaves_a_receipt_the_ended_run_records_lost(kanban_owner, monkeypatch):
    """Regression for t_9f1bdca5 (2026-12-06): the owner's state.db writer mutex outlived its write
    patience, so the first admission of run 28656 failed after its ``owner_admitted`` receipt was on
    the Board. The receipt is the Board's intent record and stays; once the run has ended,
    ``record-lost-admission`` records the admission lost, the exact-run unblock passes, and the old
    attempt can never be admitted afterwards."""
    import json
    import sqlite3
    from gateway.session_kanban import run_task
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_dispatch as dispatch
    from hermes_cli.kanban_db_connect import connect
    from hermes_cli.kanban_db_retry_policy import record_owner_admission_lost
    from persistence.core.errors import AuthorityRefusal

    owner = kanban_owner(_CONFIG)
    store = owner.authority.persistence
    tid, run = owner.params['task_id'], owner.params['run_id']

    def locked(**kwargs):
        raise sqlite3.OperationalError('database is locked (in-process state.db writer mutex exceeded write patience)')

    async def scenario():
        redial = _second_connection(owner.authority)
        try:
            with monkeypatch.context() as patched:
                patched.setattr(store.admissions, 'admit', locked)
                with pytest.raises(sqlite3.OperationalError):
                    await run_task(owner.connection, owner.params)
            with closing(connect(board='owned')) as conn:
                receipt = json.loads(conn.execute(
                    "SELECT payload FROM task_events WHERE task_id=? AND run_id=? AND kind='owner_admitted'",
                    (tid, run)).fetchone()[0])
                sid = receipt['session_id']
                assert store.admissions.list(session_id=sid, pending_only=False) == []
                assert not kb.unblock_task(conn, tid, expected_terminal_run=run)  # still running
                dispatch._record_task_failure(conn, tid, 'kanban owner refused: storage_unavailable', outcome='crashed',
                                              failure_limit=99, release_claim=True, end_run=True, force_trip=True)
                assert kb.get_task(conn, tid).status == 'blocked'
                assert not kb.unblock_task(conn, tid, expected_terminal_run=run)  # (missing)
                from hermes_cli.kanban_db_retry_policy import OWNER_ADMISSION_LOST_EVENT, OwnerAdmissionLoss
                with kb.write_txn(conn):
                    kb._append_event(conn, tid, OWNER_ADMISSION_LOST_EVENT,
                                     dict(receipt, session_id='other-owner', outcome=OwnerAdmissionLoss.NEVER_COMMITTED.value),
                                     run_id=run)
                store.bindings.retire_kanban_receipts(epoch=owner.authority.epoch, session_id=None)
                assert sid in store.bindings.local_session_ids()
                ok, message = record_owner_admission_lost(
                    conn, tid, expected_terminal_run=run, expected_session=sid, reason='ledger write failed',
                    author='test', write_txn=kb.write_txn, append_event=kb._append_event)
                assert ok, message
            store.bindings.retire_kanban_receipts(epoch=owner.authority.epoch, session_id=None)
            assert sid not in store.bindings.boot_session_ids()
            with pytest.raises(AuthorityRefusal, match='stale_kanban_claim'):
                await run_task(redial, owner.params)  # the lost attempt is never admitted afterwards
            assert store.admissions.list(session_id=sid, pending_only=False) == []
            with closing(connect(board='owned')) as conn:
                assert kb.unblock_task(conn, tid, expected_terminal_run=run)
                assert kb.get_task(conn, tid).status == 'ready'
        finally:
            await redial.close()
            await owner.close()

    asyncio.run(scenario())

@pytest.mark.parametrize("resumed", [False, True])
def test_blocked_receipt_validation_leaves_owner_loop_responsive(kanban_owner, monkeypatch, resumed):
    import threading
    from gateway.session_kanban import run_task

    owner = kanban_owner(_CONFIG)

    async def scenario():
        try:
            if resumed:
                await run_task(owner.connection, owner.params)
            loop = asyncio.get_running_loop()
            callback = asyncio.Event()
            release = threading.Event()
            bindings = owner.authority.persistence.bindings
            original = type(bindings).validate_lineage

            def validate(repo, binding):
                loop.call_soon_threadsafe(callback.set)
                assert release.wait(60), "the loop did not release the suspended database read"
                return original(repo, binding)

            with monkeypatch.context() as patch:
                patch.setattr(type(bindings), "validate_lineage", validate)
                request = asyncio.create_task(run_task(owner.connection, owner.params))
                try:
                    await asyncio.wait_for(callback.wait(), 60)
                    assert not request.done()
                finally:
                    release.set()
                assert (await request)["session_id"]
        finally:
            await owner.close()

    asyncio.run(scenario())


@pytest.mark.asyncio
async def test_cold_resend_repairs_the_retired_routing_mirror_off_loop(kanban_owner, monkeypatch):
    import json
    import threading
    from gateway.session_kanban import run_task

    owner = kanban_owner(_CONFIG)
    try:
        first = await run_task(owner.connection, owner.params)
        store = owner.runner.session_store
        owner.authority.sessions.pop(first['session_id'])
        retired = "agent:default:cli:retired"
        await asyncio.to_thread(store.fence_retired_routes, ["gone"], namespace="default")
        mirror = store.sessions_dir / "sessions.json"
        mirror.write_text(json.dumps({retired: {"session_id": "gone"}}))
        store._loaded = False
        store._entries.clear()
        save = store._persist_routing_data
        writer_threads = []

        def observe_repair(*args):
            writer_threads.append(threading.get_ident())
            return save(*args)

        monkeypatch.setattr(store, "_persist_routing_data", observe_repair)
        resent = await run_task(owner.connection, owner.params)
        assert resent["receipt"]["admission_id"] == first["receipt"]["admission_id"]
        assert writer_threads and threading.get_ident() not in writer_threads
        assert retired not in json.loads(mirror.read_text())
        assert first["session_id"] in owner.authority.sessions
    finally:
        await owner.close()
