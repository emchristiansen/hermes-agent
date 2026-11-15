"""Normal claim/replay/finalizer contract after in-place board restore."""
import json
import os
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_connect import connect
from gateway.session_contract import Principal
from gateway.session_kanban import build_kanban_policy, claim_request, _record_worker_result, worker_result


def make_claim(tmp_path, monkeypatch):
    for key in ('HERMES_KANBAN_DB', 'HERMES_KANBAN_TASK', 'HERMES_KANBAN_RUN_ID', 'HERMES_KANBAN_INCARNATION', 'HERMES_KANBAN_TASK_INCARNATION', 'HERMES_DELEGATED_CHILD'):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('HERMES_KANBAN_HOME', str(tmp_path))
    monkeypatch.setattr('hermes_cli.profiles.resolve_profile_env', lambda name: str(tmp_path))
    kb.create_board('owned')
    path = kb.kanban_db_path(board='owned')
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    with closing(connect(path)) as conn:
        tid = kb.create_task(conn, title='restore contract', assignee='default', workspace_kind='dir', workspace_path=str(workspace))
    return path, tid


def allocate(path, tid):
    with closing(connect(path)) as conn:
        task = kb.claim_task(conn, tid, claimer='same-host:123')
        run = kb.get_run(conn, task.current_run_id)
    return dict(board='owned', db=str(path), task_id=tid, run_id=run.id, claim_lock=task.claim_lock,
                incarnation=run.incarnation)


def policy(tmp_path, params):
    actor = Principal('dispatcher', str(tmp_path), frozenset({'session:create'}), 'transport')
    connection = SimpleNamespace(authority=SimpleNamespace(profile_id=str(tmp_path)), actor=actor, native_owner=True)
    config = {'model': {'default': 'test-model', 'provider': 'custom'}, 'platform_toolsets': {'cli': ['terminal']}}
    return build_kanban_policy(connection, params, config)[0]


def bind_and_finish(path, params):
    # Interpreter-finalizer event contract; normal end-to-end spawn is covered separately.
    with closing(connect(path)) as conn, kb.write_txn(conn):
        kb._append_event(conn, params['task_id'], 'worker_bound',
            {'pid': os.getpid(), 'claim_lock': params['claim_lock'], 'incarnation': params['incarnation']},
            run_id=params['run_id'])
    _record_worker_result(params, 0, 'done')


def test_new_claim_policy_replay_and_own_final_result(tmp_path, monkeypatch):
    path, tid = make_claim(tmp_path, monkeypatch)
    params = allocate(path, tid)
    assert len(params['incarnation']) == 64
    frozen = policy(tmp_path, params)
    assert json.loads(frozen.kanban_json)['incarnation'] == params['incarnation']
    assert claim_request(params) == claim_request(params)
    bind_and_finish(path, params)
    assert worker_result(path, params)['incarnation'] == params['incarnation']
    with closing(connect(path)) as conn:
        assert kb.complete_task(conn, tid, summary='matching result', expected_run_id=params['run_id'])
        assert kb.get_run(conn, params['run_id']).incarnation == params['incarnation']


def test_restore_integer_reuse_refuses_old_policy_result_and_worker_completion(tmp_path, monkeypatch):
    path, tid = make_claim(tmp_path, monkeypatch)
    saved = tmp_path / 'snapshot.db'
    with closing(connect(path)) as conn, sqlite3.connect(saved) as target:
        conn.backup(target)
    old = allocate(path, tid)
    policy(tmp_path, old)
    bind_and_finish(path, old)
    inode = path.stat().st_ino
    with sqlite3.connect(saved) as source, sqlite3.connect(path) as target:
        source.backup(target)
    assert path.stat().st_ino == inode
    new = allocate(path, tid)
    assert old['run_id'] == new['run_id'] and old['claim_lock'] == new['claim_lock']
    assert old['incarnation'] != new['incarnation']
    assert claim_request(old) != claim_request(new)
    from hermes_state_runtime import RuntimeStoreError
    with pytest.raises(RuntimeStoreError, match='stale_kanban_claim'):
        policy(tmp_path, old)
    policy(tmp_path, new)
    bind_and_finish(path, new)
    assert worker_result(path, old) == {}
    assert worker_result(path, new)['incarnation'] == new['incarnation']
    # An old interpreter's finally must not append a result to the replacement attempt.
    _record_worker_result(old, 1, 'stale result')
    assert worker_result(path, new)['last_output'] == 'done'
    for key, value in {'HERMES_KANBAN_DB': str(path), 'HERMES_KANBAN_TASK': tid,
                       'HERMES_KANBAN_RUN_ID': str(old['run_id']), 'HERMES_KANBAN_INCARNATION': old['incarnation']}.items():
        monkeypatch.setenv(key, value)
    with closing(connect(path)) as conn:
        with pytest.raises(PermissionError, match='stale_kanban_incarnation'):
            kb.complete_task(conn, tid, summary='old interpreter', expected_run_id=old['run_id'])
        assert kb.get_task(conn, tid).status == 'running'
    monkeypatch.setenv('HERMES_KANBAN_INCARNATION', new['incarnation'])
    with closing(connect(path)) as conn:
        monkeypatch.setenv('HERMES_KANBAN_TASK_INCARNATION', kb.get_task(conn, tid).incarnation)
        assert kb.complete_task(conn, tid, summary='new interpreter', expected_run_id=new['run_id'])


def test_supported_postallocation_restore_cannot_requalify_invalidated_writer(tmp_path, monkeypatch):
    from gateway.runtime_ownership import ProfileOwnership
    from hermes_cli.backup import create_quick_snapshot, restore_quick_snapshot
    from hermes_state_runtime import RuntimeStoreError
    path, tid = make_claim(tmp_path, monkeypatch)
    old = allocate(path, tid)
    # Finalizer seam fixture; real private-worker startup is separately composed.
    with closing(connect(path)) as conn, kb.write_txn(conn):
        kb._append_event(conn, tid, 'worker_bound',
            {'pid': os.getpid(), 'claim_lock': old['claim_lock'], 'incarnation': old['incarnation']},
            run_id=old['run_id'])
    snap = create_quick_snapshot(hermes_home=tmp_path)
    assert snap
    inode = path.stat().st_ino
    owner = ProfileOwnership()
    owner.reserve([tmp_path])
    try:
        assert restore_quick_snapshot(snap, hermes_home=tmp_path) is False
    finally:
        owner.close()
    # Supported failure invalidates the old attempt before offline restoration.
    with closing(connect(path)) as conn:
        assert kb.reclaim_task(conn, tid, reason='lost executor')
    assert restore_quick_snapshot(snap, hermes_home=tmp_path)
    assert path.stat().st_ino == inode
    # No new allocation between restore and the stale callback/acquirer check.
    _record_worker_result(old, 0, 'stale finally')
    assert worker_result(path, old) == {}
    with closing(connect(path)) as conn:
        run = kb.get_run(conn, old['run_id'])
        assert run.id == old['run_id'] and run.incarnation is None
        assert kb.get_task(conn, tid).incarnation is None
    with pytest.raises(RuntimeStoreError, match='stale_kanban_claim'):
        policy(tmp_path, old)
    for key, value in {'HERMES_KANBAN_DB': str(path), 'HERMES_KANBAN_TASK': tid,
                       'HERMES_KANBAN_RUN_ID': str(old['run_id']), 'HERMES_KANBAN_INCARNATION': old['incarnation']}.items():
        monkeypatch.setenv(key, value)
    with closing(connect(path)) as conn:
        with pytest.raises(PermissionError, match='stale_kanban_incarnation'):
            kb.complete_task(conn, tid, summary='stale', expected_run_id=old['run_id'])


def test_historical_run_migration_does_not_mint_identity(tmp_path, monkeypatch):
    path, tid = make_claim(tmp_path, monkeypatch)
    with closing(connect(path)) as conn:
        conn.execute("INSERT INTO task_runs(task_id,status,started_at) VALUES(?,'done',1)", (tid,))
        rid = conn.execute('SELECT last_insert_rowid()').fetchone()[0]
    kb.init_db(path)
    with closing(connect(path)) as conn:
        assert kb.get_run(conn, rid).incarnation is None


def test_task_reopen_hold_rejects_restored_terminal_snapshot(tmp_path, monkeypatch):
    path, tid = make_claim(tmp_path, monkeypatch)
    params = allocate(path, tid)
    with closing(connect(path)) as conn:
        initial = kb.get_task(conn, tid).incarnation
        assert len(initial) == 64
        assert kb.complete_task(conn, tid, summary='first lifecycle', expected_run_id=params['run_id'])
        assert kb.get_task(conn, tid).incarnation == initial
        saved = tmp_path / 'terminal.db'
        with sqlite3.connect(saved) as target:
            conn.backup(target)
        # Exact terminal-to-ready database transition, also covered by its producer trigger.
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='ready' WHERE id=?", (tid,))
        acquired = kb.get_task(conn, tid)
        assert acquired.current_run_id is None and acquired.incarnation != initial
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='ready' WHERE id=?", (tid,))
        assert kb.get_task(conn, tid).incarnation == acquired.incarnation
    inode = path.stat().st_ino
    with sqlite3.connect(saved) as source, sqlite3.connect(path) as target:
        source.backup(target)
    assert path.stat().st_ino == inode
    with closing(connect(path)) as conn:
        terminal = kb.get_task(conn, tid)
        assert terminal.status == 'done' and terminal.current_run_id is None
        assert terminal.incarnation != acquired.incarnation
        assert kb.get_run(conn, params['run_id']).incarnation == params['incarnation']
