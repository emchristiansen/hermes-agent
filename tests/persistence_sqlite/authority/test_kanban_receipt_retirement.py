"""Closed attempts leave recovery while exact retries retain their original launch policy."""
import json
import sqlite3
from contextlib import closing

import pytest

from persistence.authority.bindings import local_session_id
from persistence.sqlite.authority import kanban_receipts
from persistence.sqlite.conversation._store.local import POLICY_PREFIX
from tests.persistence_sqlite.authority import _admission_support as ledger
from tests.persistence_sqlite.authority.test_binding_local import PRINCIPAL, PROFILE, make_binding, seed


def board_at(path):
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE task_runs(id INTEGER PRIMARY KEY, task_id TEXT, claim_lock TEXT, ended_at REAL, status TEXT)")
        conn.execute("CREATE TABLE task_events(id INTEGER PRIMARY KEY, task_id TEXT, run_id INTEGER, kind TEXT, payload TEXT)")
        conn.execute("INSERT INTO task_runs VALUES (1,'card','claim',NULL,'running')")


def launch(store, board, request):
    sid = local_session_id(PROFILE, PRINCIPAL, request)
    context = json.dumps(dict(run_id=1, task_id='card', claim_lock='claim', db=str(board),
                              context='full card body' * 8000, goal_text='goal'), indent=2)
    binding = make_binding(sid, request_id=request, source='kanban', policy={'kanban_json': context})
    store.bindings.reserve(epoch=1, binding=binding, owner=None)
    return sid, context


def settle(store, sid, request):
    db = ledger.BackendSeed(store)
    ledger.admit(db, sid, request, principal_id=PRINCIPAL)
    ledger.settle(db, ledger.claim(db, sid))


def test_board_and_owner_must_both_finish_before_retiring(store, tmp_path):
    board = tmp_path / 'board.db'
    board_at(board)
    seed(store)
    sid, original = launch(store, board, 'run')
    second, _ = launch(store, board, 'other-run')
    settle(store, sid, 'run')
    store.bindings.retire_kanban_receipts(epoch=1, session_id=None)
    assert set(store.bindings.local_session_ids()) == {sid, second}
    with store.holder()._read_ctx() as conn:
        compact = conn.execute('SELECT value FROM state_meta WHERE key=?', (POLICY_PREFIX + sid,)).fetchone()[0]
        assert 'full card body' not in compact
        assert json.loads(json.loads(compact)['policy']['kanban_json'])['launch_context_ref'] == sid
    with closing(sqlite3.connect(board)) as conn, conn:
        conn.execute("UPDATE task_runs SET ended_at=1")
    store.bindings.retire_kanban_receipts(epoch=1, session_id=None)
    assert store.bindings.local_session_ids() == [second]
    assert set(store.bindings.boot_session_ids()) == {second}
    assert store.bindings.receipt(sid).policy['kanban_json'] == original
    store.runtime.store_viewer_close(1, session_id=sid, record='pending')
    store.bindings.retire_kanban_receipts(epoch=1, session_id=sid)
    assert sid in store.bindings.boot_session_ids()
    store.runtime.forget_viewer_close(1, session_id=sid, record='pending')
    store.bindings.retire_kanban_receipts(epoch=1, session_id=sid)
    assert sid not in store.bindings.local_session_ids()
    ledger.admit(ledger.BackendSeed(store), sid, 'follow-up', principal_id=PRINCIPAL)
    store.bindings.retire_kanban_receipts(epoch=1, session_id=sid)
    assert set(store.bindings.local_session_ids()) == {sid, second}


def test_legacy_sweep_resumes_after_committed_batch(store, tmp_path, monkeypatch):
    board = tmp_path / 'board.db'
    board_at(board)
    seed(store)
    holder = store.holder()
    originals = {}
    for request in ('first', 'second', 'third'):
        sid, original = launch(store, board, request)
        originals[sid] = original
        settle(store, sid, request)
        with holder._read_ctx() as conn:
            receipt = json.loads(conn.execute('SELECT value FROM state_meta WHERE key=?', (POLICY_PREFIX + sid,)).fetchone()[0])
        receipt['policy']['kanban_json'] = original
        holder.set_meta(POLICY_PREFIX + sid, json.dumps(receipt))
    holder._execute_write(lambda conn: conn.execute('DELETE FROM kanban_launch_contexts'))
    with closing(sqlite3.connect(board)) as conn, conn:
        conn.execute("UPDATE task_runs SET ended_at=1")
    monkeypatch.setattr(kanban_receipts, 'RECEIPT_BATCH', 1)
    monkeypatch.setattr(kanban_receipts, 'SWEEP_BATCHES', len(originals) + 1)
    write = holder._execute_write
    calls = []
    def interrupted(operation):
        if calls:
            raise InterruptedError('interrupted between batches')
        calls.append(True)
        return write(operation)
    with monkeypatch.context() as patch:
        patch.setattr(holder, '_execute_write', interrupted)
        with pytest.raises(InterruptedError):
            store.bindings.retire_kanban_receipts(epoch=1, session_id=None)
    assert len(store.bindings.local_session_ids()) == 2
    store.bindings.retire_kanban_receipts(epoch=1, session_id=None)
    assert store.bindings.local_session_ids() == []
    assert {sid: store.bindings.receipt(sid).policy['kanban_json'] for sid in originals} == originals


def test_handoff_releases_the_frozen_launch_context(store, tmp_path):
    board = tmp_path / 'board.db'
    board_at(board)
    seed(store)
    sid, _ = launch(store, board, 'handoff')
    holder = store.holder()
    holder._execute_write(lambda conn: conn.execute(
        "UPDATE sessions SET source='telegram', session_key='agent:main:telegram:dm:42' WHERE id=?", (sid,)))
    assert sid in store.bindings.release_handed_off_receipts(epoch=1, lanes=frozenset({'telegram'}))
    with holder._read_ctx() as conn:
        assert conn.execute('SELECT 1 FROM kanban_launch_contexts WHERE session_id=?', (sid,)).fetchone() is None

def test_reclaimed_attempt_requires_its_own_owner_marker(store, tmp_path):
    board = tmp_path / 'board.db'
    board_at(board)
    seed(store)
    sid, _ = launch(store, board, 'claimed')
    settle(store, sid, 'claimed')
    marker = json.dumps(dict(session_id=sid, request_id='claimed', db=str(store.store_path.resolve())))
    with closing(sqlite3.connect(board)) as conn, conn:
        conn.execute("UPDATE task_runs SET ended_at=1, status='reclaimed', claim_lock=NULL")
        conn.execute("INSERT INTO task_events(task_id,run_id,kind,payload) VALUES ('card',2,'owner_admitted',?)", (marker,))
    store.bindings.retire_kanban_receipts(epoch=1, session_id=sid)
    assert sid in store.bindings.local_session_ids()
    with closing(sqlite3.connect(board)) as conn, conn:
        conn.execute("INSERT INTO task_events(task_id,run_id,kind,payload) VALUES ('card',1,'owner_admitted',?)", (marker,))
    store.bindings.retire_kanban_receipts(epoch=1, session_id=sid)
    assert sid not in store.bindings.local_session_ids()


def test_maintenance_resumes_beyond_candidate_free_boot_batch(store, tmp_path, monkeypatch):
    seed(store)
    holder = store.holder()
    board = tmp_path / 'board.db'
    board_at(board)
    sid, _ = launch(store, board, 'later')
    settle(store, sid, 'later')
    with closing(sqlite3.connect(board)) as conn, conn:
        conn.execute("UPDATE task_runs SET ended_at=1")
    first = POLICY_PREFIX + '!first'
    holder.set_meta(first, json.dumps({'policy': {'source': 'cli'}}))
    monkeypatch.setattr(kanban_receipts, 'RECEIPT_BATCH', 1)
    store.bindings.retire_kanban_receipts(epoch=1, session_id=None)
    assert sid in store.bindings.local_session_ids()
    with holder._read_ctx() as conn:
        assert conn.execute('SELECT value FROM state_meta WHERE key=?', (kanban_receipts._CURSOR,)).fetchone()[0] == first
    store.bindings.retire_kanban_receipts(epoch=1, session_id=None)
    assert sid not in store.bindings.local_session_ids()
