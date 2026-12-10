"""Admission worker identity: portable outbox paths and fail-closed persisted ownership links.

The fork's legacy-importer collision cases (arbitrary imported admission ids such as ``a:g2`` colliding with a
claim-scoped execution key) were removed: upstream v0.23.5 removed the legacy admissions importer
(``import_legacy_session_admissions``), so no admission id is caller-chosen any more. The claim-scoped reservation
and legacy-spelling disambiguation for rows already in a store are pinned by
``tests/persistence_sqlite/authority/test_fork_runtime_port.py``.

Real SQLite epochs, claims, reservations, adoption and worker persistence. Incidental externality: an EOF-only
child stands in for the worker.
"""
import json

import pytest

from agent.managed_worker import outbox_dir
from gateway.session_authority import admission_row
from gateway.session_contract import SessionRef
from gateway.session_controls import AuthorityConnection
from persistence.core.errors import AuthorityRefusal
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_session
from tests.gateway.test_delivery22_follower_scope import (
    Peer, _end_child, _inert_child, _owner, _person_head, _reserve, _runner,
)


def _snapshot(db):
    with raw_holder(db)._read_ctx() as conn:
        return ([tuple(row) for row in conn.execute('SELECT * FROM worker_executions ORDER BY execution_id')],
                [tuple(row) for row in conn.execute('SELECT * FROM worker_receipts ORDER BY execution_id, sequence')])


async def _claimed(tmp_path, monkeypatch):
    """One person's admission on ``s``, claimed by a live owner (the authority mints its id)."""
    store, runner = _runner(tmp_path, monkeypatch, [])
    db = store.persistence
    seed_session(db, 's', 'telegram')
    authority = await _owner(runner, 'owner')
    authority._schedule = lambda ref: None
    actor = AuthorityConnection(authority, Peer(), {'user_id': 'human'}).actor
    admission_id = await _person_head(authority, actor, SessionRef('p', 's'))
    row = admission_row(db.admissions.claim(epoch=authority.epoch, session_id='s'))
    assert row['admission_id'] == admission_id
    return store, db, authority, row


def test_outbox_retains_exact_legacy_pending_journal_and_isolates_foreign_id(tmp_path):
    first, second = 'admission-worker:a:g2', 'admission-worker:a-g2'
    legacy = tmp_path / 'worker-outboxes' / first.replace(':', '-')
    legacy.mkdir(parents=True)
    original = json.dumps({'scope': {'execution_id': first}, 'pending': [{'original': 'retained'}]}).encode()
    (legacy / 'pending.json').write_bytes(original)
    assert outbox_dir(tmp_path, first) == legacy
    assert outbox_dir(tmp_path, second) != legacy
    assert (legacy / 'pending.json').read_bytes() == original
    # When the other spelling held the journal, the first spelling must use v2.
    (legacy / 'pending.json').write_text(json.dumps({'scope': {'execution_id': second}}))
    assert outbox_dir(tmp_path, second) == legacy
    assert outbox_dir(tmp_path, first) != legacy


def test_outbox_encoded_path_is_case_sensitive_portable_and_no_prefix_alias(tmp_path):
    keys = ['admission-worker:a:g2', 'admission-worker:A:g2', 'admission-worker:a-g2',
            'admission-worker:a:g2:g3', 'admission-worker:a:g2-g3', 'admission-worker:a', 'admission-worker:A']
    paths = [outbox_dir(tmp_path, key) for key in keys]
    assert len({str(path).casefold() for path in paths}) == len(keys)
    assert all(len(part) <= 200 for path in paths for part in path.relative_to(tmp_path).parts)
    assert all(not a.is_relative_to(b) and not b.is_relative_to(a)
               for index, a in enumerate(paths) for b in paths[index + 1:])


@pytest.mark.parametrize('kind', ['symlink', 'malformed', 'both-journals'])
def test_outbox_refuses_unsafe_or_ambiguous_retained_state(tmp_path, kind):
    key = 'admission-worker:a:g2'
    root = tmp_path / 'worker-outboxes'
    root.mkdir()
    legacy = root / 'admission-worker-a-g2'
    legacy.mkdir()
    if kind == 'symlink':
        (root / 'v2').symlink_to(tmp_path, target_is_directory=True)
        expected = 'unsafe_outbox'
    elif kind == 'malformed':
        (legacy / 'pending.json').write_text('not json')
        expected = 'invalid_outbox_identity'
    else:
        current = outbox_dir(tmp_path, key)
        current.mkdir(parents=True)
        (current / 'pending.json').write_text('{}')
        (legacy / 'pending.json').write_text(json.dumps({'scope': {'execution_id': key}}))
        expected = 'outbox_identity_conflict'
    with pytest.raises(ValueError, match=expected):
        outbox_dir(tmp_path, key)


@pytest.mark.asyncio
@pytest.mark.parametrize('damage', ['null-list', 'null-owner', 'missing-owner', 'duplicate-link'])
async def test_invalid_persisted_ownership_fails_closed(tmp_path, monkeypatch, damage):
    from persistence.sqlite.workers._admission_workers import _CLAIMS_KEY, _OWNER_KEY, admission_worker_rows
    store, db, authority, row = await _claimed(tmp_path, monkeypatch)
    admission_id = row['admission_id']
    child = None
    try:
        child = _inert_child()
        scope = _reserve(authority, row, child, state='finished')
        before = _snapshot(db)

        def corrupt(conn):
            if damage == 'missing-owner':
                conn.execute('DELETE FROM state_meta WHERE key=?', (_OWNER_KEY + scope['execution_id'],))
            elif damage == 'duplicate-link':
                conn.execute('UPDATE state_meta SET value=? WHERE key=?',
                             (json.dumps([scope['execution_id']] * 2), _CLAIMS_KEY + admission_id))
            else:
                key = _CLAIMS_KEY + admission_id if damage == 'null-list' else _OWNER_KEY + scope['execution_id']
                conn.execute('UPDATE state_meta SET value=? WHERE key=?', ('null', key))
        raw_holder(db)._execute_write(corrupt)
        with raw_holder(db)._read_ctx() as conn:
            with pytest.raises(AuthorityRefusal, match='admission_conflict'):
                admission_worker_rows(conn, admission_id)
        assert _snapshot(db) == before
    finally:
        if child is not None and child.poll() is None:
            assert _end_child(child) == 0
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_terminal_retirement_keeps_linked_worker_receipts_readable(tmp_path, monkeypatch):
    from persistence.sqlite.conversation._store.retirement import retire_terminal_receipts
    from persistence.sqlite.conversation._store.terminal import WORKER_PREFIX
    from persistence.sqlite.workers._admission_workers import admission_worker_rows
    store, db, authority, row = await _claimed(tmp_path, monkeypatch)
    admission_id = row['admission_id']
    child = None
    try:
        child = _inert_child()
        scope = _reserve(authority, row, child, state='finished')
        assert _end_child(child) == 0
        db.admissions.settle(epoch=authority.epoch, admission_id=admission_id,
                             generation=row['generation'], outcome='completed')
        holder = raw_holder(db)
        with holder._read_ctx() as conn:
            before = dict(conn.execute('SELECT * FROM worker_executions WHERE execution_id=?',
                                       (scope['execution_id'],)).fetchone())
            receipts = [dict(r) for r in conn.execute(
                'SELECT sequence,payload_digest,result_json FROM worker_receipts WHERE execution_id=?',
                (scope['execution_id'],))]
        holder._execute_write(lambda conn: retire_terminal_receipts(conn, ['s'], media_root=str(tmp_path / 'media')))
        with holder._read_ctx() as conn:
            assert [tuple(r) for r in admission_worker_rows(conn, admission_id)] == [(scope['execution_id'], 'terminal', 1)]
            archived = json.loads(conn.execute('SELECT value FROM state_meta WHERE key=?',
                                              (WORKER_PREFIX + scope['execution_id'],)).fetchone()[0])
        assert all(archived[key] == value for key, value in before.items())
        assert archived['receipts'] == receipts
    finally:
        if child is not None and child.poll() is None:
            assert _end_child(child) == 0
        store.close_all_db_handles()
