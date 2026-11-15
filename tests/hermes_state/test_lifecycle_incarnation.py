"""Restored integer counters cannot certify a different acquired lifecycle.

These exercise the normal producer, supported read, gateway result finalizer and
idle-boundary writer. Refdata's separate Rust adapter composition remains its
owner's integration acceptance, not a claim made by these contract tests.
"""
import sqlite3

import pytest

from hermes_state import SessionDB
from hermes_state_incarnation import session_incarnation
from hermes_state_local import end_idle_local_session
import hermes_state_runtime as rt
from gateway.session_results import finish_result


def snapshot(db, path):
    with sqlite3.connect(path) as out:
        db._conn.backup(out)


def restore(path, snapshot_path):
    inode = path.stat().st_ino
    with sqlite3.connect(snapshot_path) as source, sqlite3.connect(path) as target:
        source.backup(target)
    assert path.stat().st_ino == inode


def claim(db, epoch, request='input'):
    args = dict(epoch=epoch, principal_id='human', session_id='s', request_id=request, payload={'text': request})
    admitted = rt.admit_session_input(db, **args)
    assert rt.admit_session_input(db, **args)['admission_id'] == admitted['admission_id']
    row = rt.claim_session_input(db, epoch=epoch, session_id='s')
    assert row['admission_id'] == admitted['admission_id']
    return row


def finish(db, epoch, row):
    return finish_result(db, epoch=epoch, row=row, response='done', outcome='completed',
                         prepared=('completed', {'result': {'final_response': 'done', 'messages': []}}))[0]


def qualified(held, observed):
    # The producer certificate is only ONE prerequisite of a consumer's release.
    return bool(held['incarnation'] and held['generation'] == observed['generation']
                and held['incarnation'] == observed['incarnation'] == observed['terminal_incarnation'])


def test_normal_generation_read_and_matching_terminal_certificate(tmp_path):
    with SessionDB(db_path=tmp_path / 'state.db') as db:
        db.create_session('s', source='cli')
        zero = session_incarnation(db, 's')
        assert len(zero['incarnation']) == 64
        db.create_session('s', source='cli')
        assert session_incarnation(db, 's') == zero  # constructor replay
        epoch = rt.begin_runtime_epoch(db, instance_id='first-owner')
        row = claim(db, epoch)
        held = session_incarnation(db, 's')
        assert held['incarnation'] != zero['incarnation']
        assert not qualified(held, held)
        settled = finish(db, epoch, row)
        assert settled['generation_incarnation'] == settled['settled_incarnation'] == held['incarnation']
        assert end_idle_local_session(db, epoch=epoch, session_id='s', target_id='s', reason='cli_close',
                                      expected_incarnation=held['incarnation']) == 1
        assert qualified(held, session_incarnation(db, 's'))
        assert finish(db, epoch, row)['admission_id'] == row['admission_id']  # final-result replay
        db.reopen_session('s')
        assert session_incarnation(db, 's')['incarnation'] != held['incarnation']
        assert session_incarnation(db, 's')['terminal_incarnation'] is None
        assert not qualified(held, session_incarnation(db, 's'))


def test_reopen_without_input_cannot_alias_older_terminal_snapshot(tmp_path):
    path, saved = tmp_path / 'state.db', tmp_path / 'terminal.db'
    with SessionDB(db_path=path) as db:
        db.create_session('s', source='cli')
        epoch = rt.begin_runtime_epoch(db, instance_id='owner')
        row = claim(db, epoch)
        finish(db, epoch, row)
        terminal = session_incarnation(db, 's')
        end_idle_local_session(db, epoch=epoch, session_id='s', target_id='s', reason='cli_close',
                               expected_incarnation=terminal['incarnation'])
        snapshot(db, saved)
        db.reopen_session('s')  # no additional admission/generation claim
        held = session_incarnation(db, 's')
        assert held['generation'] == terminal['generation']
        assert held['incarnation'] != terminal['incarnation']
        assert held['terminal_incarnation'] is None
        db.reopen_session('s')  # unchanged open-state replay is not another lifecycle
        assert session_incarnation(db, 's') == held
    restore(path, saved)
    with SessionDB(db_path=path) as db:
        observed = session_incarnation(db, 's')
        assert qualified(terminal, observed)
        assert not qualified(held, observed)


def test_restore_reuses_generation_not_incarnation_and_refuses_old_finalizer(tmp_path):
    path, saved = tmp_path / 'state.db', tmp_path / 'snapshot.db'
    with SessionDB(db_path=path) as db:
        db.create_session('s', source='cli')
        epoch = rt.begin_runtime_epoch(db, instance_id='same-owner')
        args = dict(epoch=epoch, principal_id='human', session_id='s', request_id='input', payload={'text': 'input'})
        rt.admit_session_input(db, **args)
        snapshot(db, saved)  # after input admission, before allocating the generation
        old = rt.claim_session_input(db, epoch=epoch, session_id='s')
        held = session_incarnation(db, 's')
    restore(path, saved)
    with SessionDB(db_path=path) as db:
        new = rt.claim_session_input(db, epoch=epoch, session_id='s')
        assert new['admission_id'] == old['admission_id']  # deliberately hardest same-admission case
        assert new['generation'] == old['generation']
        assert new['generation_incarnation'] != old['generation_incarnation']
        with pytest.raises(rt.RuntimeStoreError, match='stale_generation'):
            finish(db, epoch, old)
        finish(db, epoch, new)
        current = session_incarnation(db, 's')
        with pytest.raises(rt.RuntimeStoreError, match='stale_generation'):
            end_idle_local_session(db, epoch=epoch, session_id='s', target_id='s', reason='cli_close',
                                   expected_incarnation=held['incarnation'])
        end_idle_local_session(db, epoch=epoch, session_id='s', target_id='s', reason='cli_close',
                               expected_incarnation=current['incarnation'])
        observed = session_incarnation(db, 's')
        assert not qualified(held, observed)
        assert qualified(current, observed)


def test_restart_preserves_identity_and_terminal_tombstone(tmp_path):
    path = tmp_path / 'state.db'
    with SessionDB(db_path=path) as db:
        db.create_session('s', source='cli')
        epoch = rt.begin_runtime_epoch(db, instance_id='owner')
        row = claim(db, epoch)
        finish(db, epoch, row)
        held = session_incarnation(db, 's')
        identity = row['admission_id']
    with SessionDB(db_path=path) as db:
        assert session_incarnation(db, 's') == held
        epoch = rt.begin_runtime_epoch(db, instance_id='successor')
        live = db.get_session('s')
        rt.mutate_runtime_session(db, epoch=epoch, principal_id='human', session_id='s', request_id='delete',
            expected_revision=live['runtime_revision'], expected_generation=live['runtime_generation'],
            operation='delete', payload={})
        terminal = rt.get_session_admission(db, admission_id=identity)
        assert terminal['admission_id'] == identity and terminal['status'] == 'terminal'
        assert terminal['generation_incarnation'] == terminal['settled_incarnation'] == held['incarnation']
        replay = rt.admit_session_input(db, epoch=epoch, principal_id='human', session_id='s',
                                       request_id='input', payload={'text': 'input'})
        assert replay['admission_id'] == identity


def test_legacy_open_does_not_certify_history_and_next_generation_is_fresh(tmp_path):
    path = tmp_path / 'state.db'
    with SessionDB(db_path=path) as db:
        db.create_session('s', source='cli')
        db._execute_write(lambda c: c.execute('UPDATE sessions SET runtime_incarnation=NULL WHERE id=?', ('s',)))
    with SessionDB(db_path=path) as db:
        assert session_incarnation(db, 's')['incarnation'] is None
        epoch = rt.begin_runtime_epoch(db, instance_id='owner')
        row = claim(db, epoch)
        assert len(row['generation_incarnation']) == 64
        # A legacy integer-only finalizer remains compatible but cannot certify release.
        rt.settle_session_input(db, epoch=epoch, admission_id=row['admission_id'], generation=row['generation'], outcome='completed')
        held = session_incarnation(db, 's')
        end_idle_local_session(db, epoch=epoch, session_id='s', target_id='s', reason='cli_close',
                               expected_incarnation=held['incarnation'])
        assert not qualified(held, session_incarnation(db, 's'))


def test_generation_change_rolls_back_identity_atomically(tmp_path):
    with SessionDB(db_path=tmp_path / 'state.db') as db:
        db.create_session('s', source='cli')
        before = session_incarnation(db, 's')
        def fail(conn):
            conn.execute('UPDATE sessions SET runtime_generation=runtime_generation+1 WHERE id=?', ('s',))
            assert conn.execute('SELECT runtime_incarnation FROM sessions WHERE id=?', ('s',)).fetchone()[0] != before['incarnation']
            raise RuntimeError('rollback')
        with pytest.raises(RuntimeError, match='rollback'):
            db._execute_write(fail)
        assert session_incarnation(db, 's') == before


def test_closed_completion_claim_already_allocated_the_reopened_identity(tmp_path):
    with SessionDB(db_path=tmp_path / 'state.db') as db:
        db.create_session('s', source='cli')
        db.end_session('s', 'cli_close')
        old = session_incarnation(db, 's')
        epoch = rt.begin_runtime_epoch(db, instance_id='owner')
        row = claim(db, epoch)
        assert row['generation_incarnation'] != old['incarnation']
        # A completion note becomes a real turn when a viewer is present.
        # Reopening must not invalidate the identity already claimed for that turn.
        db.reopen_session('s')
        assert session_incarnation(db, 's')['incarnation'] == row['generation_incarnation']
        assert finish(db, epoch, row)['settled_incarnation'] == row['generation_incarnation']


def test_delivered_steer_settles_under_the_receiving_claim_identity(tmp_path):
    with SessionDB(db_path=tmp_path / 'state.db') as db:
        db.create_session('s', source='cli')
        epoch = rt.begin_runtime_epoch(db, instance_id='owner')
        row = claim(db, epoch)
        second = rt.admit_session_input(db, epoch=epoch, principal_id='human', session_id='s',
                                       request_id='steer', payload={'text': 'second'})
        transferred, fresh = rt.steer_session_input(db, epoch=epoch, admission_id=second['admission_id'],
                                                   generation=row['generation'])
        assert fresh and transferred['generation_incarnation'] == row['generation_incarnation']
        assert transferred['settled_incarnation'] is None
        rt.settle_session_input(db, epoch=epoch, admission_id=row['admission_id'], generation=row['generation'],
                                outcome='completed', expected_incarnation=row['generation_incarnation'],
                                _transfers={second['admission_id']: True})
        settled = rt.get_session_admission(db, admission_id=second['admission_id'])
        assert settled['outcome'] == 'steered'
        assert settled['generation_incarnation'] == settled['settled_incarnation'] == row['generation_incarnation']
        end_idle_local_session(db, epoch=epoch, session_id='s', target_id='s', reason='cli_close',
                               expected_incarnation=row['generation_incarnation'])
        assert session_incarnation(db, 's')['terminal_incarnation'] == row['generation_incarnation']


def test_supported_state_restore_preserves_epoch_fence_after_allocation(tmp_path, monkeypatch):
    from hermes_cli.backup import create_quick_snapshot, restore_quick_snapshot
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    path = tmp_path / 'state.db'
    with SessionDB(db_path=path) as db:
        db.create_session('s', source='cli')
        old_epoch = rt.begin_runtime_epoch(db, instance_id='original')
        row = claim(db, old_epoch)
    saved = create_quick_snapshot(hermes_home=tmp_path)
    assert saved
    with SessionDB(db_path=path) as db:
        successor_epoch = rt.begin_runtime_epoch(db, instance_id='replacement')
    inode = path.stat().st_ino
    assert restore_quick_snapshot(saved, hermes_home=tmp_path)
    assert path.stat().st_ino == inode
    with SessionDB(db_path=path) as db:
        assert session_incarnation(db, 's')['incarnation'] == row['generation_incarnation']
        assert db._conn.execute('SELECT epoch FROM runtime_epoch').fetchone()[0] == successor_epoch
        with pytest.raises(rt.RuntimeStoreError, match='stale_epoch'):
            finish(db, old_epoch, row)
