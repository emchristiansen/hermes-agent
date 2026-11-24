"""Consultation custody excludes real FIFO claims and worker registration."""
import pytest

from hermes_state import SessionDB
import hermes_state_runtime as rt


def test_consultation_fence_blocks_fifo_until_release_and_survives_restart(tmp_path):
    with SessionDB(tmp_path / 'state.db') as db:
        db.create_session('original', source='kanban')
        epoch = rt.begin_runtime_epoch(db, instance_id='owner')
        token = rt.acquire_consultation_fence(db, epoch=epoch, session_id='original', request_id='q1')
        rt.admit_session_input(db, epoch=epoch, principal_id='human', session_id='original',
                               request_id='later', payload={'text': 'later'})
        assert rt.claim_session_input(db, epoch=epoch, session_id='original') is None
        with pytest.raises(rt.RuntimeStoreError):
            rt.register_worker_execution(db, epoch=epoch, execution_id='other', session_id='original',
                generation=db.get_session('original')['runtime_generation'], kind='compute', adoption_secret='x')
        epoch2 = rt.begin_runtime_epoch(db, instance_id='restarted')
        rt.recover_session_inputs(db, epoch=epoch2)
        with pytest.raises(rt.RuntimeStoreError, match='unknown_execution'):
            rt.claim_session_input(db, epoch=epoch2, session_id='original')
        with pytest.raises(rt.RuntimeStoreError):
            rt.release_consultation_fence(db, epoch=epoch2, session_id='original', token=token)
        with pytest.raises(rt.RuntimeStoreError, match='unknown_execution'):
            rt.claim_session_input(db, epoch=epoch2, session_id='original')


def test_reset_cannot_discard_an_unreconciled_consultation(tmp_path):
    from tests.gateway.test_unknown_resolution_physical_worker import _local_reset
    with SessionDB(tmp_path / 'state.db') as db:
        epoch = rt.begin_runtime_epoch(db, instance_id='owner')
        logical = _local_reset(db, epoch, 'logical', 'physical')
        rt.acquire_consultation_fence(db, epoch=epoch, session_id='physical', request_id='q1')
        epoch = rt.begin_runtime_epoch(db, instance_id='restarted')
        rt.recover_session_inputs(db, epoch=epoch)
        before = db.get_session(logical)
        with pytest.raises(rt.RuntimeStoreError, match='unknown_execution'):
            rt.mutate_runtime_session(db, epoch=epoch, principal_id='human', session_id=logical,
                request_id='reset', expected_revision=before['runtime_revision'],
                expected_generation=before['runtime_generation'], operation='reset', payload={})
        assert db._read_one('SELECT status FROM worker_executions')[0] == 'unknown'


def test_consultation_fence_release_unblocks_fifo(tmp_path):
    with SessionDB(tmp_path / 'state.db') as db:
        db.create_session('original', source='kanban')
        epoch = rt.begin_runtime_epoch(db, instance_id='owner')
        token = rt.acquire_consultation_fence(db, epoch=epoch, session_id='original', request_id='q1')
        rt.admit_session_input(db, epoch=epoch, principal_id='human', session_id='original',
                               request_id='later', payload={'text': 'later'})
        assert rt.claim_session_input(db, epoch=epoch, session_id='original') is None
        rt.release_consultation_fence(db, epoch=epoch, session_id='original', token=token)
        assert rt.claim_session_input(db, epoch=epoch, session_id='original')['request_id'] == 'later'


def test_consultation_fence_refuses_active_admission(tmp_path):
    with SessionDB(tmp_path / 'state.db') as db:
        db.create_session('original', source='kanban')
        epoch = rt.begin_runtime_epoch(db, instance_id='owner')
        rt.admit_session_input(db, epoch=epoch, principal_id='human', session_id='original',
                               request_id='active', payload={'text': 'active'})
        assert rt.claim_session_input(db, epoch=epoch, session_id='original') is not None
        with pytest.raises(rt.RuntimeStoreError):
            rt.acquire_consultation_fence(db, epoch=epoch, session_id='original', request_id='q1')


def test_consultation_fence_is_lineage_scoped(tmp_path):
    from tests.gateway.test_unknown_resolution_physical_worker import _local_reset
    with SessionDB(tmp_path / 'state.db') as db:
        epoch = rt.begin_runtime_epoch(db, instance_id='owner')
        logical = _local_reset(db, epoch, 'logical', 'physical')
        db.create_session('unrelated', source='kanban')
        token = rt.acquire_consultation_fence(db, epoch=epoch, session_id='physical', request_id='q1')
        for sid in (logical, 'unrelated'):
            rt.admit_session_input(db, epoch=epoch, principal_id='human', session_id=sid,
                                   request_id='later', payload={'text': 'later'})
        assert rt.claim_session_input(db, epoch=epoch, session_id=logical) is None
        assert rt.claim_session_input(db, epoch=epoch, session_id='unrelated') is not None
        rt.release_consultation_fence(db, epoch=epoch, session_id='physical', token=token)
        assert rt.claim_session_input(db, epoch=epoch, session_id=logical) is not None
        with pytest.raises(rt.RuntimeStoreError):
            rt.acquire_consultation_fence(db, epoch=epoch, session_id='physical', request_id='q2')


def test_started_logical_input_blocks_physical_consultation_before_worker_reservation(tmp_path):
    """A claimed input owns the lineage even before its child is reserved."""
    from tests.gateway.test_unknown_resolution_physical_worker import _local_reset
    with SessionDB(tmp_path / 'state.db') as db:
        epoch = rt.begin_runtime_epoch(db, instance_id='owner')
        logical = _local_reset(db, epoch, 'logical', 'physical')
        rt.admit_session_input(db, epoch=epoch, principal_id='human', session_id=logical,
                               request_id='work', payload={'text': 'work'})
        assert rt.claim_session_input(db, epoch=epoch, session_id=logical) is not None
        with pytest.raises(rt.RuntimeStoreError, match='unknown_execution'):
            rt.acquire_consultation_fence(db, epoch=epoch, session_id='physical', request_id='question')
        assert db._read_one("SELECT COUNT(*) FROM worker_executions WHERE execution_id LIKE 'consultation:%'")[0] == 0
