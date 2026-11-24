"""Steering with a lost owner is retryable rather than silently settled."""
from hermes_state import SessionDB
import hermes_state_runtime as rt


def test_worker_loss_requeues_transfer_committed_after_snapshot(tmp_path):
    from types import SimpleNamespace
    from gateway.session_worker_reservation import lose_admission_worker

    db = SessionDB(tmp_path / 'state.db')
    try:
        db.create_session('s', source='cli')
        epoch = rt.begin_runtime_epoch(db, instance_id='owner')
        def submit(request):
            return rt.admit_session_input(db, epoch=epoch, principal_id='p', session_id='s',
                                          request_id=request, payload={'text': request})
        submit('running')
        running = rt.claim_session_input(db, epoch=epoch, session_id='s')
        rt.register_worker_execution(db, epoch=epoch, execution_id='worker', session_id='s',
                                     generation=running['generation'], kind='compute', adoption_secret='fixture')
        late = submit('late')
        # Simulates a transfer committing after the owner's empty in-memory snapshot.
        rt.steer_session_input(db, epoch=epoch, admission_id=late['admission_id'], generation=running['generation'])
        authority = SimpleNamespace(db=db)
        scope = {'epoch': epoch, 'generation': running['generation'], 'execution_id': 'worker'}
        lose_admission_worker(authority, running, scope, transfers={})
        assert rt.get_session_admission(db, admission_id=late['admission_id'])['status'] == 'queued'
        assert rt.get_session_admission(db, admission_id=running['admission_id'])['status'] == 'unknown'
    finally:
        db.close()


def test_restart_requeues_uncertain_transfer_and_preserves_later_input(tmp_path):
    db = SessionDB(tmp_path / 'state.db')
    try:
        db.create_session('s', source='cli')
        old = rt.begin_runtime_epoch(db, instance_id='old')
        def submit(request):
            return rt.admit_session_input(db, epoch=old, principal_id='p', session_id='s',
                                          request_id=request, payload={'text': request})
        submit('running')
        running = rt.claim_session_input(db, epoch=old, session_id='s')
        uncertain = submit('uncertain')
        later = submit('later')
        rt.steer_session_input(db, epoch=old, admission_id=uncertain['admission_id'],
                               generation=running['generation'])
        new = rt.begin_runtime_epoch(db, instance_id='new')
        rt.recover_session_inputs(db, epoch=new)
        recovered = rt.get_session_admission(db, admission_id=uncertain['admission_id'])
        assert recovered['status'] == 'queued'
        assert recovered['outcome'] is None
        assert rt.get_session_admission(db, admission_id=later['admission_id'])['status'] == 'queued'
    finally:
        db.close()
