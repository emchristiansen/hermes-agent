"""Ownership snapshots, admission pins and queued work across exhaustion resets."""

import pytest

from gateway.session_persistence import owner_snapshot
from gateway.session_route_retry import OwnerReadAdvanced
from persistence import SessionId
from persistence.authority.admissions import LocalRoutePin, RouteAdvanced
from tests.contracts.authority.test_binding_lineage_contract import _local, _reset
from tests.contracts.authority.test_bindings_contract import assert_refusal


@pytest.mark.parametrize("body_fails", [False, True])
def test_owner_snapshot_rejects_a_changed_generation(backend, backend_name, scope_a, monkeypatch, body_fails):
    store = backend.open(scope_a)
    epoch, sid, binding = _local(store)
    if backend_name == "sqlite":
        # Exercise the fallback used when no pooled reader is available.
        monkeypatch.setattr(backend.session_db(scope_a), "_checkout_read_conn", lambda **kwargs: None)
    with owner_snapshot(store):
        assert store.bindings.receipt(sid).current_target == sid
    with pytest.raises(OwnerReadAdvanced) as caught:
        with owner_snapshot(store):
            _reset(store, epoch, sid, "next", binding)
            if body_fails:
                raise ValueError("ownership lookup failed")
    if body_fails:
        assert isinstance(caught.value.__cause__, ValueError)
    with owner_snapshot(store):
        assert store.bindings.receipt(sid).current_target == "next"


def test_stale_pin_refuses_new_admission_but_allows_exact_replay(backend, scope_a):
    store = backend.open(scope_a)
    epoch, sid, binding = _local(store)
    args = dict(epoch=epoch, principal_id="sender", session_id=sid, payload={"text": "hello"},
                local_pin=LocalRoutePin(binding.route, sid))
    original, created = store.admissions.admit(request_id="first", **args)
    assert created
    _reset(store, epoch, sid, "next", binding)
    with pytest.raises(RouteAdvanced):
        store.admissions.admit(request_id="late", **args)
    assert store.admissions.admit(request_id="first", **args) == (original, False)
    assert store.admissions.list(session_id=sid) == [original]


def test_exhaustion_moves_original_and_cancels_derived_retry(backend, scope_a):
    store = backend.open(scope_a)
    epoch, sid, binding = _local(store)
    child = SessionId("next")
    entry = {**binding.entry, "session_id": child}
    principal = "automation:" + binding.route
    args = dict(epoch=epoch, session_id=sid, payload={"local_automation_v1": {"target": sid, "admitted_target": sid}})
    original, _ = store.admissions.admit(principal_id=principal, request_id="bot:one", **args)
    retry, _ = store.admissions.admit(principal_id=principal, request_id="bot:one:retry", **args)
    other, _ = store.admissions.admit(principal_id="other", request_id="bot:other", **args)
    reset = store.bindings.reset_exhausted_target
    assert_refusal(lambda: reset(epoch=epoch, parent_session_id=sid, entry=entry, transfer_from=()), "admission_conflict")
    assert store.bindings.receipt(sid).current_target == sid
    assert store.sessions.get(child) is None
    assert store.admissions.list(session_id=sid) == [original, retry, other]

    assert reset(epoch=epoch, parent_session_id=sid, entry=entry, transfer_from=(sid,)) == [
        original.admission_id, retry.admission_id]
    assert store.bindings.receipt(sid).current_target == child
    moved, cancelled, untouched = store.admissions.list(session_id=sid, pending_only=False)
    assert moved.admission_id == original.admission_id
    assert moved.status == "queued"
    assert moved.payload["local_automation_v1"] == {"target": child, "admitted_target": sid}
    assert (cancelled.admission_id, cancelled.status, cancelled.outcome) == (retry.admission_id, "terminal", "cancelled")
    assert untouched == other


def test_transfer_failure_rolls_back_reset_and_retry_cancellation(backend, backend_name, scope_a, monkeypatch):
    store = backend.open(scope_a)
    epoch, sid, binding = _local(store)
    args = dict(epoch=epoch, session_id=sid, principal_id="automation:" + binding.route,
                payload={"local_automation_v1": {"target": sid, "admitted_target": sid}})
    retry, _ = store.admissions.admit(request_id="bot:first:retry", **args)
    original, _ = store.admissions.admit(request_id="bot:second", **args)
    child = SessionId("next")
    entry = {**binding.entry, "session_id": child}

    def fail_fingerprint(**kwargs):
        raise RuntimeError("transfer interrupted")

    if backend_name == "sqlite":
        from persistence.sqlite.authority import _admission_store as fingerprints
    else:
        from tests.contracts._reference.authority import admissions_rows as fingerprints
    monkeypatch.setattr(fingerprints, "admission_fingerprint", fail_fingerprint)
    with pytest.raises(RuntimeError, match="transfer interrupted"):
        store.bindings.reset_exhausted_target(epoch=epoch, parent_session_id=sid, entry=entry, transfer_from=(sid,))
    assert store.sessions.get(child) is None
    assert store.sessions.get(sid).end_reason is None
    assert store.bindings.receipt(sid).current_target == sid
    assert store.admissions.list(session_id=sid) == [retry, original]
