import pytest
from aiohttp.test_utils import TestClient, TestServer

from tests.gateway.test_api_server_runs import _claim_run, _create_runs_app, adapter

__all__ = ["adapter"]
pytestmark = pytest.mark.usefixtures("disposable_checkout_manifest")


@pytest.mark.asyncio
async def test_drain_boundary_is_visible_to_pollers_on_live_runs_only(adapter):
    """GET /v1/runs/{id} shows ``shutdown_requested_at`` as soon as the drain starts (#115133).

    A live run keeps ``status: running`` (it is still being served) but gains the marker,
    durably (the idempotency record carries it across a restart); a run whose status is set
    after the boundary inherits it; a terminal run is never touched.
    """
    status = adapter._set_run_status("run_live", "running")
    _claim_run(adapter, "run_live")
    scope = adapter._run_owners["run_live"]
    adapter._run_idempotency_store.reserve(
        scope, "shutdown-test-key", "shutdown-test-fingerprint", "run_live", status)
    adapter._run_idempotency_ids.add("run_live")
    adapter._run_statuses["run_done"] = {
        "object": "hermes.run", "run_id": "run_done", "status": "completed"}
    _claim_run(adapter, "run_done")

    async with TestClient(TestServer(_create_runs_app(adapter))) as client:
        before = await (await client.get("/v1/runs/run_live")).json()
        assert "shutdown_requested_at" not in before

        assert adapter.mark_shutdown_requested() == 1

        live = await (await client.get("/v1/runs/run_live")).json()
        assert live["status"] == "running"
        marker = live["shutdown_requested_at"]
        assert isinstance(marker, float)
        done = await (await client.get("/v1/runs/run_done")).json()
        assert "shutdown_requested_at" not in done

    durable = adapter._run_idempotency_store.status_for_run(scope, "run_live")
    assert durable["status"].get("shutdown_requested_at") == marker
    adapter._set_run_status("run_late", "queued")
    assert adapter._run_statuses["run_late"]["shutdown_requested_at"] == marker

@pytest.mark.asyncio
async def test_aborted_drain_clears_durable_marker_without_reverting_terminal(adapter):
    status = adapter._set_run_status('run_live', 'running')
    _claim_run(adapter, 'run_live')
    scope = adapter._run_owners['run_live']
    adapter._run_idempotency_store.reserve(scope, 'abort-key', 'fingerprint', 'run_live', status)
    adapter._run_idempotency_ids.add('run_live')
    adapter.mark_shutdown_requested()
    adapter._set_run_status('run_done', 'running')
    adapter._set_run_status('run_done', 'completed')
    adapter.clear_shutdown_requested()
    durable = adapter._run_idempotency_store.status_for_run(scope, 'run_live')
    assert 'shutdown_requested_at' not in durable['status']
    assert adapter._run_statuses['run_done']['status'] == 'completed'
    assert 'shutdown_requested_at' not in adapter._run_statuses['run_done']
    assert 'shutdown_requested_at' not in adapter._set_run_status('run_late', 'queued')

def test_aborted_drain_retries_failed_marker_clear_and_clears_other_runs(adapter, monkeypatch):
    for run_id in ('first', 'second'):
        adapter._set_run_status(run_id, 'running')
        adapter._run_idempotency_ids.add(run_id)
    adapter.mark_shutdown_requested()
    writes = []
    def enqueue(run_id, status, *, retry_on_failure=False):
        writes.append((run_id, dict(status)))
        if run_id == 'first' and sum(item[0] == 'first' for item in writes) == 1:
            raise OSError('write queue unavailable')
    monkeypatch.setattr(adapter._run_idempotency_store, 'enqueue_status', enqueue)
    with pytest.raises(OSError, match='write queue unavailable'):
        adapter.clear_shutdown_requested()
    assert 'shutdown_requested_at' in adapter._run_statuses['first']
    assert 'shutdown_requested_at' not in adapter._run_statuses['second']
    assert adapter.clear_shutdown_requested() == 1
    assert all('shutdown_requested_at' not in status for _, status in writes)
    assert 'shutdown_requested_at' not in adapter._run_statuses['first']

