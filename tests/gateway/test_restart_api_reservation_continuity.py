"""Restart-abort composition with the real API reservation store."""
import asyncio
import threading
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import Platform
from tests.gateway.restart_test_helpers import make_restart_runner
from tests.gateway.test_loop_offload_io import LoopBarrier, _INSERT, _agent, _probed_adapter, _runs_app, _settled
from tests.gateway.test_loop_offload_io_admission import _drain, _durable, _hold_terminal_commit, _run_over


@pytest.mark.asyncio
async def test_terminal_get_retries_failed_marker_rollback_without_other_traffic(tmp_path):
    from tests.gateway.test_loop_offload_io import _SCOPE

    barrier = LoopBarrier()
    adapter, store, probe = _probed_adapter(tmp_path, barrier)
    run_id = "run_rollback_get"
    status = {"run_id": run_id, "status": "completed", "shutdown_requested_at": 100}
    adapter._run_statuses[run_id] = status.copy()
    adapter._run_owners[run_id] = _SCOPE
    adapter._run_shutdown_requested_at = 100
    await asyncio.to_thread(store.reserve, _SCOPE, "key", "fp", run_id, status)
    adapter._run_idempotency_ids.add(run_id)
    try:
        probe.fail_on = lambda sql: sql.startswith("UPDATE run_idempotency SET status_json")
        adapter.clear_shutdown_requested()
        await _drain(store)
        assert store.outstanding_recovery_count() == 1
        assert "shutdown_requested_at" in _durable(tmp_path, run_id)
        probe.fail_on = None
        async with TestClient(TestServer(_runs_app(adapter))) as client:
            response = await asyncio.wait_for(client.get(f"/v1/runs/{run_id}"), 5)
            assert response.status == 200
            assert "shutdown_requested_at" not in await response.json()
        assert "shutdown_requested_at" not in _durable(tmp_path, run_id)
        assert store.outstanding_recovery_count() == 0
    finally:
        probe.fail_on = None
        barrier.release.set()
        await adapter.disconnect()


@pytest.mark.asyncio
async def test_owed_admission_confirmation_blocks_preserving_stop(tmp_path):
    from tests.gateway.test_loop_offload_io import _SCOPE

    barrier = LoopBarrier()
    adapter, store, probe = _probed_adapter(tmp_path, barrier)
    runner, _ = make_restart_runner()
    runner.adapters[Platform.API_SERVER] = adapter
    runner.stop = AsyncMock()
    await asyncio.to_thread(store.reserve, _SCOPE, "key", "fp", "run", {"status": "completed"}, provisional=True)
    probe.fail_on = lambda sql: sql.startswith("UPDATE run_idempotency SET admitted=1")
    try:
        store.enqueue_confirmation(_SCOPE, "key", "run")
        await _drain(store)
        assert runner.request_restart(preserve_active=True)
        await runner._restart_task
        runner.stop.assert_not_awaited()
        assert runner._preserving_restart["state"] == "aborted"
        probe.fail_on = None
        assert (await store.status_for_run_async(_SCOPE, "run"))["admitted"] is True
        assert runner.request_restart(preserve_active=True)
        await runner._restart_task
        runner.stop.assert_awaited_once()
    finally:
        probe.fail_on = None
        barrier.release.set()
        await adapter.disconnect()


@pytest.mark.asyncio
async def test_inflight_rollback_snapshot_blocks_preserving_stop(tmp_path):
    from tests.gateway.test_loop_offload_io import _SCOPE

    barrier = LoopBarrier()
    adapter, store, probe = _probed_adapter(tmp_path, barrier)
    runner, _ = make_restart_runner()
    runner.adapters[Platform.API_SERVER] = adapter
    runner.stop = AsyncMock()
    await asyncio.to_thread(store.reserve, _SCOPE, "key", "fp", "run", {"status": "completed"})
    probe.hold_on = lambda sql: sql.startswith("UPDATE run_idempotency SET status_json")
    try:
        store.enqueue_status("run", {"status": "completed"}, retry_on_failure=True)
        assert await barrier.parked_before()
        assert runner.request_restart(preserve_active=True)
        await runner._restart_task
        runner.stop.assert_not_awaited()
        assert runner._preserving_restart["state"] == "aborted"
        barrier.release.set()
        await _drain(store)
        assert store.outstanding_recovery_count() == 0
    finally:
        barrier.release.set()
        await adapter.disconnect()


@pytest.mark.asyncio
async def test_owed_rollback_blocks_later_preserving_stop_until_durable(tmp_path):
    from tests.gateway.test_loop_offload_io import _SCOPE

    barrier = LoopBarrier()
    adapter, store, probe = _probed_adapter(tmp_path, barrier)
    runner, _ = make_restart_runner()
    runner.adapters[Platform.API_SERVER] = adapter
    runner.stop = AsyncMock()
    await asyncio.to_thread(store.reserve, _SCOPE, "key", "fp", "run", {"status": "completed"})
    probe.fail_on = lambda sql: sql.startswith("UPDATE run_idempotency SET status_json")
    try:
        store.enqueue_status("run", {"status": "completed"}, retry_on_failure=True)
        await _drain(store)
        assert runner.request_restart(preserve_active=True)
        await runner._restart_task
        runner.stop.assert_not_awaited()
        assert runner._preserving_restart["state"] == "aborted"
        probe.fail_on = None
        await store.status_for_run_async(_SCOPE, "run")
        assert runner.request_restart(preserve_active=True)
        await runner._restart_task
        runner.stop.assert_awaited_once()
    finally:
        probe.fail_on = None
        barrier.release.set()
        await adapter.disconnect()


@pytest.mark.asyncio
async def test_reservation_finishing_after_restart_abort_has_no_stale_marker(tmp_path):
    barrier = LoopBarrier()
    adapter, store, probe = _probed_adapter(tmp_path, barrier)
    runner, _ = make_restart_runner()
    runner.adapters[Platform.API_SERVER] = adapter
    runner._restart_after_turn_timeout = 0
    runner.stop = AsyncMock()
    calls = []
    try:
        async with TestClient(TestServer(_runs_app(adapter))) as client:
            with patch.object(adapter, "_create_agent", return_value=_agent(calls)):
                probe.hold_on = _INSERT
                posted = asyncio.create_task(client.post(
                    "/v1/runs", json={"input": "hello"}, headers={"Idempotency-Key": "parked"}))
                assert await barrier.parked_before(posted), barrier.on_loop()
                assert adapter.active_agent_work_count() == 1
                assert runner.request_restart(preserve_active=True)
                await asyncio.wait_for(runner._restart_task, 10)
                runner.stop.assert_not_awaited()
                barrier.release.set()
                response = await asyncio.wait_for(posted, 30)
                body = await response.json()
                assert response.status == 202, body
                result = await _settled(client, body["run_id"])
                await _drain(store)
                durable = _durable(tmp_path, body["run_id"])
                assert result["status"] == durable["status"] == "completed"
                assert "shutdown_requested_at" not in result
                assert "shutdown_requested_at" not in durable
                assert calls == [1]
                assert not barrier.on_loop()
    finally:
        barrier.release.set()
        await adapter.disconnect()


@pytest.mark.asyncio
async def test_terminal_transition_during_restart_wait_survives_abort(tmp_path, monkeypatch):
    barrier = LoopBarrier()
    adapter, store, _probe = _probed_adapter(tmp_path, barrier)
    runner, _ = make_restart_runner()
    runner.adapters[Platform.API_SERVER] = adapter
    runner.stop = AsyncMock()
    entered, finish_agent = threading.Event(), threading.Event()
    abort_wait = asyncio.Event()
    agent = _agent([])

    def run(**kwargs):
        entered.set()
        assert finish_agent.wait(30)
        return {"final_response": "done"}

    agent.run_conversation.side_effect = run

    async def wait_for_abort():
        await abort_wait.wait()
        return False

    monkeypatch.setattr(runner, "_await_active_work_before_restart", wait_for_abort)
    try:
        async with TestClient(TestServer(_runs_app(adapter))) as client:
            with patch.object(adapter, "_create_agent", return_value=agent):
                response = await client.post(
                    "/v1/runs", json={"input": "hello"}, headers={"Idempotency-Key": "concurrent"})
                run_id = (await response.json())["run_id"]
                assert response.status == 202
                assert await asyncio.to_thread(entered.wait, 30)
                assert runner.request_restart(preserve_active=True)
                assert "shutdown_requested_at" in adapter._run_statuses[run_id]
                finish_agent.set()
                await _run_over(adapter, run_id)
                abort_wait.set()
                await asyncio.wait_for(runner._restart_task, 10)
                runner.stop.assert_not_awaited()
                await _drain(store)
                durable = _durable(tmp_path, run_id)
                assert durable["status"] == "completed"
                assert "shutdown_requested_at" not in durable
                assert "shutdown_requested_at" not in adapter._run_statuses[run_id]
                assert not barrier.on_loop()
    finally:
        finish_agent.set()
        abort_wait.set()
        await adapter.disconnect()


@pytest.mark.asyncio
async def test_sqlite_rollback_failure_remains_recoverable(tmp_path, monkeypatch):
    barrier = LoopBarrier()
    adapter, store, _probe = _probed_adapter(tmp_path, barrier)
    runner, _ = make_restart_runner()
    runner.adapters[Platform.API_SERVER] = adapter
    runner.stop = AsyncMock()
    entered, finish_agent = threading.Event(), threading.Event()
    abort_wait = asyncio.Event()
    agent = _agent([])

    def run(**kwargs):
        entered.set()
        assert finish_agent.wait(30)
        return {"final_response": "done"}

    async def wait_for_abort():
        await abort_wait.wait()
        return False

    agent.run_conversation.side_effect = run
    monkeypatch.setattr(runner, "_await_active_work_before_restart", wait_for_abort)
    try:
        async with TestClient(TestServer(_runs_app(adapter))) as client:
            with patch.object(adapter, "_create_agent", return_value=agent):
                response = await client.post(
                    "/v1/runs", json={"input": "hello"}, headers={"Idempotency-Key": "rollback"})
                run_id = (await response.json())["run_id"]
                assert await asyncio.to_thread(entered.wait, 30)
                assert runner.request_restart(preserve_active=True)
                await _drain(store)
                assert "shutdown_requested_at" in _durable(tmp_path, run_id)

                def deny_marker_removal():
                    store._conn.execute("CREATE TRIGGER deny_marker_removal BEFORE UPDATE OF status_json "
                        "ON run_idempotency WHEN instr(NEW.status_json, 'shutdown_requested_at')=0 "
                        "BEGIN SELECT RAISE(ABORT, 'rollback denied'); END")
                    store._conn.commit()
                await asyncio.wrap_future(store.submit(deny_marker_removal))
                abort_wait.set()
                await asyncio.wait_for(runner._restart_task, 10)
                await _drain(store)
                assert "shutdown_requested_at" in _durable(tmp_path, run_id)
                await asyncio.wrap_future(store.submit(lambda: store._conn.execute("DROP TRIGGER deny_marker_removal")))
                # The next ordinary store read must retry the owed marker-free snapshot.
                from tests.gateway.test_loop_offload_io import _SCOPE
                await store.status_for_run_async(_SCOPE, run_id)
                assert "shutdown_requested_at" not in _durable(tmp_path, run_id)
    finally:
        finish_agent.set()
        abort_wait.set()
        tasks = list(adapter._active_run_tasks.values())
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await adapter.disconnect()


@pytest.mark.asyncio
async def test_retrying_rollback_never_overwrites_newer_terminal_status(tmp_path):
    barrier = LoopBarrier()
    _adapter, store, probe = _probed_adapter(tmp_path, barrier)
    from tests.gateway.test_loop_offload_io import _SCOPE
    await asyncio.to_thread(store.reserve, _SCOPE, "key", "fp", "run", {"status": "running"})
    probe.hold_on = lambda sql: sql.startswith("UPDATE run_idempotency SET status_json")
    failed = []

    def fail_twice(sql):
        if sql.startswith("UPDATE run_idempotency SET status_json") and len(failed) < 2:
            failed.append(True)
            return True
        return False

    probe.fail_on = fail_twice
    try:
        store.enqueue_status("run", {"status": "running"}, retry_on_failure=True)
        assert await barrier.parked_before(), barrier.on_loop()
        store.enqueue_status("run", {"status": "completed", "output": "new"})
        barrier.release.set()
        await _drain(store)
        await store.status_for_run_async(_SCOPE, "run")
        assert failed == [True, True]
        assert _durable(tmp_path, "run") == {"status": "completed", "output": "new"}
        assert not barrier.on_loop()
    finally:
        barrier.release.set()
        await store.aclose()


@pytest.mark.asyncio
async def test_terminal_commit_parked_during_restart_abort_remains_terminal(tmp_path):
    barrier = LoopBarrier()
    adapter, store, probe = _probed_adapter(tmp_path, barrier)
    _hold_terminal_commit(probe)
    runner, _ = make_restart_runner()
    runner.adapters[Platform.API_SERVER] = adapter
    runner._restart_after_turn_timeout = 0
    runner._running_agents["busy"] = MagicMock()
    runner.stop = AsyncMock()
    calls = []
    try:
        async with TestClient(TestServer(_runs_app(adapter))) as client:
            with patch.object(adapter, "_create_agent", return_value=_agent(calls)):
                response = await client.post(
                    "/v1/runs", json={"input": "hello"}, headers={"Idempotency-Key": "terminal"})
                run_id = (await response.json())["run_id"]
                assert response.status == 202
                assert await barrier.parked_before(), barrier.on_loop()
                await _run_over(adapter, run_id)
                assert runner.request_restart(preserve_active=True)
                await asyncio.wait_for(runner._restart_task, 10)
                runner.stop.assert_not_awaited()
                barrier.release.set()
                await _drain(store)
                durable = _durable(tmp_path, run_id)
                assert durable["status"] == "completed"
                assert "shutdown_requested_at" not in durable
                assert calls == [1]
                assert not barrier.on_loop()
    finally:
        barrier.release.set()
        await adapter.disconnect()
