"""The primary API socket must stay responsive throughout cold session recovery."""
import asyncio
import secrets

import aiohttp
import pytest

from gateway import run_bootstrap, run_runtime
from gateway.config import GatewayConfig, Platform, PlatformConfig
from hermes_constants import get_hermes_home


@pytest.mark.asyncio
async def test_health_during_restore_and_waiting_request(monkeypatch, unused_tcp_port):
    get_hermes_home().chmod(0o700)
    config = GatewayConfig(platforms={Platform.API_SERVER: PlatformConfig(
        enabled=True, extra={"host": "127.0.0.1", "port": unused_tcp_port, "key": secrets.token_hex(32)})})
    entered, release = asyncio.Event(), asyncio.Event()
    initialize = run_runtime.initialize_gateway_runtime

    async def slow_restore(runner):
        entered.set()
        await release.wait()
        await initialize(runner)

    monkeypatch.setattr(run_runtime, "initialize_gateway_runtime", slow_restore)
    boot = asyncio.create_task(run_bootstrap.start_gateway(config))
    url = f"http://127.0.0.1:{unused_tcp_port}"
    try:
        async with asyncio.timeout(120), aiohttp.ClientSession() as client:
            await entered.wait()
            started = asyncio.get_running_loop().time()
            async with client.get(url + "/health") as response:
                assert response.status == 200
                assert (await response.json())["status"] == "ok"
            assert asyncio.get_running_loop().time() - started < 5
            pending = asyncio.ensure_future(client.get(url + "/health/detailed"))
            async with client.get(url + "/health") as response:
                assert response.status == 200
            assert not pending.done()
            release.set()
            async with await pending as response:
                assert response.status == 401  # the normal router still requires credentials
    finally:
        release.set()
        if not boot.done():
            boot.cancel()
        await asyncio.gather(boot, return_exceptions=True)


@pytest.mark.asyncio
async def test_failed_restore_releases_listener_and_waiters(unused_tcp_port, monkeypatch):
    from gateway.platforms.startup import StartupListener, listen_during_startup

    arrived = asyncio.Event()
    dispatch = StartupListener.dispatch

    async def observe(self, request):
        if request.path == "/health/detailed":
            arrived.set()
        return await dispatch(self, request)

    monkeypatch.setattr(StartupListener, "dispatch", observe)

    extra = {"host": "127.0.0.1", "port": unused_tcp_port, "key": secrets.token_hex(32)}
    config = GatewayConfig(platforms={Platform.API_SERVER: PlatformConfig(enabled=True, extra=extra)})
    listener = await listen_during_startup(config)
    url = f"http://127.0.0.1:{unused_tcp_port}"
    async with asyncio.timeout(60), aiohttp.ClientSession() as client:
        try:
            pending = asyncio.ensure_future(client.get(url + "/health/detailed"))
            await arrived.wait()
            async with client.get(url + "/health") as health:
                assert health.status == 200
            assert not pending.done()
        finally:
            await listener.close()
        async with await pending as response:
            assert response.status == 503
    replacement = await listen_during_startup(config)
    assert replacement is not None
    await replacement.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("host, port", [("127.0.0.1", 65536), (123, 8642), ("é" * 64 + ".localhost", 8642)])
async def test_invalid_address_does_not_abort_other_platforms(host, port):
    from gateway.platforms.startup import listen_during_startup

    config = GatewayConfig(platforms={Platform.API_SERVER: PlatformConfig(
        enabled=True, extra={"host": host, "port": port, "key": secrets.token_hex(32)})})
    assert await listen_during_startup(config) is None


@pytest.mark.asyncio
async def test_failed_listener_cleanup_cannot_skip_runner_stop(monkeypatch, unused_tcp_port):
    from gateway.platforms.startup import StartupListener

    get_hermes_home().chmod(0o700)
    config = GatewayConfig(platforms={Platform.API_SERVER: PlatformConfig(
        enabled=True, extra={"host": "127.0.0.1", "port": unused_tcp_port, "key": secrets.token_hex(32)})})
    stopped = asyncio.Event()
    close = StartupListener.close

    async def abort(runner):
        stop = runner.stop

        async def observe_stop():
            await stop()
            stopped.set()

        monkeypatch.setattr(runner, "stop", observe_stop)
        raise RuntimeError("restore aborted")

    async def fail_close(self):
        await close(self)
        raise OSError("transport cleanup failed")

    monkeypatch.setattr(run_runtime, "initialize_gateway_runtime", abort)
    monkeypatch.setattr(StartupListener, "close", fail_close)
    with pytest.raises(OSError, match="transport cleanup failed"):
        await run_bootstrap.start_gateway(config)
    assert stopped.is_set()
    assert not (get_hermes_home() / "gateway.pid").exists()


@pytest.mark.asyncio
async def test_hot_authority_does_not_enqueue_on_cold_backlog(tmp_path, monkeypatch):
    from gateway import session_kanban_cockpits as custody
    from gateway.session_authority import initialize_session_authority
    from tests.gateway.test_local_session_orphan_end import _owner

    authority, _ = await _owner(tmp_path, monkeypatch)
    runner = authority.runner
    runner._boot_cockpits = []
    pending = custody.Assignment(tmp_path, "pending")
    watched = []
    monkeypatch.setattr(custody, "_pending", lambda root: [pending])
    monkeypatch.setattr(custody, "_watch", watched.append)
    await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id="hot", register=False)
    assert watched == [pending]
    assert runner._boot_cockpits == []


@pytest.mark.asyncio
async def test_late_bind_waits_for_sibling_and_reconnects(monkeypatch, unused_tcp_port):
    from gateway.platforms.api_server import APIServerAdapter
    from gateway.platforms.startup import StartupListener
    from gateway.platforms.webhook import WebhookAdapter

    get_hermes_home().chmod(0o700)
    host = "127.0.0.1"
    url = f"http://{host}:{unused_tcp_port}"
    api = PlatformConfig(enabled=True, extra={"host": host, "port": unused_tcp_port, "key": secrets.token_hex(32)})
    config = GatewayConfig(platforms={Platform.API_SERVER: api, Platform.WEBHOOK: PlatformConfig(enabled=True)})
    predecessor = await asyncio.start_server(lambda reader, writer: writer.close(), host, unused_tcp_port)
    bound, sibling, release, arrived = (asyncio.Event() for _ in range(4))
    initialize = run_runtime.initialize_gateway_runtime
    connect = APIServerAdapter.connect
    dispatch = StartupListener.dispatch

    connected = asyncio.get_running_loop().create_future()

    async def restore(runner):
        connected.set_result(runner)
        predecessor.close()
        await predecessor.wait_closed()
        await initialize(runner)

    async def slow_sibling(self, **kwargs):
        sibling.set()
        await release.wait()
        return True

    async def observe_connect(self, **kwargs):
        assert await connect(self, **kwargs)
        bound.set()
        return True

    async def observe_request(self, request):
        if request.path == "/health/detailed":
            arrived.set()
        return await dispatch(self, request)

    monkeypatch.setattr(run_runtime, "initialize_gateway_runtime", restore)
    monkeypatch.setattr(WebhookAdapter, "connect", slow_sibling)
    monkeypatch.setattr(APIServerAdapter, "connect", observe_connect)
    monkeypatch.setattr(StartupListener, "dispatch", observe_request)
    boot = asyncio.create_task(run_bootstrap.start_gateway(config))
    try:
        async with asyncio.timeout(120), aiohttp.ClientSession() as client:
            await sibling.wait()
            await bound.wait()
            pending = asyncio.create_task(client.get(url + "/health/detailed"))
            seen = asyncio.create_task(arrived.wait())
            try:
                await asyncio.wait([seen, pending], return_when=asyncio.FIRST_COMPLETED)
                async with client.get(url + "/health") as response:
                    assert response.status == 200
                assert not pending.done()
            finally:
                seen.cancel()
                release.set()
            async with await pending as response:
                assert response.status == 401
            runner = await connected
            old = runner.adapters[Platform.API_SERVER]
            await old.cancel_background_tasks()
            await old.disconnect()
            replacement = APIServerAdapter(api)
            replacement.gateway_runner = runner
            runner.adapters[Platform.API_SERVER] = replacement
            assert await replacement.connect(is_reconnect=True)
            async with client.get(url + "/health/detailed") as response:
                assert response.status == 401
    finally:
        predecessor.close()
        release.set()
        boot.cancel()
        await asyncio.gather(boot, return_exceptions=True)
