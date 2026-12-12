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
