"""Keep one HTTP socket through startup, including requests accepted before routing is ready."""

from __future__ import annotations

import asyncio
import logging
import os
from functools import partial

from gateway.config import Platform
from gateway.platforms._shared import get_scoped_secret
from gateway.platforms.tcp_site import start_tcp_site

logger = logging.getLogger(__name__)


def valid_startup_key(key, name, host) -> bool:
    """Return True when API_SERVER_KEY is present and strong enough to start."""
    if not key:
        logger.error(
            "[%s] Refusing to start: API_SERVER_KEY is required for the API server, "
            "including loopback-only binds on %s.",
            name, host)
        return False
    try:
        from hermes_cli.auth import has_usable_secret
    except Exception as exc:
        # Fail CLOSED: "could not check" must not mean "start" on a terminal-capable endpoint.
        logger.error(
            "[%s] Refusing to start: API_SERVER_KEY strength could not be "
            "verified (%s: %s), and this endpoint dispatches "
            "terminal-capable agent work. Repair the installation before "
            "starting the API server on %s.",
            name, type(exc).__name__, exc, host)
        return False
    if not has_usable_secret(key, min_length=16):
        logger.error(
            "[%s] Refusing to start: API_SERVER_KEY is a "
            "placeholder or too short (<16 chars). This endpoint "
            "dispatches terminal-capable agent work — a guessable "
            "key is remote code execution. Generate a strong secret "
            "(e.g. `openssl rand -hex 32`) and set API_SERVER_KEY "
            "before starting the API server on %s.",
            name, host)
        return False
    return True


def configured_key(extra):
    return extra.get("key", get_scoped_secret("API_SERVER_KEY", ""))


def startup_health(extra):
    from aiohttp import web
    from gateway.platforms.api_server import APIServerAdapter, _SECURITY_HEADERS, cors_headers_for_origin, health_payload

    origins = APIServerAdapter._parse_cors_origins(extra.get("cors_origins", os.getenv("API_SERVER_CORS_ORIGINS", "")))
    payload = health_payload()

    def health(request):
        origin = request.headers.get("Origin", "")
        headers = cors_headers_for_origin(origins, origin)
        if origin and headers is None:
            return web.Response(status=403)
        return web.json_response(payload, headers={**_SECURITY_HEADERS, **(headers or {})})

    return health


class StartupListener:
    """Own the transport until the primary adapter supplies its complete aiohttp application."""

    def __init__(self, address, health):
        self.address = address
        self.health = health
        self.ready = asyncio.Event()
        self.handler = None
        self.transport = None

    async def dispatch(self, request):
        from aiohttp import web

        if not self.ready.is_set():
            if request.method == "GET" and request.path in ("/health", "/v1/health"):
                return self.health(request)
            await self.ready.wait()
            # A disconnected client must not submit work minutes after it gave up.
            if request.transport is None or request.transport.is_closing():
                raise asyncio.CancelledError
        if self.handler is None:
            raise web.HTTPServiceUnavailable(reason="Gateway startup ended")
        return await self.handler(request)

    async def bind(self, max_bytes):
        from aiohttp import web

        # Routing must happen after the wait, including for plugin routes registered at startup.
        factory = partial(web.Request, loop=asyncio.get_running_loop(), client_max_size=max_bytes)
        server = web.Server(self.dispatch, request_factory=factory)
        self.transport = web.ServerRunner(server)
        await self.transport.setup()
        try:
            self.site = await start_tcp_site(self.transport, *self.address, log_tag="api_server")
        except BaseException:
            await self.close()
            raise
        logger.info("API health listening on %s:%d during recovery", *self.address)

    @property
    def available(self):
        return self.transport is not None and self.handler is None

    def attach(self, app_runner):
        self.handler = app_runner.server.request_handler
        return self.site

    async def close(self):
        self.handler = None
        self.ready.set()
        if self.transport is not None:
            transport, self.transport = self.transport, None
            await transport.cleanup()


async def listen_during_startup(config):
    platform = config.platforms.get(Platform.API_SERVER)
    if platform is None or not platform.enabled:
        return None
    from gateway.platforms import api_server

    if not api_server.AIOHTTP_AVAILABLE:
        return None
    extra = platform.extra or {}
    address = api_server.listen_address(extra)
    if not isinstance(address[0], str) or not 0 <= address[1] <= 65535:
        # Leave a malformed address to normal per-platform startup failure handling.
        return None
    if not valid_startup_key(configured_key(extra), "api_server", address[0]):
        return None
    listener = StartupListener(address, startup_health(extra))
    try:
        await listener.bind(api_server.MAX_REQUEST_BYTES)
    except (OSError, UnicodeError) as exc:
        # Address resolution can also fail during IDNA encoding.
        # The adapter owns bind retries and permanent port-conflict classification.
        logger.warning("Early API bind unavailable, deferring to adapter startup: %s", exc)
        return None
    return listener


class StartupAPI:
    """Keep the successful initial listener reachable by bootstrap across bind retries."""

    def __init__(self, listener: StartupListener | None):
        self.listener = listener

    async def for_adapter(self, address, extra, max_bytes):
        listener = self.listener
        if listener is not None and listener.available:
            if listener.address == address:
                return listener
            await listener.close()  # plugin recovery changed the address
        listener = StartupListener(address, startup_health(extra))
        await listener.bind(max_bytes)
        self.listener = listener
        return listener
