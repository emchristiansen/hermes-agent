"""A held persistence read must leave the gateway loop free to service callbacks."""
import asyncio
import threading
from types import SimpleNamespace

import pytest

from gateway.platforms.webhook_ingress import recover_webhook_finalizations
from gateway.session_bot import deliver, recover_bot_deliveries
from gateway.session_controls import AuthorityConnection
from persistence.core.errors import AuthorityRefusal
from tests.gateway import test_session_bot_target_lifecycle as lifecycle
from tests.gateway.test_webhook_finalization_recovery import settled_before_finalizer


bot = lifecycle.bot


def hold_until_loop_callback(monkeypatch, reader, method):
    loop = asyncio.get_running_loop()
    owner = threading.get_ident()
    original = getattr(type(reader), method)
    observed = threading.Event()

    def held(self, *args, **kwargs):
        release = threading.Event()
        loop.call_soon_threadsafe(release.set)
        assert threading.get_ident() != owner, f"{method} blocked the owner loop"
        assert release.wait(60), f"owner loop never released {method}"
        observed.set()
        return original(self, *args, **kwargs)

    monkeypatch.setattr(type(reader), method, held)
    return observed


@pytest.mark.asyncio
@pytest.mark.parametrize('operation', ['deliver', 'recover', 'list'])
async def test_outer_title_reads_serve_loop_callbacks(bot, monkeypatch, operation):
    from gateway.session_bot import _target

    ref, _, _ = await _target(bot.authority, bot.owner)
    connection = SimpleNamespace(authority=bot.authority, actor=bot.owner)
    store = bot.authority.persistence
    sessions = store.sessions
    if operation == 'list':
        reads = [hold_until_loop_callback(monkeypatch, sessions, name) for name in ('get', 'resolve_by_title')]
        result = await AuthorityConnection.list_sessions(connection, None, {'title': 'Bot Chat'})
        assert [row['session_id'] for row in result['sessions']] == [ref.session_id]
    elif operation == 'recover':
        reads = [hold_until_loop_callback(monkeypatch, repo, method) for repo, method in (
            (sessions, 'get_by_title'), (store.lineage, 'tip'), (sessions, 'get'), (store.bindings, 'binding_marks'))]
        await recover_bot_deliveries(bot.authority)
    else:
        reads = [hold_until_loop_callback(monkeypatch, sessions, 'get_by_title')]
        with pytest.raises(AuthorityRefusal, match='admission_conflict'):
            await deliver(connection, {'profile': 'default', 'id': 'b' * 32,
                                      'message': 'hello', 'session_id': 'different-session'})
    assert all(read.is_set() for read in reads)


@pytest.mark.asyncio
async def test_cold_webhook_route_serves_loop_callback(monkeypatch):
    async with settled_before_finalizer() as (_, _, _, runner, authority, row):
        store = runner.session_store
        with store._lock:
            store._loaded = False
            store._entries.clear()
        read = hold_until_loop_callback(monkeypatch, store._routing_persistence.routing, 'load_routing_entries')
        assert await recover_webhook_finalizations(authority) == {row['target_session_id']: 'finalized'}
        assert read.is_set()
