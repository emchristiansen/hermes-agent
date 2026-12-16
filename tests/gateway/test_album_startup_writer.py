"""The gateway loop can release a competing SQLite writer during album fallback and startup recovery."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from persistence_assembly import open_persistence, profile_scope, store_location
from tests.gateway.test_owner_loop_writes_a2a_hosted_create import _hold
from tests.gateway.test_reset_tip_unknown_barrier import _entry, _unknown_after_reset
from tests.gateway.test_telegram_prune_stale_topic_binding import _bare_adapter, _seed_binding


def observe_contended_write(monkeypatch, target, method, db):
    """Only the owner loop can release the held writer before its deadlock watchdog expires."""
    loop = asyncio.get_running_loop()
    write = getattr(target, method)
    released_by_loop = []

    def contended(*args, **kwargs):
        release = _hold(store_location(db.scope))
        try:
            loop.call_soon_threadsafe(release.set)
            result = write(*args, **kwargs)
            released_by_loop.append(release.is_set())
            return result
        finally:
            release.set()

    monkeypatch.setattr(target, method, contended)
    return released_by_loop


@pytest.mark.asyncio
async def test_album_prunes_deleted_topic_before_retry_without_stalling(tmp_path, monkeypatch):
    from plugins.platforms.telegram.telegram_album import _send_chunk

    class BadRequest(Exception):
        pass

    with open_persistence(profile_scope(home=tmp_path)) as db:
        chat, thread = '5595856929', '15287'
        _seed_binding(db, chat_id=chat, thread_id=thread)
        adapter = _bare_adapter(db)
        adapter._bot = SimpleNamespace(send_media_group=AsyncMock())
        attempts = AsyncMock(side_effect=[BadRequest('thread not found'), None])
        monkeypatch.setattr(adapter, '_send_with_dm_topic_reply_anchor_retry', attempts)
        monkeypatch.setattr(adapter, '_media_send_kwargs', lambda *args: (None, {'read_timeout': 1}))
        released = observe_contended_write(monkeypatch, adapter, '_prune_stale_dm_topic_binding', db)
        assert await _send_chunk(adapter, chat, [], [], {'thread_id': thread}) == {}
        assert [call.args[2] for call in attempts.await_args_list] == [{'thread_id': thread}, {}]
        assert db.routing.get_topic_binding(chat_id=chat, thread_id=thread) is None
        assert released == [True]


@pytest.mark.asyncio
async def test_startup_releases_crash_marker_while_loop_serves_callbacks(tmp_path, monkeypatch):
    from gateway import run_runtime
    from gateway.config import GatewayConfig
    from gateway.runtime_ownership import process_ownership
    from gateway.session import SessionStore
    from gateway.session_persistence import initialize_routing

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, config=store.config)
    db, authority = _unknown_after_reset(tmp_path, runner)
    entry = _entry(active_turn_token='crash')
    scope = store._routing_scope()
    db.routing.upsert_routing_entry(entry.session_key, json.dumps(entry.to_dict()), routing_scope=scope)

    async def recovered(runner, name, home, *, register, deferred_cockpits=None):
        await initialize_routing(store)
        runner.session_authorities.add(home, authority, name=name)

    monkeypatch.setattr(run_runtime, '_build_profile_authority', recovered)
    process_ownership.reserve([tmp_path])
    try:
        released = observe_contended_write(monkeypatch, store, 'clear_turn_active', db)
        await run_runtime.initialize_gateway_runtime(runner)
        rows = db.routing.load_routing_entries(routing_scope=scope)
        assert json.loads(rows[entry.session_key])['active_turn_token'] is None
        assert released == [True]
    finally:
        process_ownership.close()
        authority.persistence.close()
        db.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_routing_write_boundaries_refuse_owner_loop(tmp_path):
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_persistence import GatewayLoopRoutingWrite, initialize_routing

    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    try:
        await initialize_routing(store)
        with pytest.raises(GatewayLoopRoutingWrite):
            store._save_entry('missing')
        with pytest.raises(GatewayLoopRoutingWrite):
            store._persist_routing_data({}, 1)
    finally:
        store.close_all_db_handles()
