"""Observed group chatter keeps the timestamp the observe path stamps on it.

The Telegram observe path stamped ``datetime.now(tz=UTC).isoformat()`` onto the transcript row, but
``hermes_cli.timefmt.coerce_epoch`` trusts only numbers, numeric strings and ``datetime``: every
observed row was persisted with a substituted time and logged ``Ignoring corrupt message
timestamp`` (one WARNING per observed message).
"""

import asyncio
import logging
import threading

import pytest
import time
from types import SimpleNamespace

from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource, SessionStore
from tests.fixtures.storage_read import transcript_rows
from tests.waiting import DEFAULT_TIMEOUT


@pytest.mark.asyncio
async def test_observed_group_message_is_persisted_with_its_own_timestamp(tmp_path, caplog):
    from plugins.platforms.telegram.adapter import TelegramAdapter

    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    db = store.persistence  # production: the routing store writes the profile's state.db
    adapter = TelegramAdapter.__new__(TelegramAdapter)
    adapter._session_store = store
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="-100", chat_type="group",
                           user_id="4242", user_name="Igor", thread_id="7")
    event = MessageEvent(text="just group chatter", message_type=MessageType.TEXT, source=source,
                         user_id=source.user_id, user_name=source.user_name, message_id="991")
    try:
        caplog.set_level(logging.WARNING, logger="hermes_cli.timefmt")
        before = time.time()
        from gateway.session_persistence import initialize_routing
        await initialize_routing(store)
        # Hold the routing gate while the owner schedules observation and continues dispatching.
        held, release = threading.Event(), threading.Event()
        def hold_gate():
            with store._candidate_gate:
                held.set()
                assert release.wait(DEFAULT_TIMEOUT)

        holder = asyncio.create_task(asyncio.to_thread(hold_gate))
        try:
            assert await asyncio.to_thread(held.wait, DEFAULT_TIMEOUT)
            observation = asyncio.create_task(adapter._observe_unmentioned_group_message(
                SimpleNamespace(chat=SimpleNamespace(id=-100)), MessageType.TEXT, event=event))
            await asyncio.sleep(0)
            assert not observation.done()
        finally:
            release.set()
            await holder
        await observation
        after = time.time()
        session_id = (await asyncio.to_thread(
            store.get_or_create_session, adapter._telegram_group_observe_shared_source(source))).session_id
        rows = [m for m in transcript_rows(db, session_id) if m.get("observed")]
    finally:
        store.close_all_db_handles()

    assert [r["content"] for r in rows] == ["[Igor|4242]\njust group chatter"]
    assert before <= float(rows[0]["timestamp"]) <= after
    # The stamp was trusted as written, not rejected and replaced by a fallback.
    assert "Ignoring corrupt message timestamp" not in caplog.text
