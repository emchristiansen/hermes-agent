"""Shutdown watchdog + loop heartbeat coverage for #66892.

The drain path is asyncio-based; a frozen loop makes every asyncio timeout
structurally unable to fire. These tests pin the out-of-loop backstop
(thread watchdog) and the loop-liveness heartbeat file contract.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
import contextlib
import json
import logging
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import patch

import gateway.shutdown_watchdog as shutdown_watchdog_module
import pytest

from gateway.shutdown_watchdog import (
    DEFAULT_SHUTDOWN_WATCHDOG_GRACE_S,
    arm_shutdown_watchdog,
    get_loop_heartbeat_path,
    get_shutdown_watchdog_dump_path,
    loop_heartbeat_forever,
    resolve_shutdown_watchdog_delay,
    write_loop_heartbeat,
)

def test_resolve_shutdown_watchdog_delay_adds_grace():
    assert resolve_shutdown_watchdog_delay(180) == 180 + DEFAULT_SHUTDOWN_WATCHDOG_GRACE_S
    assert resolve_shutdown_watchdog_delay(0) == DEFAULT_SHUTDOWN_WATCHDOG_GRACE_S
    assert resolve_shutdown_watchdog_delay("bad") == DEFAULT_SHUTDOWN_WATCHDOG_GRACE_S
    assert resolve_shutdown_watchdog_delay(10, grace_s=5) == 15.0


def test_arm_shutdown_watchdog_fires_with_dump_and_exit(tmp_path):
    done = threading.Event()
    fired = threading.Event()
    dump = tmp_path / "logs" / "watchdog.log"
    snapshot_calls = []
    exit_codes = []

    def snapshot():
        snapshot_calls.append(1)
        return {"active_agents": 1, "draining": True}

    def fake_exit(code):
        exit_codes.append(code)
        fired.set()

    with patch("gateway.shutdown_watchdog.os._exit", side_effect=fake_exit):
        arm_shutdown_watchdog(
            0.15,
            done_event=done,
            snapshot_fn=snapshot,
            dump_path=dump,
            exit_code=9,
        )
        assert fired.wait(timeout=5.0), "watchdog did not fire"

    assert exit_codes == [9]
    assert snapshot_calls == [1]
    assert dump.is_file()
    text = dump.read_text(encoding="utf-8")
    assert "shutdown_watchdog_fired" in text
    assert "faulthandler dump" in text
    assert get_shutdown_watchdog_dump_path(tmp_path).name == "gateway-shutdown-watchdog.log"




async def _run_heartbeat_until_payload(tmp_path, timeout_s=10.0):
    """Run loop_heartbeat_forever as a task until a heartbeat payload exists.

    Returns (task, payload). Cancels the task and awaits it (suppressing
    CancelledError) before returning so the tick server is closed cleanly.
    """
    task = asyncio.ensure_future(
        loop_heartbeat_forever(interval_s=1.0, home=tmp_path)
    )
    heartbeat_path = get_loop_heartbeat_path(tmp_path)
    deadline = time.monotonic() + timeout_s
    payload = None
    while time.monotonic() < deadline:
        if heartbeat_path.is_file():
            with contextlib.suppress(OSError, json.JSONDecodeError):
                payload = json.loads(heartbeat_path.read_text(encoding="utf-8"))
                if payload:
                    break
                payload = None
        await asyncio.sleep(0.05)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    if payload is None:
        pytest.fail(
            f"heartbeat payload did not appear at {heartbeat_path} within "
            f"{timeout_s}s"
        )
    return payload


@pytest.fixture()
def short_home():
    """Short HERMES_HOME for tests that bind a real AF_UNIX socket.

    pytest's tmp_path nests deep enough on CI runners / macOS that
    ``state/gateway.loop-tick.<pid>.sock`` exceeds the sockaddr_un limit and
    bind() raises ``OSError: AF_UNIX path too long`` — which the producer
    swallows into ``loop_tick_socket=False``, falsely failing the POSIX arm
    test. Same pattern as tests/hermes_cli/test_update_wedged_gateway.py.
    """
    path = Path(tempfile.mkdtemp(prefix="hsw-"))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


@pytest.mark.platforms("windows")
@pytest.mark.asyncio
async def test_loop_tick_witness_arms_over_tcp_on_windows(short_home, caplog):
    """Non-POSIX never touches AF_UNIX; the witness arms over TCP loopback.

    Runs on native Windows (``os.name == "nt"`` for real) rather than faking
    the platform from Linux — see "Don't fake the host OS" in AGENTS.md.
    """
    tmp_path = short_home
    start_unix_server_calls = []

    def _forbid_start_unix_server(*args, **kwargs):
        start_unix_server_calls.append((args, kwargs))
        raise AssertionError("start_unix_server must not be called on non-POSIX")

    with patch.object(
        shutdown_watchdog_module.asyncio,
        "start_unix_server",
        side_effect=_forbid_start_unix_server,
        # ``asyncio.start_unix_server`` does not exist on native Windows, so
        # without create=True patch.object itself raises AttributeError.
        # create=True arms the forbidden-call tripwire anyway and mock
        # deletes the created attribute on exit.
        create=True,
    ), caplog.at_level(logging.DEBUG, logger="gateway.shutdown_watchdog"):
        payload = await _run_heartbeat_until_payload(tmp_path)

    # (a) the AF_UNIX server was never attempted
    assert start_unix_server_calls == []
    # (b) no warning about an unavailable tick socket
    assert not [
        r
        for r in caplog.records
        if r.levelname == "WARNING"
        and "Loop tick socket unavailable" in r.getMessage()
    ]
    # (c) the witness is armed over TCP and the port is published
    assert payload["loop_tick_socket"] is True
    assert 0 < int(payload["loop_tick_tcp_port"]) <= 65535
    # (d) the POSIX socket node was never created
    assert not list(tmp_path.glob("**/gateway.loop-tick.*.sock"))


@pytest.mark.platforms("posix")
@pytest.mark.asyncio
async def test_loop_tick_witness_arms_on_posix(short_home):
    payload = await _run_heartbeat_until_payload(short_home)
    assert payload["loop_tick_socket"] is True


@pytest.mark.asyncio
async def test_slow_state_db_routing_save_does_not_stall_event_loop_or_liveness_probe(tmp_path, monkeypatch):
    """A slow state.db routing write must not hold SessionStore._lock or stall the event loop."""
    from datetime import datetime
    from gateway.config import GatewayConfig, Platform
    from gateway.session import SessionEntry, SessionSource, SessionStore
    from gateway.shutdown_watchdog import start_loop_liveness_watchdog

    write_entered = threading.Event()
    release_write = threading.Event()
    saved_payloads = []

    class _SlowRoutingDB:
        def load_gateway_routing_entries(self, scope=None):
            return {}

        def replace_routing_entries(self, entries, routing_scope=None):
            write_entered.set()
            assert release_write.wait(timeout=5.0), "test timed out waiting to release DB write"
            saved_payloads.append(dict(entries))
            return set()

        def upsert_routing_entry(self, key, entry_json, routing_scope=None):
            return None

    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    routing = _SlowRoutingDB()
    monkeypatch.setattr(SessionStore, "_routing_persistence", property(lambda self: SimpleNamespace(routing=routing)))
    store._write_sessions_json = False
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="42", chat_type="dm")
    key = store._generate_session_key(source)
    now = datetime.now()
    with store._lock:
        store._loaded = True
        store._entries[key] = SessionEntry(
            session_key=key,
            session_id="sess-1",
            created_at=now,
            updated_at=now,
            origin=source,
            platform=Platform.TELEGRAM,
            chat_type="dm",
        )

    exit_codes = []
    loop = asyncio.get_running_loop()
    with patch("gateway.shutdown_watchdog.os._exit", side_effect=exit_codes.append):
        watchdog = start_loop_liveness_watchdog(
            loop,
            probe_interval=0.04,
            probe_timeout=0.04,
            max_strikes=2,
        )
        writer_errors = []

        def _writer():
            try:
                assert store.suspend_session(key) is True
            except Exception as exc:  # pragma: no cover - surfaced below
                writer_errors.append(exc)

        t = threading.Thread(target=_writer, daemon=True)
        t.start()
        assert write_entered.wait(timeout=5.0), "routing save never entered state.db"
        try:
            # While state.db write is blocked, event-loop routing lookups and liveness probes stay live.
            started = time.monotonic()
            entry = store.lookup_by_session_key(key)
            assert entry is not None and entry.session_id == "sess-1"
            assert store.get_model_override(key) is None
            assert (time.monotonic() - started) < 0.25
            await asyncio.sleep(0.20)
            assert exit_codes == []
        finally:
            release_write.set()
            t.join(timeout=5.0)
            watchdog.stop()

    assert not writer_errors
    assert saved_payloads, "routing save did not commit"
    assert exit_codes == []


def test_session_store_turn_marker_and_prompt_pin_do_not_hold_lock_across_write(tmp_path, monkeypatch):
    """mark_turn_active and set_prompt_pin must release _lock before state.db persistence."""
    from datetime import datetime
    from gateway.config import GatewayConfig, Platform
    from gateway.session import SessionEntry, SessionSource, SessionStore

    write_entered = threading.Event()
    release_write = threading.Event()

    class _SlowSingleEntryDB:
        def load_gateway_routing_entries(self, scope=None):
            return {}

        def upsert_routing_entry(self, key, entry_json, routing_scope=None):
            write_entered.set()
            assert release_write.wait(timeout=5.0), "test timed out waiting to release single-entry write"

    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    routing = _SlowSingleEntryDB()
    monkeypatch.setattr(SessionStore, "_routing_persistence", property(lambda self: SimpleNamespace(routing=routing)))
    store._write_sessions_json = False
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="99", chat_type="dm")
    key = store._generate_session_key(source)
    now = datetime.now()
    with store._lock:
        store._loaded = True
        store._entries[key] = SessionEntry(
            session_key=key,
            session_id="sess-99",
            created_at=now,
            updated_at=now,
            origin=source,
            platform=Platform.TELEGRAM,
            chat_type="dm",
        )

    # 1. mark_turn_active
    tokens = []
    t1 = threading.Thread(target=lambda: tokens.append(store.mark_turn_active(key)), daemon=True)
    t1.start()
    assert write_entered.wait(timeout=5.0)
    try:
        entry = store.lookup_by_session_key(key)
        assert entry is not None
        assert entry.active_turn_token is None  # not published until persisted
    finally:
        release_write.set()
        t1.join(timeout=5.0)
    assert len(tokens) == 1 and tokens[0]
    assert store.lookup_by_session_key(key).active_turn_token == tokens[0]

    # 2. set_prompt_pin
    write_entered.clear()
    release_write.clear()
    pin = {
        "version": 1,
        "context_key": "ctx-1",
        "context_prompt": "hello",
        "redact_pii": False,
        "channel_prompt": None,
        "parent_chat_id": None,
    }
    pin_results = []
    t2 = threading.Thread(
        target=lambda: pin_results.append(store.set_prompt_pin(key, pin, expected_session_id="sess-99")),
        daemon=True,
    )
    t2.start()
    assert write_entered.wait(timeout=5.0)
    try:
        entry = store.lookup_by_session_key(key)
        assert entry is not None
        assert entry.prompt_pin is None  # not published until persisted
    finally:
        release_write.set()
        t2.join(timeout=5.0)
    assert pin_results == [True]
    assert store.get_prompt_pin(key, expected_session_id="sess-99") == pin


def test_loop_liveness_watchdog_defers_misses_while_state_db_writer_active(tmp_path):
    """Watchdog defers probe misses while a state.db writer holds the in-process mutex,
    then still fires on a genuine hang with no active writer."""
    from gateway.shutdown_watchdog import start_loop_liveness_watchdog
    from persistence.sqlite._state.write import writer_mutex_until

    loop = asyncio.new_event_loop()
    loop_ready = threading.Event()
    loop_thread = threading.Thread(
        target=lambda: (asyncio.set_event_loop(loop), loop_ready.set(), loop.run_forever()),
        daemon=True,
    )
    loop_thread.start()
    assert loop_ready.wait(timeout=5.0)

    exit_codes = []
    fired = threading.Event()

    def _fake_exit(code):
        exit_codes.append(code)
        fired.set()

    watchdog = None
    try:
        with patch("gateway.shutdown_watchdog.os._exit", side_effect=_fake_exit), patch(
            "gateway.shutdown_watchdog.get_shutdown_watchdog_dump_path",
            return_value=tmp_path / "watchdog.log",
        ):
            watchdog = start_loop_liveness_watchdog(
                loop,
                probe_interval=0.04,
                probe_timeout=0.04,
                max_strikes=2,
                max_writer_busy_misses=8,
                exit_code=75,
            )

            # Phase 1: block the loop longer than max_strikes * (interval + timeout),
            # while a state.db writer holds the in-process writer mutex.
            writer_lock = threading.Lock()
            writer_acquired = threading.Event()
            release_writer = threading.Event()

            def _busy_writer():
                with writer_mutex_until(writer_lock, time.monotonic() + 5.0):
                    writer_acquired.set()
                    release_writer.wait(timeout=5.0)

            wt = threading.Thread(target=_busy_writer, daemon=True)
            wt.start()
            assert writer_acquired.wait(timeout=5.0)

            loop_blocked = threading.Event()
            release_loop = threading.Event()

            def _block_loop():
                loop_blocked.set()
                release_loop.wait(timeout=5.0)

            loop.call_soon_threadsafe(_block_loop)
            assert loop_blocked.wait(timeout=5.0)
            time.sleep(0.22)  # > 2 misses at 0.08s/probe, but deferred while writer is active
            assert exit_codes == []

            release_loop.set()
            release_writer.set()
            wt.join(timeout=5.0)
            time.sleep(0.12)  # allow a healthy probe to reset counters
            assert exit_codes == []

            # Phase 2: genuine hang with NO state.db writer active -> must fire exit 75.
            loop_blocked.clear()
            release_loop.clear()
            loop.call_soon_threadsafe(_block_loop)
            assert loop_blocked.wait(timeout=5.0)
            assert fired.wait(timeout=5.0), "watchdog did not fire on genuine event-loop hang"
            assert exit_codes == [75]
            release_loop.set()
    finally:
        if watchdog is not None:
            watchdog.stop()
        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join(timeout=5.0)
        loop.close()


@pytest.mark.asyncio
async def test_kanban_run_task_commits_local_session_off_event_loop(tmp_path, monkeypatch):
    """gateway.session_kanban.run_task must commit state.db off the event loop."""
    from types import SimpleNamespace
    from gateway import session_kanban
    from persistence_assembly import profile_scope

    loop_thread_id = threading.get_ident()
    commit_thread_ids = []
    commit_entered = threading.Event()
    release_commit = threading.Event()

    class _StopAfterCommit(RuntimeError):
        pass

    def _fake_commit(db, *, epoch, receipt):
        commit_thread_ids.append(threading.get_ident())
        commit_entered.set()
        assert release_commit.wait(timeout=5.0), "timed out waiting to release kanban commit"

    async def _fake_tracked_write(authority, fn):
        return await asyncio.to_thread(fn)

    policy = SimpleNamespace(kanban_json=json.dumps({"db": str(tmp_path / "kb.db"), "board": "b"}))
    authority = SimpleNamespace(
        profile_id="prof-1",
        epoch=1,
        persistence=SimpleNamespace(scope=profile_scope(home=tmp_path), sessions=SimpleNamespace(get=lambda sid: None)),
    )
    connection = SimpleNamespace(
        native_owner=True,
        actor=SimpleNamespace(subject="user-1", capabilities={"session:create"}),
        authority=authority,
    )

    monkeypatch.setattr(session_kanban, "build_kanban_policy", lambda *_a, **_kw: (policy, {}))
    monkeypatch.setattr("gateway.run._load_gateway_config", lambda: {})
    monkeypatch.setattr("gateway.session_local.stage_local_session", lambda *_a, **_kw: {"session_id": "s-kb"})
    monkeypatch.setattr("gateway.session_local.commit_local_session", _fake_commit)
    monkeypatch.setattr("gateway.session_runtime_workers.tracked_write", _fake_tracked_write)
    monkeypatch.setattr(
        "gateway.session_local_recovery.restore_local_session",
        lambda *_a, **_kw: (_ for _ in ()).throw(_StopAfterCommit()),
    )

    task = asyncio.create_task(
        session_kanban.run_task(connection, {"board": "b", "task_id": "t-1", "run_id": "r-1", "claim_lock": "c-1"})
    )
    # Wait for commit_local_session to start on a worker thread without blocking the event loop.
    ticks = 0
    while not commit_entered.is_set() and ticks < 200:
        await asyncio.sleep(0.01)
        ticks += 1
    assert commit_entered.is_set(), "commit_local_session was not called"
    # Event loop remains responsive while commit_local_session is blocked.
    await asyncio.sleep(0.05)
    release_commit.set()
    with pytest.raises(_StopAfterCommit):
        await task
    assert commit_thread_ids and commit_thread_ids[0] != loop_thread_id
