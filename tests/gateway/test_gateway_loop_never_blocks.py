"""Regression tests: slow state.db writers must not stall the gateway event loop or trip the liveness watchdog."""

from __future__ import annotations

import asyncio
import threading
import time
from unittest.mock import patch

from gateway.shutdown_watchdog import start_loop_liveness_watchdog
from persistence.sqlite._holder import StoreHolder
from gateway.session_persistence import register_gateway_loop
from persistence.core.writer_activity import active_writer_snapshot, writer_status
from persistence.sqlite._state.write import (
    writer_mutex_until,
)


def test_slow_state_db_writer_does_not_stall_loop_liveness_probe(tmp_path):
    """While a background thread holds the state.db writer mutex for longer than
    max_strikes * (probe_interval + probe_timeout), offloaded writes (including
    SessionStore._flush_pending_save on the registered gateway loop) never block
    the loop thread, so liveness probes keep succeeding and the watchdog never exits."""
    db = StoreHolder(tmp_path / "state.db")
    loop = asyncio.new_event_loop()
    loop_ready = threading.Event()
    loop_thread = threading.Thread(
        target=lambda: (asyncio.set_event_loop(loop), loop_ready.set(), loop.run_forever()),
        daemon=True,
    )
    loop_thread.start()
    assert loop_ready.wait(timeout=5.0)

    exit_codes: list[int] = []
    watchdog = None
    writer_holding = threading.Event()
    release_writer = threading.Event()
    flush_done = threading.Event()

    def _slow_writer():
        def _hold(conn):
            writer_holding.set()
            release_writer.wait(timeout=5.0)

        db._execute_write(_hold, patience_s=5.0)

    try:
        with patch("gateway.shutdown_watchdog._hard_exit", side_effect=exit_codes.append), patch(
            "gateway.shutdown_watchdog._mark_exited_quietly",
        ), patch(
            "gateway.shutdown_watchdog.get_shutdown_watchdog_dump_path",
            return_value=tmp_path / "watchdog.log",
        ):
            loop.call_soon_threadsafe(register_gateway_loop, loop)
            watchdog = start_loop_liveness_watchdog(
                loop,
                probe_interval=0.03,
                probe_timeout=0.03,
                max_strikes=2,
                max_writer_busy_misses=2,
                exit_code=75,
            )

            wt = threading.Thread(target=_slow_writer, daemon=True)
            wt.start()
            assert writer_holding.wait(timeout=5.0)

            # Simulate an on-loop SessionStore._flush_pending_save() hitting a blocked writer.
            from gateway.session_persistence import SessionPersistenceMixin

            class _FakeStore(SessionPersistenceMixin):
                def __init__(self):
                    self._lock = threading.Lock()
                    self._pending_routing_save = ({"k": {}}, 1)
                    self._pending_strip_retired_mirror = False

                def _persist_routing_data(self, data, generation):
                    db._execute_write(lambda conn: None, patience_s=5.0)
                    flush_done.set()

            store = _FakeStore()
            # Calling _flush_pending_save on the gateway loop must return immediately (offloaded).
            called = threading.Event()

            def _trigger_on_loop():
                store._flush_pending_save()
                called.set()

            loop.call_soon_threadsafe(_trigger_on_loop)
            assert called.wait(timeout=0.2), "_flush_pending_save blocked the gateway event loop"

            # Verify the loop answers liveness probes promptly while the writer is still held.
            for _ in range(5):
                probe = threading.Event()
                loop.call_soon_threadsafe(probe.set)
                assert probe.wait(timeout=0.1), "event loop stalled while state.db writer was busy"
                time.sleep(0.04)

            assert exit_codes == []
            release_writer.set()
            wt.join(timeout=5.0)
            assert flush_done.wait(timeout=5.0)
            assert exit_codes == []
    finally:
        register_gateway_loop(None)
        if watchdog is not None:
            watchdog.stop()
            watchdog.join(timeout=2.0)
        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join(timeout=5.0)
        db.close()


def test_track_writer_mutex_exposes_writer_reads_and_checkpoints_to_watchdog(tmp_path, monkeypatch):
    with StoreHolder(tmp_path / "state.db") as db:
        monkeypatch.setattr(db, "_checkout_read_conn", lambda: None)
        before, _ = writer_status()
        with db._read_ctx() as conn:
            assert conn is db._conn
            assert db._writer_owner[1] == "StoreHolder._read_ctx"
            assert any(row["site"] == "StoreHolder._read_ctx" for row in active_writer_snapshot())
        assert db._writer_owner is None

        checkpoint_sites = []
        def observe(statement):
            if "wal_checkpoint" in statement:
                checkpoint_sites.append(db._writer_owner[1])

        db._conn.set_trace_callback(observe)
        try:
            db._try_wal_checkpoint()
        finally:
            db._conn.set_trace_callback(None)
        assert checkpoint_sites == ["StoreHolder._try_wal_checkpoint"]
        assert db._writer_owner is None
        assert writer_status()[0] >= before + 4


def test_watchdog_does_not_kill_progressing_writer_beyond_busy_ceiling(tmp_path):
    """When state.db writers keep making forward progress (writer_activity_seq advancing),
    the watchdog must not exhaust max_writer_busy_misses and kill the gateway, while a
    genuine hang with no writer activity still exits 75."""
    loop = asyncio.new_event_loop()
    loop_ready = threading.Event()
    loop_thread = threading.Thread(
        target=lambda: (asyncio.set_event_loop(loop), loop_ready.set(), loop.run_forever()),
        daemon=True,
    )
    loop_thread.start()
    assert loop_ready.wait(timeout=5.0)

    exit_codes: list[int] = []
    fired = threading.Event()

    def _fake_exit(code):
        exit_codes.append(code)
        fired.set()

    stop_churn = threading.Event()
    release_loop = threading.Event()
    watchdog = None
    ct = None
    try:
        with patch("gateway.shutdown_watchdog._hard_exit", side_effect=_fake_exit), patch(
            "gateway.shutdown_watchdog._mark_exited_quietly",
        ), patch(
            "gateway.shutdown_watchdog.get_shutdown_watchdog_dump_path",
            return_value=tmp_path / "watchdog.log",
        ):
            try:
                watchdog = start_loop_liveness_watchdog(
                    loop,
                    probe_interval=0.05,
                    probe_timeout=0.08,
                    max_strikes=2,
                    max_writer_busy_misses=2,
                    exit_code=75,
                )

                # Continuously cycle the writer mutex (progressing writer) while the loop is stalled
                # for longer than (max_writer_busy_misses + max_strikes) probes.
                writer_lock = threading.Lock()

                def _churn():
                    while not stop_churn.is_set():
                        with writer_mutex_until(writer_lock, time.monotonic() + 1.0):
                            time.sleep(0.005)

                ct = threading.Thread(target=_churn, daemon=True)
                ct.start()

                loop_blocked = threading.Event()

                def _block():
                    loop_blocked.set()
                    release_loop.wait(timeout=10.0)

                loop.call_soon_threadsafe(_block)
                assert loop_blocked.wait(timeout=5.0)
                time.sleep(0.65)  # > (2 + 2) * 0.13s probes, all with writer progress
                assert exit_codes == []

                # Stop writer churn while loop stays genuinely hung -> must now fire exit 75.
                stop_churn.set()
                ct.join(timeout=5.0)
                assert fired.wait(timeout=5.0), "watchdog failed to fire on genuine hang after writer stopped"
                assert exit_codes == [75]
            finally:
                stop_churn.set()
                release_loop.set()
                if watchdog is not None:
                    watchdog.stop()
                    watchdog.join(timeout=2.0)
                if ct is not None:
                    ct.join(timeout=2.0)
    finally:
        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join(timeout=5.0)
