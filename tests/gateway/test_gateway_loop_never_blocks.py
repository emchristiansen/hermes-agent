"""Regression tests: slow state.db writers must not stall the gateway event loop or trip the liveness watchdog."""

from __future__ import annotations

import asyncio
import threading
import time
from unittest.mock import MagicMock, patch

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
    assert loop_ready.wait(timeout=60)

    exit_codes: list[int] = []
    watchdog = None
    writer_holding = threading.Event()
    release_writer = threading.Event()
    flush_done = threading.Event()

    def _slow_writer():
        def _hold(conn):
            writer_holding.set()
            release_writer.wait()

        db._execute_write(_hold, patience_s=60)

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
                # Accelerated probe cadence exercises watchdog scheduling within a unit test.
                probe_interval=0.03,
                probe_timeout=0.03,
                max_strikes=2,
                max_writer_busy_misses=2,
                exit_code=75,
            )

            try:
                wt = threading.Thread(target=_slow_writer, daemon=True)
                wt.start()
                assert writer_holding.wait(timeout=60)

                # Simulate an on-loop SessionStore._flush_pending_save() hitting a blocked writer.
                from gateway.session_persistence import SessionPersistenceMixin

                class _FakeStore(SessionPersistenceMixin):
                    def __init__(self):
                        self._lock = threading.Lock()
                        self._pending_routing_save = ({"k": {}}, 1)
                        self._pending_strip_retired_mirror = False

                    def _persist_routing_data(self, data, generation):
                        db._execute_write(lambda conn: None, patience_s=60)
                        flush_done.set()

                store = _FakeStore()
                # Calling _flush_pending_save on the gateway loop must return immediately (offloaded).
                called = threading.Event()

                def _trigger_on_loop():
                    store._flush_pending_save()
                    called.set()

                loop.call_soon_threadsafe(_trigger_on_loop)
                assert called.wait(timeout=60), "_flush_pending_save blocked the gateway event loop"

                # Verify the loop answers liveness probes promptly while the writer is still held.
                probe = threading.Event()
                loop.call_soon_threadsafe(probe.set)
                assert probe.wait(timeout=60)
                assert not release_writer.is_set()

                assert exit_codes == []
                release_writer.set()
                wt.join(timeout=60)
                assert flush_done.wait(timeout=60)
                assert exit_codes == []
            finally:
                release_writer.set()
                watchdog.stop()
                watchdog.join()
                wt.join()
    finally:
        register_gateway_loop(None)
        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join(timeout=60)
        db.close()


def test_track_writer_mutex_exposes_writer_reads_and_checkpoints_to_watchdog(tmp_path, monkeypatch):
    with StoreHolder(tmp_path / "state.db") as db:
        monkeypatch.setattr(db, "_checkout_read_conn", lambda **kwargs: None)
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


def test_unrelated_writer_churn_does_not_excuse_a_hung_loop(tmp_path):
    loop = MagicMock(spec=asyncio.AbstractEventLoop)
    unrelated_lock = threading.Lock()
    fired = threading.Event()
    exits = []

    def miss(callback):
        # Each unanswered probe sees a different global sequence.
        with writer_mutex_until(unrelated_lock, time.monotonic() + 60):
            pass

    def exit_double(code):
        exits.append(code)
        fired.set()

    loop.call_soon_threadsafe.side_effect = miss
    with patch("gateway.shutdown_watchdog._hard_exit", side_effect=exit_double), patch(
        "gateway.shutdown_watchdog._run_liveness_forensics", return_value=True
    ):
        # Accelerated probe intervals exercise the real strike decision without a minute per miss.
        watchdog = start_loop_liveness_watchdog(loop, probe_interval=0.01, probe_timeout=0.01,
                                                max_strikes=3, max_writer_busy_misses=10)
        try:
            assert fired.wait(60)
        finally:
            watchdog.stop()
            watchdog.join()
    assert exits == [75]
    assert loop.call_soon_threadsafe.call_count == 3


def test_fts_merge_and_close_register_the_held_writer(tmp_path):
    from persistence.sqlite._schema import _merge_fts_incrementally

    db = StoreHolder(tmp_path / "state.db")
    seen = set()

    def observe(sql):
        if "merge" in sql or "wal_checkpoint" in sql:
            seen.update(row["site"] for row in active_writer_snapshot())

    db._conn.set_trace_callback(observe)
    try:
        _merge_fts_incrementally(db, max_pages=1, max_commands=1)
    finally:
        db.close()
    assert {"_merge_fts_incrementally", "StoreHolder.close"} <= seen
