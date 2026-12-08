"""WAL checkpoint scheduling, failure reporting and explicit administrator maintenance."""

import logging
import sqlite3

import pytest

from persistence.sqlite import _registry
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.admin import SQLiteStoreAdmin
from persistence.sqlite.admin._maintenance import _FtsStorageOptimizer


class TrackingConnection:
    """sqlite3.Connection proxy that records executed SQL strings."""

    def __init__(self, conn):
        self._conn = conn
        self.execute_calls = []

    def execute(self, sql, *args, **kwargs):
        self.execute_calls.append(sql)
        return self._conn.execute(sql, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._conn, name)


@pytest.fixture()
def db(tmp_path):
    """Create a store holder with a temp database file."""
    db_path = tmp_path / "test_state.db"
    session_db = StoreHolder(db_path)
    yield session_db
    try:
        session_db.close()
    except Exception:
        pass


def test_manual_pass_uses_separate_connection(db, monkeypatch):
    from persistence.sqlite._state import checkpoint

    if not db._wal_active:
        pytest.skip("requires WAL mode")
    connect = checkpoint._connect_tracked_db
    calls = []

    def tracked(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.set_trace_callback(calls.append)
        return conn

    monkeypatch.setattr(checkpoint, "_connect_tracked_db", tracked)
    db._try_wal_checkpoint()
    assert [sql for sql in calls if "wal_checkpoint(" in sql] == ["PRAGMA wal_checkpoint(PASSIVE)"]


def test_failed_checkpoint_is_logged(db, caplog, monkeypatch):
    from persistence.sqlite._state import checkpoint

    if not db._wal_active:
        pytest.skip("requires WAL mode")

    def fail(*args, **kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(checkpoint, "_connect_tracked_db", fail)
    with caplog.at_level(logging.WARNING):
        db._try_wal_checkpoint()
    assert "disk I/O error" in caplog.text


def test_close_skips_explicit_checkpoint(db):
    calls = []
    db._conn.set_trace_callback(calls.append)
    db.close()
    assert not any("wal_checkpoint(" in sql for sql in calls)


class TestVacuumUsesPassive:
    """Manual vacuum paths must checkpoint PASSIVE, never TRUNCATE."""

    def test_vacuum_uses_passive_before_vacuum(self, tmp_path):
        """The admin's vacuum() checkpoints PASSIVE before VACUUM.

        A TRUNCATE checkpoint AFTER the VACUUM is expected: VACUUM rewrites
        every page through the WAL, so without it a 3 GB database leaves a
        3 GB state.db-wal behind and `sessions optimize` becomes a net disk
        LOSS. The #45383 tearing concern is about truncating while another
        writer is mid-transaction: the pre-VACUUM checkpoint stays PASSIVE
        for that reason; the post-VACUUM truncate runs under the same
        exclusive-lock window the VACUUM itself required.
        """
        db = _registry.acquire(tmp_path / "test_state.db")  # the admin vacuums on the registry's writer
        real_conn = db._conn
        tracking_conn = TrackingConnection(real_conn)
        db._conn = tracking_conn

        SQLiteStoreAdmin(db.db_path, read_only=False).vacuum()

        checkpoint_calls = [
            c for c in tracking_conn.execute_calls if "wal_checkpoint" in c.lower()
        ]
        truncate_calls = [c for c in checkpoint_calls if "TRUNCATE" in c]
        passive_calls = [c for c in checkpoint_calls if "PASSIVE" in c]
        vacuum_calls = [
            c for c in tracking_conn.execute_calls if c.strip().upper() == "VACUUM"
        ]
        assert passive_calls == ["PRAGMA wal_checkpoint(PASSIVE)"]
        assert vacuum_calls == ["VACUUM"]
        assert truncate_calls == ["PRAGMA wal_checkpoint(TRUNCATE)"]
        vacuum_index = tracking_conn.execute_calls.index(vacuum_calls[0])
        assert tracking_conn.execute_calls.index(passive_calls[0]) < vacuum_index
        # TRUNCATE must come only AFTER the VACUUM (never before it).
        assert tracking_conn.execute_calls.index(truncate_calls[0]) > vacuum_index

    def test_optimize_storage_uses_passive_after_vacuum(self, db):
        """optimize_fts_storage() checkpoints PASSIVE after its VACUUM."""
        real_conn = db._conn
        tracking_conn = TrackingConnection(real_conn)
        db._conn = tracking_conn

        result = _FtsStorageOptimizer(db).optimize_fts_storage(vacuum=True)

        checkpoint_calls = [
            c for c in tracking_conn.execute_calls if "wal_checkpoint" in c.lower()
        ]
        truncate_calls = [c for c in checkpoint_calls if "TRUNCATE" in c]
        passive_calls = [c for c in checkpoint_calls if "PASSIVE" in c]
        vacuum_calls = [
            c for c in tracking_conn.execute_calls if c.strip().upper() == "VACUUM"
        ]
        assert result["ok"] is True
        assert result["vacuumed"] is True
        assert truncate_calls == []
        assert passive_calls == ["PRAGMA wal_checkpoint(PASSIVE)"]
        assert vacuum_calls == ["VACUUM"]
        assert tracking_conn.execute_calls.index(
            vacuum_calls[0]
        ) < tracking_conn.execute_calls.index(passive_calls[0])


class TestCheckpointFrequency:
    """Checkpoint triggers every N writes."""

    def test_checkpoint_triggers_at_interval(self, db):
        """Writes signal the background worker at the configured interval."""
        call_count = [0]
        original = db._request_checkpoint

        def counting_checkpoint():
            call_count[0] += 1
            original()

        db._request_checkpoint = counting_checkpoint

        # Write exactly _CHECKPOINT_EVERY_N_WRITES sessions to trigger one checkpoint
        n = db._CHECKPOINT_EVERY_N_WRITES
        import time as _time
        for i in range(n):
            db._execute_write(lambda conn, _i=i: conn.execute(
                "INSERT INTO sessions (id, source, started_at) VALUES (?, ?, ?)",
                (f"sess_{_i}", "test", _time.time()),
            ))

        assert call_count[0] == 1, (
            f"Expected 1 checkpoint after {n} writes, got {call_count[0]}"
        )
