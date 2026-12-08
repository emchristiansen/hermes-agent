"""State stores keep commits durable while a reader pins the WAL."""

import sqlite3
import threading
from contextlib import closing

import pytest

from sqlite_support import is_sqlite_wal_reset_vulnerable
from persistence.sqlite._holder import StoreHolder
from tests.waiting import wait_until


# Match the existing checkpoint tests’ ten-second worker wait on busy CI hosts.
CHECKPOINT_WAIT_S = 10

pytestmark = pytest.mark.skipif(is_sqlite_wal_reset_vulnerable(), reason="requires a fixed SQLite WAL runtime")


def test_writer_pragmas_on_open_and_reopen(tmp_path):
    with StoreHolder(tmp_path / "state.db") as db:
        for _ in range(2):
            db._execute_write(lambda conn: conn.execute("SELECT 1"))
            assert db._conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            assert db._conn.execute("PRAGMA wal_autocheckpoint").fetchone()[0] == 0
            assert db._conn.execute("PRAGMA synchronous").fetchone()[0] >= 2
            assert db._conn.execute("PRAGMA cache_size").fetchone()[0] < -2000
            assert db._conn.execute("PRAGMA journal_size_limit").fetchone()[0] > 0
            db.close()


def test_idle_checkpoint_retries_after_reader_without_another_write(tmp_path, monkeypatch):
    from persistence.sqlite._state import checkpoint

    monkeypatch.setattr(checkpoint, "CHECK_INTERVAL_S", 0.05)
    idle_pass = threading.Event()
    run_pass = checkpoint.run_pass

    def observe(holder, previous):
        signature = run_pass(holder, previous)
        if signature is not None and previous == signature:
            idle_pass.set()
        return signature

    monkeypatch.setattr(checkpoint, "run_pass", observe)
    path = tmp_path / "state.db"
    wal = tmp_path / "state.db-wal"
    with StoreHolder(path) as db:
        db._execute_write(lambda conn: conn.execute("CREATE TABLE sample (value)"))
        reader = sqlite3.connect(path)
        try:
            reader.execute("BEGIN")
            assert reader.execute("SELECT * FROM sample").fetchall() == []
            db._execute_write(lambda conn: conn.execute("INSERT INTO sample VALUES (1)"))
            assert reader.execute("SELECT * FROM sample").fetchall() == []
            assert idle_pass.wait(10)
            assert wal.stat().st_size > 0
        finally:
            reader.close()
        # No more commits; even a held writer mutex cannot prevent the idle pass.
        with db._lock:
            wait_until(lambda: wal.stat().st_size == 0, timeout=10)
        assert db._conn.execute("SELECT value FROM sample").fetchone()[0] == 1


def test_reader_and_writer_finish_during_checkpoint(tmp_path, monkeypatch):
    from persistence.sqlite._state import checkpoint

    entered = threading.Event()
    resume = threading.Event()
    timed_out = threading.Event()
    connect = checkpoint._connect_tracked_db

    def pause(sql):
        if sql == "PRAGMA wal_checkpoint(PASSIVE)":
            entered.set()
            if not resume.wait(10):
                timed_out.set()

    def traced_connect(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.set_trace_callback(pause)
        return conn

    monkeypatch.setattr(checkpoint, "_connect_tracked_db", traced_connect)
    with StoreHolder(tmp_path / "state.db") as db:
        db._execute_write(lambda conn: conn.execute("CREATE TABLE sample (value)"))
        db._request_checkpoint()
        try:
            assert entered.wait(10)
            db._execute_write(lambda conn: conn.execute("INSERT INTO sample VALUES (1)"))
            assert db._read_one("SELECT value FROM sample")[0] == 1
            assert not timed_out.is_set()
        finally:
            resume.set()


def test_passive_checkpoint_returns_inside_write_transaction(tmp_path, monkeypatch):
    from persistence.sqlite._state import checkpoint

    completed = threading.Event()
    run_pass = checkpoint.run_pass

    def observe(holder, previous):
        signature = run_pass(holder, previous)
        if signature is not None:
            completed.set()
        return signature

    path = tmp_path / "state.db"
    with StoreHolder(path) as db:
        db._execute_write(lambda conn: conn.execute("CREATE TABLE sample (value)"))

        def insert_while_checkpointing(conn):
            conn.execute("INSERT INTO sample VALUES (1)")
            monkeypatch.setattr(checkpoint, "run_pass", observe)
            db._request_checkpoint()
            assert completed.wait(CHECKPOINT_WAIT_S)
            assert conn.in_transaction

        db._execute_write(insert_while_checkpointing)
        with db._checkpoint_guard:
            assert run_pass(db, None) is not None
        # Read the checkpointed main file independently of the WAL.
        with closing(sqlite3.connect(path.as_uri() + "?immutable=1", uri=True)) as reader:
            assert reader.execute("SELECT value FROM sample").fetchall() == [(1,)]
