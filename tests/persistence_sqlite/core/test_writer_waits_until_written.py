"""A write that must land waits for the in-process writer mutex until it is free; it never fails on a timer.

Regression for the 2026-12-07 refusals: ``apply_worker_receipt`` held the mutex 25-94 s and every routine
write behind it was refused at the old 20 s patience (``kanban.run`` crashed three card attempts). Now:

* a routine write behind a holder that keeps the mutex past the old 20 s patience completes once the
  holder commits, and while it waits it logs, each ``WRITE_PROGRESS_LOG_S``, a line naming the holder;
* a thread that asks for the mutex it already holds (a nested write, or a read served on the writer
  connection) fails at once with ``WriterMutexReentered`` instead of waiting on itself for ever.
"""

import logging
import threading
import time

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._state import write as write_phase
from persistence.sqlite._state.write import WriterMutexReentered
from persistence.sqlite.conversation._store.sessions import create_session, get_session

# The patience routine writes had before this change; the holder keeps the mutex past it.
_OLD_ROUTINE_PATIENCE_S = 20.0
_HOLD_S = _OLD_ROUTINE_PATIENCE_S + 1.0
# Progress lines every 5 s instead of 30 s, so a 21 s hold yields several within the test.
_PROGRESS_LOG_S = 5.0


@pytest.fixture()
def db(tmp_path):
    handle = StoreHolder(tmp_path / "state.db")
    create_session(handle, "owned", "test")
    yield handle
    handle.close()


def test_routine_write_waits_out_a_holder_past_the_old_patience_and_names_it(db, monkeypatch, caplog):
    monkeypatch.setattr(write_phase, "WRITE_PROGRESS_LOG_S", _PROGRESS_LOG_S)
    held, release = threading.Event(), threading.Event()

    def long_receipt(conn):
        held.set()
        release.wait(_HOLD_S)  # the holder commits only after the old patience has passed
        conn.execute("UPDATE sessions SET title = ? WHERE id = ?", ("holder", "owned"))

    holder = threading.Thread(target=lambda: db._execute_write(long_receipt), name="receipt-holder")
    holder.start()
    assert held.wait(5), "holder never took the writer mutex"

    outcome = []
    waiter_done = threading.Event()

    def routine_write():
        try:
            # Default patience: a routine write, which must land.
            db._write_sql("UPDATE sessions SET title = ? WHERE id = ?", ("waiter", "owned"))
            outcome.append("written")
        except Exception as exc:  # health: allow BLE001 -- recorded for the assertion below
            outcome.append(exc)
        finally:
            waiter_done.set()

    started = time.monotonic()
    with caplog.at_level(logging.WARNING, logger="hermes_state"):
        waiter = threading.Thread(target=routine_write, name="routine-waiter")
        waiter.start()
        assert waiter_done.wait(_HOLD_S + 30), "the routine write never completed after the holder released"
        holder.join(10)
        waiter.join(10)
    waited = time.monotonic() - started

    assert outcome == ["written"], outcome
    assert waited > _OLD_ROUTINE_PATIENCE_S, f"the holder released after only {waited:.1f}s"
    assert get_session(db, "owned")["title"] == "waiter"  # landed after the holder's commit
    progress = [r.getMessage() for r in caplog.records if "still waiting" in r.getMessage()]
    assert len(progress) >= 3, progress  # one per slice while the 21 s hold lasted
    for line in progress:
        assert "routine-waiter" in line  # the waiting thread
        assert "receipt-holder" in line and "long_receipt" in line  # the holder thread and its write site
        assert "held for" in line
        assert "UPDATE" not in line  # code locations only, no SQL
    assert not any("exceeded write patience" in r.getMessage() for r in caplog.records)
    assert getattr(db, "_writer_owner", None) is None
    assert getattr(db, "_writer_owner_ident", None) is None


def test_nested_write_on_the_holder_thread_fails_at_once(db):
    def outer(conn):
        conn.execute("UPDATE sessions SET title = ? WHERE id = ?", ("outer", "owned"))
        db._write_sql("UPDATE sessions SET title = ? WHERE id = ?", ("nested", "owned"))

    started = time.monotonic()
    with pytest.raises(WriterMutexReentered, match="re-entered on its holder thread"):
        db._execute_write(outer)
    assert time.monotonic() - started < 2.0, "a re-entrant request waited instead of failing at once"
    # The outer transaction rolled back; the mutex is free for the next write.
    assert get_session(db, "owned")["title"] != "outer"
    db._write_sql("UPDATE sessions SET title = ? WHERE id = ?", ("after", "owned"))
    assert get_session(db, "owned")["title"] == "after"


def test_writer_connection_read_inside_a_write_fails_at_once(db, monkeypatch):
    """With no pooled reader free, a read is served on the writer connection under the mutex: inside
    a write on the same thread that request would wait on itself."""
    monkeypatch.setattr(db, "_checkout_read_conn", lambda **kwargs: None)

    def outer(conn):
        with db._read_ctx() as read:
            read.execute("SELECT 1").fetchone()

    started = time.monotonic()
    with pytest.raises(WriterMutexReentered):
        db._execute_write(outer)
    assert time.monotonic() - started < 2.0
    # A read outside any write still uses the writer connection and returns.
    with db._read_ctx() as read:
        name, site, acquired = db._writer_owner
        assert name == threading.current_thread().name
        assert site[0].co_name == "writer_connection_read"
        assert started <= acquired <= time.monotonic()
        assert read.execute("SELECT 1").fetchone()[0] == 1
    assert getattr(db, "_writer_owner_ident", None) is None

    assert db._writer_owner is None


@pytest.mark.asyncio
async def test_gateway_loop_write_is_rejected_before_lock_acquisition(db):
    import asyncio
    from persistence.sqlite._state.write import GatewayLoopWrite, register_gateway_loop

    register_gateway_loop(asyncio.get_running_loop())
    sql = "UPDATE sessions SET title = ? WHERE id = ?"
    with pytest.raises(GatewayLoopWrite, match="gateway loop"):
        db._write_sql(sql, ("loop", "owned"))
    assert "gateway loop" in write_phase._gateway_loop_violations.pop()
    await asyncio.to_thread(db._write_sql, sql, ("worker", "owned"))
    assert get_session(db, "owned")["title"] == "worker"
