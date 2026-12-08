"""#86515: the lock-free mode=ro read pool needs a CONFIRMED WAL header. When the on-disk probe at open
is blocked by a concurrent opener, apply_wal_with_fallback reports "wal" as the assumed mode with nothing
touched; the store holder must not turn that assumption into pooled readers on a file that is really DELETE."""
import math
import sqlite3
from contextlib import closing

import pytest

from persistence.sqlite._holder import StoreHolder
from sqlite_support import _WAL_SIZE_LIMIT_BYTES, is_sqlite_wal_reset_vulnerable


@pytest.mark.parametrize("journal_mode", ["delete", "wal"])
def test_blocked_probe_resolves_writer_mode_before_first_write(tmp_path, monkeypatch, journal_mode):
    path = tmp_path / "state.db"
    with closing(sqlite3.connect(path)) as seed:
        seed.execute("CREATE TABLE sample(value)")
    with closing(sqlite3.connect(path, isolation_level=None)) as sibling:
        assert sibling.execute("PRAGMA locking_mode=EXCLUSIVE").fetchone()[0] == "exclusive"
        assert sibling.execute(f"PRAGMA journal_mode={journal_mode}").fetchone()[0] == journal_mode
        sibling.execute("BEGIN EXCLUSIVE")

        retried = False

        def release_blocker(holder, started, deadline):
            nonlocal retried
            assert deadline == math.inf
            retried = True
            assert holder._conn is None
            sibling.close()
            return True

        # An unresolved probe must retry before schema initialization consumes its own budget.
        monkeypatch.setattr(StoreHolder, "_WRITE_PATIENCE_S", 0)
        monkeypatch.setattr(StoreHolder, "_sleep_before_write_retry", release_blocker)
        with StoreHolder(path) as db:
            assert retried
            db._execute_write(lambda conn: conn.execute("INSERT INTO sample VALUES (1)"))
            if journal_mode == "wal":
                assert db._wal_active
                threshold = db._conn.execute("PRAGMA wal_autocheckpoint").fetchone()[0]
                assert (threshold > 0) == is_sqlite_wal_reset_vulnerable()
                assert db._conn.execute("PRAGMA journal_size_limit").fetchone()[0] == _WAL_SIZE_LIMIT_BYTES
                if is_sqlite_wal_reset_vulnerable():
                    assert db._checkpoint_worker is None
                else:
                    assert db._checkpoint_worker.thread.is_alive()
            else:
                assert not db._wal_active
                assert db._checkout_read_conn() is None


def test_confirmed_wal_file_keeps_read_pool(tmp_path):
    path = tmp_path / "state.db"
    db = StoreHolder(path)
    try:
        if sqlite3.connect(str(path)).execute("PRAGMA journal_mode").fetchone()[0].lower() != "wal":
            return  # vulnerable-SQLite or WAL-refusing filesystem: nothing to confirm
        assert db._wal_active is True
    finally:
        db.close()


def test_existing_wal_on_vulnerable_sqlite_has_no_concurrent_checkpoint(tmp_path, monkeypatch):
    from persistence.sqlite._state import checkpoint

    path = tmp_path / "state.db"
    with closing(sqlite3.connect(path)) as seed:
        assert seed.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        seed.execute("CREATE TABLE sample(value)")

    # SQLite 3.51.2 predates the upstream WAL-reset fix in 3.51.3.
    monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 51, 2))
    with StoreHolder(path) as db:
        assert db._wal_active
        assert db._checkpoint_worker is None
        threshold = db._conn.execute("PRAGMA wal_autocheckpoint").fetchone()[0]
        assert threshold > 0
        db._execute_write(lambda conn: conn.execute("INSERT INTO sample VALUES (1)"))
        monkeypatch.setattr(checkpoint, "_connect_tracked_db", lambda *a, **kw: pytest.fail("opened a checkpoint connection"))
        db._try_wal_checkpoint()
        assert db._read_one("SELECT value FROM sample")[0] == 1
        wal = path.with_name("state.db-wal")
        # Updating one row dirties the same page each commit, so after a checkpoint
        # SQLite can reuse the existing frames for every subsequent cycle.
        for cycle in range(3):
            for _ in range(threshold):
                db._execute_write(lambda conn: conn.execute("UPDATE sample SET value = 1 - value"))
            if cycle == 0:
                first_cycle_bytes = wal.stat().st_size
            else:
                assert wal.stat().st_size <= first_cycle_bytes
