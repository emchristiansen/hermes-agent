"""Background WAL maintenance for one open writable holder."""

import logging
import sqlite3
import threading
import weakref
from contextlib import closing
from pathlib import Path

from persistence.sqlite._state.dbfile import _connect_tracked_db
from sqlite_support import _apply_wal_companions, is_sqlite_wal_reset_vulnerable

# SQLite defaults to checkpointing every 1000 pages (https://sqlite.org/wal.html#ckpt).
AUTO_CHECKPOINT_PAGES = 1000

logger = logging.getLogger("hermes_state")
# Sample quiet WALs twice, five seconds apart, including after a pinned reader exits.
CHECK_INTERVAL_S = 5
# 16 MiB is about 1/32 of the measured 524,476,416-byte root database.
# The 38,012,882,944-byte implementer database also uses indexed receipt lookups.
WRITER_CACHE_KIB = 16 * 1024


class WalCheckpointer:
    def __init__(self, holder):
        self.holder = weakref.ref(holder)
        self.wake = threading.Event()
        self.stopped = False
        self.thread = threading.Thread(target=self.run, name="state-wal-checkpoint", daemon=True)

    def stop(self):
        self.stopped = True
        self.wake.set()

    def run(self):
        previous = None
        while not self.stopped:
            requested = self.wake.wait(CHECK_INTERVAL_S)
            self.wake.clear()
            holder = self.holder()
            if holder is None:
                return
            with holder._checkpoint_guard:
                if self.stopped:
                    return
                previous = run_pass(holder, None if requested else previous)
            del holder


def run_pass(holder, previous):
    """Return the WAL signature for comparison after a full idle interval."""
    # Even PASSIVE can race a writer resetting the WAL on affected SQLite releases.
    if is_sqlite_wal_reset_vulnerable():
        return None
    try:
        wal = Path(str(holder.db_path) + "-wal")
        stat = wal.stat()
        signature = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        if not stat.st_size or not holder._checkpoint_allowed():
            return None
        uri = holder.db_path.resolve().as_uri() + "?mode=rw"
        with closing(_connect_tracked_db(uri, tracking_path=holder.db_path, uri=True,
                                         timeout=0, isolation_level=None)) as conn:
            # Only the holder owns final-close cleanup of this generation.
            flag = getattr(sqlite3, "SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE", None)
            if flag is not None and hasattr(conn, "setconfig"):
                conn.setconfig(flag, True)
            if conn.execute("PRAGMA main.journal_mode").fetchone()[0] != "wal":
                return None
            conn.execute("PRAGMA synchronous=FULL")
            _apply_wal_companions(conn)
            if not holder._checkpoint_allowed():
                return None
            busy, frames, copied = conn.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
            if signature == previous and not busy and frames == copied and frames >= 0 and holder._checkpoint_allowed():
                now = wal.stat()
                if signature == (now.st_ino, now.st_mtime_ns, now.st_size):
                    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            return signature
    except FileNotFoundError:
        return None
    except (OSError, sqlite3.Error) as exc:
        logger.warning("WAL checkpoint for %s failed: %s", holder.db_path, exc)
        return None
