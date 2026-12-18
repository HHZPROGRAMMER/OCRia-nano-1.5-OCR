import fcntl
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from uzbek_corpus.config import DB, LOCK


@contextmanager
def exclusive_lock(lock_path=LOCK):
    """Acquire non-blocking exclusive flock on a lock file."""
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield handle
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def connect_rw(db_path=DB, timeout=60, row_factory=sqlite3.Row):
    """Open SQLite connection in WAL mode with FULL durability."""
    conn = sqlite3.connect(str(db_path), timeout=timeout)
    if row_factory is not None:
        conn.row_factory = row_factory
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=FULL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def connect_ro(db_path=DB, timeout=15, row_factory=sqlite3.Row):
    """Open strictly read-only SQLite connection."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=timeout)
    if row_factory is not None:
        conn.row_factory = row_factory
    return conn
