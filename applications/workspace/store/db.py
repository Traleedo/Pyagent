"""SQLite connection conventions shared by all workspace stores.

Deliberately identical to pyagent's CheckpointStore/MemoryStore pattern:
one connection created with ``check_same_thread=False`` (services run agent
loops on worker threads), an RLock serializing every access, WAL +
busy_timeout, and an idempotent ``set_up()``.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path


def connect_db(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def prepare_conn(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA foreign_keys=ON")
