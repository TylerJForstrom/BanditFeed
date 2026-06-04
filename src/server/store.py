"""SQLite event log: sessions + per-impression events."""

import sqlite3
from pathlib import Path
from typing import List, Tuple


_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    algorithm TEXT NOT NULL,
    created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    ts INTEGER NOT NULL,
    item_id INTEGER NOT NULL,
    reward INTEGER NOT NULL,
    score REAL,
    FOREIGN KEY (session_id) REFERENCES sessions(id)
);

CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id);
"""


class EventStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False because FastAPI/uvicorn dispatches across threads
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def add_session(self, session_id: str, algorithm: str, ts: int) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO sessions(id, algorithm, created_at) VALUES (?, ?, ?)",
                (session_id, algorithm, int(ts)),
            )

    def add_event(self, session_id: str, ts: int, item_id: int,
                  reward: int, score: float) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO events(session_id, ts, item_id, reward, score) "
                "VALUES (?, ?, ?, ?, ?)",
                (session_id, int(ts), int(item_id), int(reward), float(score)),
            )

    def session_events(self, session_id: str) -> List[Tuple]:
        cur = self._conn.execute(
            "SELECT ts, item_id, reward, score FROM events "
            "WHERE session_id=? ORDER BY id",
            (session_id,),
        )
        return cur.fetchall()

    def close(self) -> None:
        self._conn.close()
