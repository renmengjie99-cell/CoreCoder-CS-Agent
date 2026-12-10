"""E1: 同一 session 串行 + 重复 message_id 幂等。

这是入口层的最小实现，不改 Agent 主循环：
- 同一 session_id 一把进程内锁，避免两条消息交错改 state；
- message_id 重复时直接返回上次回复，不重复调用 LLM/工具；
- 幂等表用 SQLite，跨进程重启也能查。
"""

from __future__ import annotations

import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path

_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()

DEFAULT_IDEMPOTENCY_DB = Path("data/cs/message_idempotency.db")


def get_session_lock(session_id: str) -> threading.Lock:
    sid = str(session_id or "default")
    with _LOCKS_GUARD:
        lock = _LOCKS.get(sid)
        if lock is None:
            lock = threading.Lock()
            _LOCKS[sid] = lock
        return lock


class MessageIdempotencyStore:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path or DEFAULT_IDEMPOTENCY_DB)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    session_id TEXT NOT NULL,
                    message_id TEXT NOT NULL,
                    reply TEXT NOT NULL,
                    run_id TEXT NOT NULL DEFAULT '',
                    created_ts REAL NOT NULL,
                    PRIMARY KEY (session_id, message_id)
                )
                """
            )

    @contextmanager
    def _db(self):
        conn = sqlite3.connect(self.path, timeout=10)
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def get(self, session_id: str, message_id: str) -> dict | None:
        with self._db() as conn:
            row = conn.execute(
                """
                SELECT reply, run_id, created_ts
                FROM messages
                WHERE session_id=? AND message_id=?
                """,
                (str(session_id), str(message_id)),
            ).fetchone()
        if row is None:
            return None
        return {"reply": row[0], "run_id": row[1], "created_ts": row[2]}

    def put(
        self,
        session_id: str,
        message_id: str,
        reply: str,
        run_id: str = "",
    ) -> None:
        with self._db() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO messages
                    (session_id, message_id, reply, run_id, created_ts)
                VALUES (?, ?, ?, ?, ?)
                """,
                (str(session_id), str(message_id), str(reply), str(run_id), time.time()),
            )

    def count(self) -> int:
        with self._db() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0])
