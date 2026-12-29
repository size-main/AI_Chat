import asyncio
import sqlite3
import time
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    persona TEXT,
    updated_at REAL NOT NULL
);
"""

class SessionMemory:
    """按会话隔离的滑动窗口记忆，db_path 为 None 时退化为纯内存模式。"""

    def __init__(self, max_turns: int, max_message_chars: int, db_path: Path | None = None) -> None:
        if max_turns < 1:
            raise ValueError("max_turns 必须大于等于 1")
        self._max_turns = max_turns
        self._max_message_chars = max(1, max_message_chars)
        self._db_path = db_path
        self._conn: sqlite3.Connection | None = None
        self._history: dict[str, list[dict[str, str]]] = {}
        self._persona: dict[str, str] = {}
        self._loaded: set[str] = set()
        self._lock = asyncio.Lock()

    async def open(self) -> None:
        if self._db_path is None:
            return
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.executescript(_SCHEMA)
        conn.commit()
        self._conn = conn

    async def close(self) -> None:
        async with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    async def get_history(self, session_id: str) -> list[dict[str, str]]:
        async with self._lock:
            self._ensure_loaded(session_id)
            return [dict(item) for item in self._history.get(session_id, [])]

    async def append_message(self, session_id: str, role: str, content: str) -> None:
        if role not in ("user", "assistant"):
            raise ValueError("role 只能是 user 或 assistant")
        text = self._clip(content)
        if not text:
            return
        async with self._lock:
            self._ensure_loaded(session_id)
            items = self._history.setdefault(session_id, [])
            items.append({"role": role, "content": text})
            self._trim(items)
            if self._conn is not None:
                self._conn.execute(
                    "INSERT INTO messages(session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                    (session_id, role, text, time.time()),
                )
                # 数据库只保留窗口内的消息，避免文件无限增长
                self._conn.execute(
                    "DELETE FROM messages WHERE session_id = ? AND id NOT IN "
                    "(SELECT id FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT ?)",
                    (session_id, session_id, self._max_turns * 2),
                )
                self._conn.commit()

    async def clear(self, session_id: str) -> None:
        async with self._lock:
            self._loaded.add(session_id)
            self._history.pop(session_id, None)
            if self._conn is not None:
                self._conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
                self._conn.commit()

    async def get_persona(self, session_id: str) -> str | None:
        async with self._lock:
            self._ensure_loaded(session_id)
            return self._persona.get(session_id)

    async def set_persona(self, session_id: str, persona: str | None) -> None:
        async with self._lock:
            self._loaded.add(session_id)
            if persona is None:
                self._persona.pop(session_id, None)
                if self._conn is not None:
                    self._conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
                    self._conn.commit()
                return
            self._persona[session_id] = persona
            if self._conn is not None:
                self._conn.execute(
                    "INSERT INTO sessions(session_id, persona, updated_at) VALUES (?, ?, ?) "
                    "ON CONFLICT(session_id) DO UPDATE SET persona = excluded.persona, updated_at = excluded.updated_at",
                    (session_id, persona, time.time()),
                )
                self._conn.commit()

    async def history_length(self, session_id: str) -> int:
        async with self._lock:
            self._ensure_loaded(session_id)
            return len(self._history.get(session_id, []))

    def _ensure_loaded(self, session_id: str) -> None:
        if session_id in self._loaded:
            return
        self._loaded.add(session_id)
        if self._conn is None:
            return
        rows = self._conn.execute(
            "SELECT role, content FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT ?",
            (session_id, self._max_turns * 2),
        ).fetchall()
        items = [{"role": row["role"], "content": row["content"]} for row in reversed(rows)]
        self._trim(items)
        self._history[session_id] = items
        row = self._conn.execute("SELECT persona FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        if row is not None and row["persona"]:
            self._persona[session_id] = row["persona"]

    def _trim(self, items: list[dict[str, str]]) -> None:
        limit = self._max_turns * 2
        if len(items) > limit:
            del items[: len(items) - limit]
        # 窗口首条必须是 user，避免出现没有提问来源的孤立 assistant 回复
        while items and items[0]["role"] != "user":
            items.pop(0)

    def _clip(self, content: str) -> str:
        text = (content or "").strip()
        if len(text) > self._max_message_chars:
            text = text[: self._max_message_chars] + "…（已截断）"
        return text
