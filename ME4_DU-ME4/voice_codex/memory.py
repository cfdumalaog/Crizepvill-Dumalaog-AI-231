"""Small, privacy-aware memory primitives for the ME4 agent.

Short-term memory is bounded in process. Long-term memory is an optional
SQLite file owned by the configured runtime directory; it stores text and
metadata, never credentials, and exposes lexical retrieval for RAG prompts.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


_SECRET_PATTERNS = (
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+"),
    re.compile(r"(?i)\b(?:api[_ -]?key|token|password|secret)\s*[:=]\s*[^\s,;]+"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]+\b"),
)


def _redact(value: str) -> str:
    for pattern in _SECRET_PATTERNS:
        value = pattern.sub("[REDACTED]", value)
    return value


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True, slots=True)
class MemoryItem:
    id: int
    kind: str
    content: str
    source: str | None
    metadata: dict
    created_at: str


class ShortTermMemory:
    """Bounded conversation/context memory for the current process."""

    def __init__(self, *, max_items: int = 24) -> None:
        self.max_items = max(1, int(max_items))
        self._items: list[tuple[str, str]] = []
        self._lock = threading.RLock()

    def add(self, role: str, content: str) -> None:
        value = " ".join(str(content or "").split()).strip()
        if not value:
            return
        with self._lock:
            self._items.append((str(role or "user"), value[:4000]))
            del self._items[:-self.max_items]

    def recent(self, *, limit: int | None = None) -> list[dict[str, str]]:
        with self._lock:
            items = self._items[-(limit or self.max_items) :]
            return [{"role": role, "content": content} for role, content in items]

    def context(self, *, limit: int | None = None) -> str:
        return "\n".join(f"{item['role']}: {item['content']}" for item in self.recent(limit=limit))


class MemoryStore:
    """SQLite-backed text memory with deterministic lexical retrieval."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source TEXT,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=5.0, check_same_thread=False)

    def remember(
        self,
        content: str,
        *,
        kind: str = "experience",
        source: str | None = None,
        metadata: dict | None = None,
    ) -> int:
        value = _redact(str(content or "").strip())
        if not value:
            raise ValueError("memory content must not be empty")
        if len(value) > 20_000:
            raise ValueError("memory content is too large")
        safe_kind = re.sub(r"[^a-z0-9_-]", "_", str(kind or "experience").lower())[:64] or "experience"
        with self._lock, self._connect() as db:
            cursor = db.execute(
                "INSERT INTO memories(kind, content, source, metadata, created_at) VALUES (?, ?, ?, ?, ?)",
                (safe_kind, value, source, json.dumps(metadata or {}, ensure_ascii=False), _now()),
            )
            return int(cursor.lastrowid)

    def search(self, query: str, *, limit: int = 6) -> list[MemoryItem]:
        terms = {token.lower() for token in re.findall(r"[A-Za-z0-9_/-]{2,}", str(query or ""))}
        if not terms:
            return []
        with self._lock, self._connect() as db:
            rows = db.execute(
                "SELECT id, kind, content, source, metadata, created_at FROM memories ORDER BY id DESC LIMIT 2000"
            ).fetchall()
        ranked: list[tuple[int, MemoryItem]] = []
        for row in rows:
            item = MemoryItem(
                id=int(row[0]),
                kind=str(row[1]),
                content=str(row[2]),
                source=row[3],
                metadata=json.loads(row[4] or "{}"),
                created_at=str(row[5]),
            )
            score = sum(item.content.lower().count(term) for term in terms)
            if score:
                ranked.append((score, item))
        ranked.sort(key=lambda pair: (-pair[0], -pair[1].id))
        return [item for _, item in ranked[: max(0, min(int(limit), 20))]]

    def recent(self, *, limit: int = 20) -> list[MemoryItem]:
        with self._lock, self._connect() as db:
            rows = db.execute(
                "SELECT id, kind, content, source, metadata, created_at FROM memories ORDER BY id DESC LIMIT ?",
                (max(0, min(int(limit), 100)),),
            ).fetchall()
        return [
            MemoryItem(
                id=int(row[0]),
                kind=str(row[1]),
                content=str(row[2]),
                source=row[3],
                metadata=json.loads(row[4] or "{}"),
                created_at=str(row[5]),
            )
            for row in rows
        ]

    def query_readonly(self, sql: str, params: tuple = ()) -> dict:
        """Run a deliberately narrow SELECT-only SQL perception tool."""

        statement = " ".join(str(sql or "").split())
        if not re.match(r"(?is)^select\b", statement) or ";" in statement:
            raise ValueError("memory_sql_allows_one_select_only")
        if re.search(r"(?is)\b(?:pragma|attach|detach|load_extension)\b", statement):
            raise ValueError("memory_sql_statement_not_allowed")
        with self._lock, self._connect() as db:
            cursor = db.execute(statement, tuple(params))
            columns = [item[0] for item in cursor.description or ()]
            rows = [dict(zip(columns, row)) for row in cursor.fetchmany(100)]
        return {"columns": columns, "rows": rows, "bounded": True}

