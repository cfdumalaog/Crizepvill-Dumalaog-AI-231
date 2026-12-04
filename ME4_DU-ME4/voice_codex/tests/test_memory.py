from pathlib import Path

from voice_codex.memory import MemoryStore, ShortTermMemory


def test_short_term_memory_is_bounded() -> None:
    memory = ShortTermMemory(max_items=2)
    memory.add("user", "one")
    memory.add("assistant", "two")
    memory.add("user", "three")
    assert memory.recent() == [
        {"role": "assistant", "content": "two"},
        {"role": "user", "content": "three"},
    ]


def test_long_term_memory_persists_and_retrieves(tmp_path: Path) -> None:
    path = tmp_path / "memory.sqlite3"
    store = MemoryStore(path)
    store.remember("The benchmark uses a full duplex voice path.", kind="knowledge", source="docs/bench.md")
    reopened = MemoryStore(path)
    hits = reopened.search("full duplex benchmark")
    assert hits and hits[0].kind == "knowledge"
    assert hits[0].source == "docs/bench.md"


def test_memory_redacts_common_credential_shapes(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory.sqlite3")
    store.remember("api_key=do-not-store Bearer abc123 ghp_exampletoken", kind="user_request")
    item = store.recent(limit=1)[0]
    assert "do-not-store" not in item.content
    assert "abc123" not in item.content
    assert "ghp_exampletoken" not in item.content
    assert "[REDACTED]" in item.content


def test_memory_sql_tool_is_select_only(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory.sqlite3")
    store.remember("RAG evidence", kind="knowledge")
    result = store.query_readonly("SELECT kind, content FROM memories WHERE kind = ?", ("knowledge",))
    assert result["bounded"] is True
    assert result["rows"][0]["kind"] == "knowledge"
    for statement in ("DELETE FROM memories", "SELECT 1; SELECT 2", "PRAGMA user_version"):
        try:
            store.query_readonly(statement)
        except ValueError:
            pass
        else:
            raise AssertionError("unsafe SQL was accepted")

