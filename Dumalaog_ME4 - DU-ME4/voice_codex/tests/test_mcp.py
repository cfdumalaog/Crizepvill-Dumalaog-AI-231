from pathlib import Path

from voice_codex.mcp_surface import McpSurface
from voice_codex.rag import WorkspaceRetriever


class FakeWebSearch:
    def search(self, query: str, *, limit: int = 5):
        return {"ok": True, "query": query, "retrieved_at": "now", "results": [{"title": "Source", "url": "https://example.com", "snippet": "Evidence"}]}


def test_mcp_discovers_resources_tools_and_prompts(tmp_path: Path) -> None:
    (tmp_path / "evidence.md").write_text("MCP evidence", encoding="utf-8")
    surface = McpSurface(repo_root=tmp_path, health=lambda: {"ok": True}, retriever=WorkspaceRetriever(tmp_path), web_search=FakeWebSearch())

    manifest = surface.manifest()
    assert {item["name"] for item in manifest["tools"]} >= {"web_search", "workspace_search", "memory_sql", "github_pages_publish"}
    assert {item["name"] for item in manifest["prompts"]} >= {"research", "reflect", "publish"}
    assert surface.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]
    result = surface.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "web_search", "arguments": {"query": "MCP"}}})
    assert result["result"]["result"]["results"][0]["url"] == "https://example.com"
    assert surface.handle({"jsonrpc": "2.0", "id": 3, "method": "prompts/get", "params": {"name": "research"}})["result"]["name"] == "research"


def test_mcp_rejects_unknown_operations(tmp_path: Path) -> None:
    surface = McpSurface(repo_root=tmp_path, health=lambda: {"ok": True}, retriever=WorkspaceRetriever(tmp_path))
    try:
        surface.handle({"jsonrpc": "2.0", "id": 1, "method": "unknown"})
    except ValueError as exc:
        assert "unknown_mcp" in str(exc)
    else:
        raise AssertionError("unknown MCP method was accepted")

