import time
from pathlib import Path

from voice_codex.tasks import CodexTaskManager


def wait_for(manager: CodexTaskManager, task_id: str, status: str) -> dict:
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        task = manager.get(task_id)
        if task and task["status"] == status:
            return task
        time.sleep(0.01)
    raise AssertionError(f"task {task_id} did not reach {status}")


class FakeSearch:
    def search(self, query: str, *, limit: int = 5):
        return {
            "ok": True,
            "query": query,
            "retrieved_at": "now",
            "results": [{"title": "Evidence", "url": "https://example.com/evidence", "snippet": "A source."}],
        }


class UnexpectedAgent:
    def run(self, prompt: str) -> str:
        raise AssertionError(f"provider should not be called for tool route: {prompt}")


def test_web_search_task_returns_cited_sources(tmp_path: Path) -> None:
    manager = CodexTaskManager(UnexpectedAgent(), repo_root=tmp_path, web_search=FakeSearch())
    try:
        task = manager.submit("Search the web for full duplex agent evidence")
        result = wait_for(manager, task["id"], "completed")
        assert result["web"]["results"][0]["url"] == "https://example.com/evidence"
        assert result["sources"][0]["title"] == "Evidence"
        assert "https://example.com/evidence" in result["response"]
        assert result["reflection"]["ok"] is True
    finally:
        manager.shutdown()

