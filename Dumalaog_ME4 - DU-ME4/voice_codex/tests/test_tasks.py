import threading
import time
from pathlib import Path

from voice_codex.tasks import CodexTaskManager, _web_query


class SlowAgent:
    def __init__(self) -> None:
        self.long_started = threading.Event()
        self.release_long = threading.Event()
        self.completed: list[str] = []
        self.read_only_flags: list[bool] = []

    def run(self, prompt: str) -> str:
        self.completed.append("simple")
        return "simple response"

    def run_isolated(self, prompt: str, *, read_only: bool = False) -> str:
        self.read_only_flags.append(read_only)
        self.long_started.set()
        self.release_long.wait(timeout=3)
        self.completed.append("long")
        return "long response"


def wait_for(manager: CodexTaskManager, task_id: str, status: str) -> dict:
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        snapshot = manager.get(task_id)
        if snapshot is not None and snapshot["status"] == status:
            return snapshot
        time.sleep(0.01)
    raise AssertionError(f"task {task_id} did not reach {status}")


def test_long_rag_task_does_not_block_follow_up_prompt(tmp_path: Path) -> None:
    (tmp_path / "architecture.md").write_text("Codex retrieval architecture", encoding="utf-8")
    agent = SlowAgent()
    manager = CodexTaskManager(agent, repo_root=tmp_path, max_workers=2)
    try:
        long_task = manager.submit(
            "Run a long RAG research benchmark over the repository and cite the sources.",
            rag=True,
        )
        assert long_task["lane"] == "background"
        assert agent.long_started.wait(timeout=2)

        simple_task = manager.submit("Reply with one short status update.", background=False, rag=False)
        simple_done = wait_for(manager, simple_task["id"], "completed")

        assert simple_done["response"] == "simple response"
        assert agent.completed == ["simple"]
        assert manager.get(long_task["id"])["status"] == "running"
        assert any("RETRIEVAL CONTEXT" == event["title"] for event in manager.get(long_task["id"])["events"])

        agent.release_long.set()
        long_done = wait_for(manager, long_task["id"], "completed")
        assert long_done["response"] == "long response"
        assert agent.completed == ["simple", "long"]
        assert agent.read_only_flags == [True]
    finally:
        agent.release_long.set()
        manager.shutdown()


def test_follow_up_prompt_uses_isolated_session_when_primary_is_busy(tmp_path: Path) -> None:
    class BlockingPrimaryAgent:
        def __init__(self) -> None:
            self.primary_started = threading.Event()
            self.release_primary = threading.Event()
            self.parallel_started = threading.Event()

        def run(self, prompt: str) -> str:
            self.primary_started.set()
            self.release_primary.wait(timeout=3)
            return "long response"

        def run_parallel(self, prompt: str, *, read_only: bool = False) -> str:
            self.parallel_started.set()
            return "short response"

    agent = BlockingPrimaryAgent()
    manager = CodexTaskManager(agent, repo_root=tmp_path, max_workers=2)
    try:
        long_task = manager.submit("Work through this long foreground request.", background=False, rag=False)
        assert agent.primary_started.wait(timeout=2)

        short_task = manager.submit("Give me the short follow-up.", background=False, rag=False)
        short_done = wait_for(manager, short_task["id"], "completed")

        assert agent.parallel_started.is_set()
        assert short_done["response"] == "short response"
        assert any(event["title"] == "CONCURRENT SESSION" for event in short_done["events"])
        assert manager.get(long_task["id"])["status"] == "running"
    finally:
        agent.release_primary.set()
        wait_for(manager, long_task["id"], "completed")
        manager.shutdown()


def test_progress_update_is_immediate_during_active_work(tmp_path: Path) -> None:
    class BlockingAgent:
        def __init__(self) -> None:
            self.started = threading.Event()
            self.release = threading.Event()

        def run(self, prompt: str) -> str:
            self.started.set()
            self.release.wait(timeout=3)
            return "long response"

    agent = BlockingAgent()
    manager = CodexTaskManager(agent, repo_root=tmp_path, max_workers=2)
    try:
        long_task = manager.submit("Long foreground task", background=False, rag=False)
        assert agent.started.wait(timeout=2)
        update = manager.submit("any update", background=False, rag=True)
        done = wait_for(manager, update["id"], "completed")
        assert "still running" in done["response"]
        assert done["events"][-1]["title"] == "STATUS UPDATE"
    finally:
        agent.release.set()
        wait_for(manager, long_task["id"], "completed")
        manager.shutdown()


def test_rag_auto_detection_marks_research_as_background(tmp_path: Path) -> None:
    class FastAgent:
        def run_isolated(self, prompt: str, *, read_only: bool = False) -> str:
            assert read_only is True
            assert "RAG mode is enabled" in prompt
            return "retrieved"

        def run(self, prompt: str) -> str:
            raise AssertionError("RAG task should use isolated Codex thread")

    manager = CodexTaskManager(FastAgent(), repo_root=tmp_path)
    try:
        task = manager.submit("Research the journal benchmark sources and cite them.")
        done = wait_for(manager, task["id"], "completed")
        assert done["rag"] is True
        assert done["lane"] == "background"
        assert done["response"] == "retrieved"
    finally:
        manager.shutdown()


def test_archive_summary_is_background_and_read_only(tmp_path: Path) -> None:
    class FastAgent:
        def run_isolated(self, prompt: str, *, read_only: bool = False) -> str:
            assert read_only is True
            assert "RAG mode is enabled" in prompt
            return "archive summary"

        def run(self, prompt: str) -> str:
            raise AssertionError("archive summaries should use an isolated thread")

    manager = CodexTaskManager(FastAgent(), repo_root=tmp_path)
    try:
        task = manager.submit("Summarize all the documents in the ME4zip file.", rag=True)
        done = wait_for(manager, task["id"], "completed")
        assert done["lane"] == "background"
        assert done["response"] == "archive summary"
    finally:
        manager.shutdown()


def test_rag_prompt_does_not_append_unrelated_long_term_memory(tmp_path: Path) -> None:
    class CaptureAgent:
        def __init__(self) -> None:
            self.prompt = ""

        def run_isolated(self, prompt: str, *, read_only: bool = False) -> str:
            self.prompt = prompt
            return "grounded response"

    from voice_codex.memory import MemoryStore

    memory = MemoryStore(tmp_path / "memory.sqlite3")
    memory.remember("An unrelated benchmark fact", kind="outcome")
    agent = CaptureAgent()
    manager = CodexTaskManager(agent, repo_root=tmp_path, memory=memory)
    try:
        task = manager.submit("Summarize all the documents in the ME4zip file.", rag=True)
        done = wait_for(manager, task["id"], "completed")
        assert done["response"] == "grounded response"
        assert "unrelated benchmark fact" not in agent.prompt
    finally:
        manager.shutdown()


def test_web_query_removes_search_for_prefix() -> None:
    assert _web_query("Search the web for official Python documentation") == "official Python documentation"


def test_health_check_is_deterministic_and_does_not_use_stale_workspace_evidence(tmp_path: Path) -> None:
    class UnexpectedAgent:
        def run(self, prompt: str) -> str:
            raise AssertionError("health checks should not call the model")

        def run_isolated(self, prompt: str, *, read_only: bool = False) -> str:
            raise AssertionError("health checks should not call the model")

    manager = CodexTaskManager(UnexpectedAgent(), repo_root=tmp_path)
    try:
        task = manager.submit("Give me a one-sentence health check.", rag=True)
        done = wait_for(manager, task["id"], "completed")
        assert done["response"] == (
            "DU-ME 4 is online and responding through this live web service; "
            "the earlier `127.0.0.1:8130` refusal was a local-host check, not this Pi endpoint."
        )
        assert done["evidence_count"] == 0
    finally:
        manager.shutdown()


def test_greeting_does_not_speak_pronunciation_metadata(tmp_path: Path) -> None:
    class UnexpectedAgent:
        def run(self, prompt: str) -> str:
            raise AssertionError("short greetings should use the fast response lane")

    manager = CodexTaskManager(UnexpectedAgent(), repo_root=tmp_path)
    try:
        task = manager.submit("hi how are you", background=False, rag=False)
        done = wait_for(manager, task["id"], "completed")
        assert done["response"] == "Hello. I am DU-ME 4. I am ready to help."
        assert "dum-em-eh-for" not in done["response"]
    finally:
        manager.shutdown()
