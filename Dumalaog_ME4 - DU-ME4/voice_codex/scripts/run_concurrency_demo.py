"""Offline proof of the Jarvis long-task / short-follow-up interaction."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from voice_codex.tasks import CodexTaskManager


class DemoAgent:
    def __init__(self) -> None:
        self.long_started = threading.Event()
        self.release_long = threading.Event()
        self.completed: list[str] = []

    def run(self, prompt: str) -> str:
        self.completed.append("short")
        return "Short prompt completed while the long task remained active."

    def run_isolated(self, prompt: str, *, read_only: bool = False) -> str:
        self.long_started.set()
        self.release_long.wait(timeout=5)
        self.completed.append("long")
        return f"Long RAG prompt completed in read-only={read_only} mode."


def wait_for(manager: CodexTaskManager, task_id: str, status: str) -> dict:
    deadline = time.monotonic() + 6
    while time.monotonic() < deadline:
        task = manager.get(task_id)
        if task is not None and task["status"] == status:
            return task
        time.sleep(0.02)
    raise RuntimeError(f"task {task_id} did not reach {status}")


def main() -> int:
    agent = DemoAgent()
    # Keep the offline proof fast; the live UI passes the full Codex checkout
    # root through VoiceConfig for real workspace retrieval.
    manager = CodexTaskManager(agent, repo_root=Path(__file__).resolve().parent, max_workers=2)
    try:
        long_task = manager.submit(
            "Run a long RAG benchmark review across the workspace, retrieve evidence, compare sources, and cite the relevant paths.",
            rag=True,
        )
        if not agent.long_started.wait(timeout=3):
            raise RuntimeError("long task did not enter its isolated Codex lane")
        short_task = manager.submit("Give me one short health check.", background=False, rag=False)
        short_done = wait_for(manager, short_task["id"], "completed")
        long_still_active = manager.get(long_task["id"])
        print(f"long:  {long_task['id']} lane={long_task['lane']} rag={long_task['rag']}")
        print(f"short: {short_done['id']} status={short_done['status']} response={short_done['response']}")
        print(f"long status when short completed: {long_still_active['status']}")
        print(f"completion order: {agent.completed}")
        if agent.completed != ["short"] or long_still_active["status"] != "running":
            raise AssertionError("short prompt did not complete independently")
        agent.release_long.set()
        long_done = wait_for(manager, long_task["id"], "completed")
        print(f"long final: {long_done['response']}")
        print(f"completion order after release: {agent.completed}")
        return 0
    finally:
        agent.release_long.set()
        manager.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
