import threading
import time

from voice_codex.multi_agent import MultiAgentCoordinator


class ConcurrentAgent:
    def __init__(self) -> None:
        self.started = 0
        self.peak = 0
        self._active = 0
        self._lock = threading.Lock()

    def run_parallel(self, prompt: str, *, read_only: bool = False) -> str:
        assert read_only is True
        with self._lock:
            self.started += 1
            self._active += 1
            self.peak = max(self.peak, self._active)
        time.sleep(0.03)
        with self._lock:
            self._active -= 1
        return prompt.split("\nUser request:")[-1].strip()

    def run(self, prompt: str) -> str:
        return "synthesized specialist evidence"


def test_independent_prompts_overlap() -> None:
    agent = ConcurrentAgent()
    result = MultiAgentCoordinator(agent, max_workers=3).run_many(["one", "two", "three"])
    assert result == {"0": "one", "1": "two", "2": "three"}
    assert agent.started == 3
    assert agent.peak >= 2


def test_specialist_team_reports_roles_and_partial_errors() -> None:
    agent = ConcurrentAgent()
    result = MultiAgentCoordinator(agent, max_workers=3).run_team(
        "review this",
        role_names=["planner", "researcher", "reflection"],
    )
    assert set(result.responses) == {"planner", "researcher", "reflection"}
    assert result.errors == {}
    assert result.synthesis == "synthesized specialist evidence"

