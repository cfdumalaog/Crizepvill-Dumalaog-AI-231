"""Concurrent specialist-agent orchestration for ME4."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any


DEFAULT_ROLES = {
    "planner": "Break the request into safe, verifiable subtasks and acceptance checks.",
    "researcher": "Find relevant evidence using the available read-only retrieval and web tools.",
    "action": "Propose or execute the requested bounded action and report observable outcomes.",
    "memory": "Identify useful short- or long-term memory items and cite their sources.",
    "reflection": "Critically check the evidence and outcome for errors, omissions, or unsafe assumptions.",
    "error_handler": "Anticipate failures and provide a bounded recovery path without hiding the error.",
}


@dataclass(frozen=True, slots=True)
class AgentTeamResult:
    prompt: str
    responses: dict[str, str]
    errors: dict[str, str]
    synthesis: str | None
    elapsed_ms: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "responses": dict(self.responses),
            "errors": dict(self.errors),
            "synthesis": self.synthesis,
            "elapsed_ms": self.elapsed_ms,
        }


class MultiAgentCoordinator:
    """Run independent specialist prompts concurrently, then optionally synthesize."""

    def __init__(self, agent: object, *, max_workers: int = 4, roles: dict[str, str] | None = None) -> None:
        self.agent = agent
        self.max_workers = max(1, int(max_workers))
        self.roles = dict(roles or DEFAULT_ROLES)

    def run_many(self, prompts: list[str]) -> dict[str, str]:
        """Run unrelated prompts concurrently and preserve one result per prompt."""

        if not prompts:
            return {}
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(prompts)), thread_name_prefix="dume4-agent") as pool:
            futures = {pool.submit(self._run_one, prompt): str(index) for index, prompt in enumerate(prompts)}
            results: dict[str, str] = {}
            for future in as_completed(futures):
                results[futures[future]] = future.result()
        return dict(sorted(results.items(), key=lambda pair: int(pair[0])))

    def run_team(
        self,
        prompt: str,
        *,
        role_names: list[str] | None = None,
        synthesize: bool = True,
    ) -> AgentTeamResult:
        value = str(prompt or "").strip()
        if not value:
            raise ValueError("multi-agent prompt must not be empty")
        names = role_names or list(self.roles)
        names = [name for name in names if name in self.roles]
        if not names:
            raise ValueError("multi-agent request must select at least one known role")
        started = time.monotonic()
        responses: dict[str, str] = {}
        errors: dict[str, str] = {}
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(names)), thread_name_prefix="dume4-team") as pool:
            futures = {
                pool.submit(self._run_one, self._role_prompt(name, value)): name for name in names
            }
            for future in as_completed(futures):
                name = futures[future]
                try:
                    responses[name] = future.result()
                except Exception as exc:  # retain one specialist failure, do not hide it
                    errors[name] = type(exc).__name__ + ": " + str(exc)[:300]
        synthesis = None
        if synthesize and responses:
            synthesis = self._synthesize(value, responses, errors)
        return AgentTeamResult(
            prompt=value,
            responses=dict(sorted(responses.items())),
            errors=dict(sorted(errors.items())),
            synthesis=synthesis,
            elapsed_ms=max(0, round((time.monotonic() - started) * 1000)),
        )

    def _run_one(self, prompt: str) -> str:
        runner = getattr(self.agent, "run_parallel", None)
        if not callable(runner):
            runner = getattr(self.agent, "run_isolated", None)
        if callable(runner):
            return str(runner(prompt, read_only=True))
        run = getattr(self.agent, "run", None)
        if not callable(run):
            raise RuntimeError("agent has no supported run method")
        return str(run(prompt))

    def _synthesize(self, prompt: str, responses: dict[str, str], errors: dict[str, str]) -> str | None:
        run = getattr(self.agent, "run", None)
        if not callable(run):
            return None
        evidence = "\n\n".join(f"[{name}] {value[:6000]}" for name, value in sorted(responses.items()))
        failures = "; ".join(f"{name}: {value}" for name, value in sorted(errors.items()))
        suffix = f"\nSpecialist failures: {failures}" if failures else ""
        return str(
            run(
                "Synthesize the specialist reports into one answer. Do not reveal hidden chain-of-thought; "
                "report evidence, uncertainty, and next actions clearly.\n"
                f"User request: {prompt}\nReports:\n{evidence}{suffix}"
            )
        ).strip()

    def _role_prompt(self, role: str, prompt: str) -> str:
        return (
            f"You are the DU-ME 4 {role} specialist. {self.roles[role]} "
            "Return only observable findings, proposed actions, and concise reasoning summaries; "
            "never expose private credentials or hidden chain-of-thought.\nUser request: " + prompt
        )

