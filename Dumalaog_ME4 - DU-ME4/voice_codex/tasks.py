from __future__ import annotations

import threading
import uuid
import re
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .codex_bridge import TextAgent
from .github_pages import GitHubPagesPublisher
from .market import get_stock_quote, quote_response
from .memory import MemoryStore
from .multi_agent import MultiAgentCoordinator
from .persona import sanitize_user_response
from .rag import WorkspaceRetriever, build_rag_prompt
from .reflection import reflect_on_outcome
from .web_search import WebSearch, format_search_response


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _looks_like_rag(prompt: str) -> bool:
    lowered = prompt.lower()
    return any(
        term in lowered
        for term in (
            "rag",
            "retriev",
            "benchmark",
            "research",
            "journal",
            "compare sources",
            "cite",
            "document set",
        )
    ) or bool(re.search(r"\b(?:documents?|docs?|reference\s+files?|zip)\b", lowered))


def _looks_like_web_search(prompt: str) -> bool:
    lowered = prompt.lower()
    return any(
        term in lowered
        for term in (
            "search the web",
            "search online",
            "web search",
            "look it up",
            "look this up",
            "browse the web",
            "latest news",
            "internet search",
            "online sources",
        )
    )


def _web_query(prompt: str) -> str:
    value = re.sub(
        r"\b(?:please\s+)?(?:search the web|search online|web search|look(?: it)? up|browse the web)(?:\s+for)?\b",
        " ",
        prompt,
        flags=re.I,
    )
    return re.sub(r"\s+", " ", value).strip(" :,-") or prompt.strip()


def _looks_like_team(prompt: str) -> bool:
    lowered = prompt.lower()
    return any(term in lowered for term in ("multi-agent", "multi agent", "agent team", "team of agents", "parallel agents"))


def _looks_like_github_publish(prompt: str) -> bool:
    lowered = prompt.lower()
    return (
        "github pages" in lowered
        or ("publish" in lowered and "github" in lowered)
        or ("deploy" in lowered and "pages" in lowered and "repository" in lowered)
    )


def _github_target(prompt: str) -> tuple[str, str] | None:
    match = re.search(r"\b([A-Za-z0-9_.-]{1,100})/([A-Za-z0-9_.-]{1,100})\b", prompt)
    return None if match is None else (match.group(1), match.group(2))


def _looks_long(prompt: str) -> bool:
    return len(prompt) >= 420 or _looks_like_rag(prompt)


def _looks_like_progress_check(prompt: str) -> bool:
    normalized = re.sub(r"[^a-z ]", " ", prompt.lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized in {
        "any update",
        "any updates",
        "progress update",
        "status update",
        "what is the progress",
        "whats the progress",
        "how is it going",
        "how are things going",
    }


def _looks_like_health_check(prompt: str) -> bool:
    normalized = re.sub(r"[^a-z ]", " ", prompt.lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return (
        "health check" in normalized
        or "health status" in normalized
        or normalized in {"check health", "check the health", "are you online", "are you up"}
    )


def _market_symbol(prompt: str) -> str | None:
    """Return the company query for a live public-market lookup."""

    lowered = prompt.lower()
    # Product unit prices in a supplied inventory workbook are local-RAG
    # facts, not public-market requests. Keep the structured quote branch
    # reserved for explicit stock/share/quote questions.
    if any(term in lowered for term in ("inventory", "workbook", "sku", "unit price", "supplier")):
        return None
    if not any(term in lowered for term in ("stock", "share", "quote", "ticker", "price")):
        return None
    match = re.search(r"\b(?:pse|ps)\s*[: ]\s*([a-z][a-z0-9.]{1,9})\b", lowered)
    if match:
        return f"PSE:{match.group(1).upper()}"
    subject = re.search(r"\b(?:price|quote|ticker)\s+(?:of|for)\s+(.+)$", lowered)
    if subject is None:
        subject = re.search(r"\b(?:stock|share)\s+price\s+(?:of|for)\s+(.+)$", lowered)
    if subject is None:
        return None
    value = subject.group(1)
    value = re.sub(r"\b(?:stock|share|price|quote|ticker)\b", " ", value)
    value = re.sub(r"\b(?:today|now|recent|latest|current|live)\b", " ", value)
    value = re.sub(r"\s+", " ", value).strip(" ?.!,:;")
    return value or None


@dataclass(slots=True)
class TaskRecord:
    id: str
    prompt: str
    input_mode: str
    lane: str
    rag: bool
    market_symbol: str | None = None
    market_data: dict[str, Any] | None = None
    web_data: dict[str, Any] | None = None
    github_data: dict[str, Any] | None = None
    team_data: dict[str, Any] | None = None
    reflection: dict[str, Any] | None = None
    sources: list[dict[str, str]] = field(default_factory=list)
    team: bool = False
    status: str = "queued"
    stage: str = "queue"
    response: str | None = None
    error: str | None = None
    evidence_count: int = 0
    created_at: str = field(default_factory=_now)
    started_at: str | None = None
    finished_at: str | None = None
    elapsed_ms: int | None = None
    updated_at: str = field(default_factory=_now)
    events: list[dict[str, str]] = field(default_factory=list)
    future: Future[None] | None = field(default=None, repr=False)


class CodexTaskManager:
    """Concurrent UI task lanes backed by the DU-ME 4 agent runtime."""

    def __init__(
        self,
        agent: TextAgent,
        *,
        repo_root,
        max_workers: int = 4,
        retriever: WorkspaceRetriever | None = None,
        web_search: WebSearch | None = None,
        publisher: GitHubPagesPublisher | None = None,
        memory: MemoryStore | None = None,
        team: MultiAgentCoordinator | None = None,
    ) -> None:
        self.agent = agent
        self.repo_root = Path(repo_root).resolve()
        self.retriever = retriever or WorkspaceRetriever(repo_root)
        self.web_search = web_search or WebSearch()
        self.publisher = publisher or GitHubPagesPublisher()
        self.memory = memory
        self.team = team or MultiAgentCoordinator(agent, max_workers=min(max_workers, 4))
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="dume4-work")
        self._lock = threading.RLock()
        # This gate is deliberately non-blocking at dispatch time.  The first
        # ordinary conversation turn keeps the primary context; a later turn
        # never waits behind it and is routed to an isolated session instead.
        self._primary_gate = threading.Lock()
        self._tasks: dict[str, TaskRecord] = {}

    def submit(
        self,
        prompt: str,
        *,
        input_mode: str = "text",
        background: bool | None = None,
        rag: bool | None = None,
        team: bool | None = None,
    ) -> dict[str, Any]:
        value = prompt.strip()
        if not value:
            raise ValueError("text input must not be empty")
        rag_enabled = _looks_like_rag(value) if rag is None else bool(rag)
        background_lane = _looks_long(value) if background is None else bool(background)
        market_symbol = _market_symbol(value)
        team_enabled = _looks_like_team(value) if team is None else bool(team)
        record = TaskRecord(
            id=f"task-{uuid.uuid4().hex[:12]}",
            prompt=value,
            input_mode=input_mode,
            lane="background" if background_lane else "foreground",
            rag=rag_enabled,
            market_symbol=market_symbol,
            team=team_enabled,
        )
        with self._lock:
            self._tasks[record.id] = record
            self._event(
                record,
                "queued",
                "PROMPT ACCEPTED",
                f"{record.lane} lane · {('market lookup' if market_symbol else ('automatic retrieval on' if rag_enabled else 'automatic retrieval not needed'))}",
            )
            record.future = self._executor.submit(self._execute, record.id)
            return self._snapshot(record)

    def get(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            record = self._tasks.get(task_id)
            return None if record is None else self._snapshot(record)

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            records = sorted(self._tasks.values(), key=lambda item: item.created_at)
            return [self._snapshot(record) for record in records]

    def reset(self) -> None:
        with self._lock:
            for record in self._tasks.values():
                if record.status == "queued" and record.future is not None and record.future.cancel():
                    self._event(record, "cancelled", "TASK CANCELLED", "Removed by New chat")
            self._tasks.clear()

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _execute(self, task_id: str) -> None:
        with self._lock:
            record = self._tasks.get(task_id)
            if record is None:
                return
            self._event(
                record,
                "running",
                "RETRIEVAL PLAN" if record.rag else "DU-ME 4 WORK",
                "Preparing an independent DU-ME 4 turn",
            )
        try:
            if record.market_symbol:
                with self._lock:
                    self._event(record, "running", "MARKET LOOKUP", f"Fetching a structured quote for {record.market_symbol}")
                quote = get_stock_quote(record.market_symbol)
                with self._lock:
                    record.market_data = quote
                    if quote.get("ok"):
                        record.response = quote_response(quote)
                        self._event(record, "completed", "MARKET QUOTE", f"{quote['price']:.2f} {quote.get('currency', 'PHP')} · source verified")
                    else:
                        record.response = quote_response(quote)
                        self._event(record, "completed", "MARKET QUOTE UNAVAILABLE", quote.get("error", "Quote unavailable"))
                return
            if _looks_like_web_search(record.prompt):
                with self._lock:
                    self._event(record, "running", "WEB SEARCH", "Querying public web results without credentials")
                payload = self.web_search.search(_web_query(record.prompt))
                with self._lock:
                    record.web_data = payload
                    record.sources = [
                        {"title": str(item.get("title", "")), "url": str(item.get("url", ""))}
                        for item in payload.get("results", [])
                        if item.get("url")
                    ]
                    record.response = sanitize_user_response(format_search_response(payload))
                    self._event(record, "completed", "WEB RESULTS", f"{len(record.sources)} source links returned")
                self._remember(record, record.response)
                self._reflect(record)
                return
            if _looks_like_github_publish(record.prompt):
                with self._lock:
                    self._event(record, "running", "GITHUB PAGES PLAN", "Preparing a credential-safe publication plan")
                target = _github_target(record.prompt)
                if target is None:
                    response = "Please specify the GitHub repository as `owner/repository`; publishing remains disabled until then."
                    data = {"ok": False, "status": "repository_required", "error": "github_repository_required"}
                else:
                    owner, repository = target
                    confirm = bool(re.search(r"\b(confirm|confirmed|authorized|go ahead|publish it|yes)\b", record.prompt, re.I))
                    site_root = self.repo_root / "agent_workspace"
                    data = self.publisher.publish(site_root, owner, repository, confirm=confirm)
                    response = self._github_response(data)
                with self._lock:
                    record.github_data = data
                    record.response = sanitize_user_response(response)
                    if data.get("pages_url"):
                        record.sources = [{"title": "Published GitHub Pages site", "url": data["pages_url"]}]
                    self._event(record, "completed", "GITHUB PAGES RESULT", data.get("status", data.get("error", "plan ready")))
                self._remember(record, record.response)
                self._reflect(record)
                return
            quick = self._quick_response(record.prompt)
            if quick is not None:
                with self._lock:
                    record.response = quick
                    self._event(record, "completed", "QUICK RESPONSE", "Greeting handled without blocking on a long turn")
                return
            if _looks_like_progress_check(record.prompt):
                with self._lock:
                    active = [
                        item
                        for item in self._tasks.values()
                        if item.id != record.id and item.status in {"queued", "running"}
                    ]
                    if active:
                        current = active[0]
                        record.response = (
                            f"The active {current.lane} task is still running at {current.stage}. "
                            "I can continue handling another prompt while it finishes."
                        )
                    else:
                        record.response = "There are no other active tasks. I am ready for the next prompt."
                    self._event(record, "completed", "STATUS UPDATE", "Reported active task state without waiting on the model")
                return
            if record.team:
                with self._lock:
                    self._event(record, "running", "SPECIALIST TEAM", "Running planner, research, action, memory, and reflection lanes concurrently")
                team_result = self.team.run_team(record.prompt)
                with self._lock:
                    record.team_data = team_result.as_dict()
                    for role in team_result.responses:
                        self._event(record, "running", f"{role.upper()} SPECIALIST", "Specialist report received")
                    response = team_result.synthesis or "\n\n".join(
                        f"**{role.title()}**\n{text}" for role, text in team_result.responses.items()
                    )
                    if team_result.errors:
                        response += "\n\nSpecialist errors: " + "; ".join(team_result.errors.values())
                    record.response = sanitize_user_response(response)
                    self._event(record, "completed", "TEAM SYNTHESIS", "Independent specialist reports were combined")
                self._remember(record, record.response)
                self._reflect(record)
                return
            prompt = record.prompt
            if record.rag:
                with self._lock:
                    self._event(record, "running", "RETRIEVAL CONTEXT", "Collecting bounded workspace evidence")
                prompt, evidence_count = build_rag_prompt(record.prompt, self.retriever)
                # RAG answers must stay grounded in the supplied workspace
                # corpus. Lexical long-term memory can match a common word
                # from an unrelated earlier task and contaminate a summary.
                # Conversation continuity remains in the agent thread; memory
                # is deliberately not injected into document-grounded turns.
                with self._lock:
                    record.evidence_count = evidence_count
                    self._event(
                        record,
                        "running",
                        "DU-ME 4 SYNTHESIS",
                        f"DU-ME 4 tools remain authoritative · {evidence_count} local snippets",
                    )
            primary_claimed = False
            if record.lane == "background":
                runner = getattr(self.agent, "run_parallel", None)
                if not callable(runner):
                    runner = getattr(self.agent, "run_isolated", None)
                if not callable(runner):
                    raise RuntimeError("DU-ME 4 does not expose isolated background turns")
            elif self._primary_gate.acquire(blocking=False):
                primary_claimed = True
                runner = self.agent.run
            else:
                runner = getattr(self.agent, "run_parallel", None)
                if not callable(runner):
                    runner = getattr(self.agent, "run_isolated", None)
                if not callable(runner):
                    raise RuntimeError("DU-ME 4 does not expose isolated concurrent turns")
                with self._lock:
                    self._event(
                        record,
                        "running",
                        "CONCURRENT SESSION",
                        "Primary conversation is busy; continuing in an isolated session",
                    )
            try:
                response = runner(prompt) if primary_claimed else runner(prompt, read_only=record.rag)
            finally:
                if primary_claimed:
                    self._primary_gate.release()
            with self._lock:
                record.response = sanitize_user_response(response)
                self._event(record, "completed", "PROMPT COMPLETE", "Response ready")
            self._remember(record, record.response)
            self._reflect(record)
        except Exception as exc:  # UI receives a safe, bounded failure string.
            with self._lock:
                record.error = sanitize_user_response(str(exc))[:500]
                self._event(record, "failed", "PROMPT FAILED", record.error)
                record.reflection = reflect_on_outcome(record.prompt, None, error=record.error).as_dict()

    def _event(self, record: TaskRecord, status: str, title: str, detail: str) -> None:
        if status == "running" and record.started_at is None:
            record.started_at = _now()
        if status in {"completed", "failed", "cancelled"}:
            record.finished_at = _now()
            if record.started_at is not None:
                started = datetime.fromisoformat(record.started_at)
                finished = datetime.fromisoformat(record.finished_at)
                record.elapsed_ms = max(0, round((finished - started).total_seconds() * 1000))
        record.status = status
        record.stage = title.lower().replace(" ", "-")
        record.updated_at = _now()
        record.events.append(
            {"at": record.updated_at, "status": status, "title": title, "detail": detail}
        )

    def _remember(self, record: TaskRecord, response: str | None) -> None:
        if self.memory is None or not response:
            return
        try:
            self.memory.remember(record.prompt, kind="user_request")
            self.memory.remember(response, kind="outcome")
        except (OSError, ValueError):
            # Memory is an enhancement, never a reason to fail the task.
            return

    def _memory_context(self, prompt: str) -> str:
        if self.memory is None:
            return ""
        return "\n".join(
            f"[{item.kind}] {item.content[:2000]}"
            for item in self.memory.search(prompt, limit=4)
        )

    def _reflect(self, record: TaskRecord) -> None:
        reflection = reflect_on_outcome(record.prompt, record.response, error=record.error)
        with self._lock:
            record.reflection = reflection.as_dict()
            self._event(
                record,
                "running" if reflection.needs_revision else "completed",
                "SELF-CHECK",
                "; ".join(reflection.findings),
            )

    @staticmethod
    def _github_response(data: dict[str, Any]) -> str:
        if data.get("status") == "published":
            return f"GitHub Pages was published at {data.get('pages_url', 'the returned Pages URL')}."
        if data.get("status") == "confirmation_required":
            plan = data.get("plan", {})
            return (
                f"I prepared a GitHub Pages plan for `{plan.get('owner')}/{plan.get('repository')}` "
                f"with {len(plan.get('files', []))} publishable files. Explicit confirmation is required before publishing."
            )
        return f"GitHub Pages publication is blocked: {data.get('error', 'provider unavailable')}."

    @staticmethod
    def _quick_response(prompt: str) -> str | None:
        """Keep trivial conversational turns responsive during background work."""

        normalized = re.sub(r"[^a-z ]", " ", prompt.lower())
        normalized = re.sub(r"\s+", " ", normalized).strip()
        if _looks_like_health_check(prompt):
            return (
                "DU-ME 4 is online and responding through this live web service; "
                "the earlier `127.0.0.1:8130` refusal was a local-host check, not this Pi endpoint."
            )
        if normalized in {"hi", "hello", "hey", "good morning", "good afternoon", "good evening"}:
            return "Hello. I am DU-ME 4. I am ready to help."
        if (
            len(normalized.split()) <= 8
            and normalized.startswith(("hi ", "hello ", "hey "))
            and any(word in normalized for word in ("how", "doing", "up"))
        ):
            return "Hello. I am DU-ME 4. I am ready to help."
        return None

    @staticmethod
    def _snapshot(record: TaskRecord) -> dict[str, Any]:
        return {
            "id": record.id,
            "prompt": record.prompt,
            "input_mode": record.input_mode,
            "lane": record.lane,
            "rag": record.rag,
            "market_symbol": record.market_symbol,
            "market": record.market_data,
            "web": record.web_data,
            "github": record.github_data,
            "team": record.team_data,
            "reflection": record.reflection,
            "sources": list(record.sources),
            "multi_agent": record.team,
            "status": record.status,
            "stage": record.stage,
            "response": record.response,
            "error": record.error,
            "evidence_count": record.evidence_count,
            "created_at": record.created_at,
            "started_at": record.started_at,
            "finished_at": record.finished_at,
            "elapsed_ms": record.elapsed_ms,
            "updated_at": record.updated_at,
            "events": list(record.events),
        }
