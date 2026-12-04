from __future__ import annotations

import sys
import threading
import uuid
from dataclasses import dataclass, field
from dataclasses import replace
from pathlib import Path
from typing import Protocol

from .config import VoiceConfig
from .persona import ME4_PERSONA_PROMPT, sanitize_user_response


class TextAgent(Protocol):
    def run(self, prompt: str) -> str:
        ...


@dataclass(slots=True)
class CodexSession:
    """Persistent ME4 app-server session used by both input modes."""

    config: VoiceConfig
    _codex: object | None = None
    _thread: object | None = None
    _sandbox: object | None = None
    _approval_mode: object | None = None
    _client_lock: threading.Lock = field(default_factory=threading.Lock)
    _primary_lock: threading.Lock = field(default_factory=threading.Lock)

    def _ensure_client(self) -> None:
        if self._codex is not None:
            return
        with self._client_lock:
            if self._codex is not None:
                return
            self.config.ensure_codex_home()
            sdk_src = self.config.repo_root / "sdk" / "python" / "src"
            if str(sdk_src) not in sys.path:
                sys.path.insert(0, str(sdk_src))
            try:
                from openai_codex import ApprovalMode, Codex, CodexConfig, Sandbox
            except ImportError as exc:
                raise RuntimeError(
                    "The DU-ME 4 agent runtime dependencies are missing. Install the "
                    "configured runtime requirements before starting the voice adapter."
                ) from exc

            working_directory = self.config.workspace_root or self.config.repo_root
            runtime_config = CodexConfig(
                codex_bin=self.config.codex_bin,
                cwd=str(working_directory),
                env=self.config.codex_environment(),
                client_name="me4_ui",
                client_title="DU-ME 4 voice workspace",
            )
            self._codex = Codex(config=runtime_config)
            self._sandbox = Sandbox
            self._approval_mode = ApprovalMode

    def _new_thread(self, *, read_only: bool = False) -> object:
        self._ensure_client()
        if self._codex is None or self._sandbox is None:
            raise RuntimeError("DU-ME 4 agent client did not start")
        if read_only:
            sandbox = self._sandbox.read_only
            approval_mode = self._approval_mode.auto_review
        else:
            permission_mode = self.config.permission_mode
            sandbox = getattr(self._sandbox, permission_mode, self._sandbox.full_access)
            approval_mode = (
                self._approval_mode.deny_all
                if permission_mode == "full_access"
                else self._approval_mode.auto_review
            )
        return self._codex.thread_start(
            approval_mode=approval_mode,
            model=self.config.model,
            model_provider=self.config.model_provider,
            cwd=str(self.config.workspace_root or self.config.repo_root),
            sandbox=sandbox,
        )

    def start(self) -> None:
        """Start the primary conversational DU-ME 4 thread."""
        if self._thread is not None:
            return
        self._ensure_client()
        self._thread = self._new_thread(read_only=False)

    @staticmethod
    def _run_thread(thread: object, prompt: str) -> str:
        result = thread.run(f"{ME4_PERSONA_PROMPT}\n\nUSER REQUEST:\n{prompt}")
        status = getattr(getattr(result, "status", None), "value", getattr(result, "status", None))
        if status != "completed":
            error = getattr(result, "error", None)
            raise RuntimeError(f"DU-ME 4 turn failed ({status}): {error}")
        response = getattr(result, "final_response", None)
        if not isinstance(response, str):
            raise RuntimeError("DU-ME 4 completed without a final response")
        return sanitize_user_response(response.strip())

    def run(self, prompt: str) -> str:
        """Run on the primary conversation thread, preserving its context."""
        with self._primary_lock:
            self.start()
            if self._thread is None:
                raise RuntimeError("DU-ME 4 session did not create a conversation")
            return self._run_thread(self._thread, prompt)

    def reset_conversation(self) -> None:
        """Forget the primary conversation while keeping the app-server client.

        The UI's New conversation action must not reuse the previous provider
        thread. The lock lets an in-flight primary turn finish before its
        thread is discarded; the next primary turn creates a fresh thread.
        Isolated background workers use separate ``CodexSession`` instances
        and are not affected.
        """

        with self._primary_lock:
            self._thread = None

    def run_isolated(self, prompt: str, *, read_only: bool = False) -> str:
        """Run an independent turn concurrently on the same agent app-server.

        Background work must not occupy the primary conversational thread. RAG
        jobs use a read-only agent thread so retrieval cannot mutate the repo.
        """
        thread = self._new_thread(read_only=read_only)
        return self._run_thread(thread, prompt)

    def run_parallel(self, prompt: str, *, read_only: bool = False) -> str:
        """Run a background turn in a separate agent client process.

        The app-server can otherwise serialize requests from one client while a
        long tool or model turn is running. A private worker home gives each
        background turn its own client lifecycle without sharing conversation
        state or mutating the primary session.
        """

        worker_home = self.config.codex_home / "workers" / uuid.uuid4().hex
        worker = CodexSession(replace(self.config, codex_home=worker_home))
        try:
            return worker.run_isolated(prompt, read_only=read_only)
        finally:
            worker.close()

    def close(self) -> None:
        if self._codex is not None:
            self._codex.close()
        self._codex = None
        self._thread = None
        self._sandbox = None
        self._approval_mode = None

    def __enter__(self) -> "CodexSession":
        self.start()
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

