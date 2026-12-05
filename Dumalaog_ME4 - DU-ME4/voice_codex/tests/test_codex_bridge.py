from pathlib import Path

from voice_codex.codex_bridge import CodexSession
from voice_codex.config import VoiceConfig


def test_session_does_not_duplicate_a_started_thread(tmp_path: Path, monkeypatch) -> None:
    config = VoiceConfig(repo_root=tmp_path, codex_home=tmp_path / "codex-home")
    session = CodexSession(config)

    class FakeCodex:
        def __init__(self, config) -> None:
            self.config = config
            self.starts = 0

        def thread_start(self, **kwargs):
            self.starts += 1
            return object()

        def close(self):
            pass

    class FakeModule:
        Codex = FakeCodex

        class CodexConfig:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        class Sandbox:
            full_access = "full-access"
            workspace_write = "workspace-write"

        class ApprovalMode:
            deny_all = "deny-all"
            auto_review = "auto-review"

    monkeypatch.setitem(__import__("sys").modules, "openai_codex", FakeModule)
    session.start()
    session.start()
    assert session._thread is not None
    assert session._codex.starts == 1


def test_session_can_start_a_read_only_isolated_thread(tmp_path: Path, monkeypatch) -> None:
    config = VoiceConfig(repo_root=tmp_path, codex_home=tmp_path / "codex-home")
    session = CodexSession(config)

    class FakeResult:
        status = "completed"
        final_response = "isolated response"
        error = None

    class FakeThread:
        def run(self, prompt: str):
            assert "You are DU-ME 4" in prompt
            assert '"DU-EM-EH-four"' in prompt
            assert "Tagalog" in prompt
            assert "retrieval" in prompt
            return FakeResult()

    class FakeCodex:
        def __init__(self, config) -> None:
            self.config = config
            self.sandboxes: list[object] = []

        def thread_start(self, **kwargs):
            self.sandboxes.append(kwargs["sandbox"])
            return FakeThread()

        def close(self):
            pass

    class FakeModule:
        Codex = FakeCodex

        class CodexConfig:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        class Sandbox:
            full_access = "full-access"
            workspace_write = "workspace-write"
            read_only = "read-only"

        class ApprovalMode:
            deny_all = "deny-all"
            auto_review = "auto-review"

    monkeypatch.setitem(__import__("sys").modules, "openai_codex", FakeModule)
    assert session.run_isolated("retrieval request", read_only=True) == "isolated response"
    assert session._codex.sandboxes == ["read-only"]


def test_reset_conversation_discards_primary_thread_without_closing_client(tmp_path: Path, monkeypatch) -> None:
    config = VoiceConfig(repo_root=tmp_path, codex_home=tmp_path / "codex-home")
    session = CodexSession(config)

    class FakeCodex:
        def __init__(self, config) -> None:
            self.starts = 0

        def thread_start(self, **kwargs):
            self.starts += 1
            return object()

        def close(self):
            pass

    class FakeModule:
        Codex = FakeCodex

        class CodexConfig:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        class Sandbox:
            full_access = "full-access"
            workspace_write = "workspace-write"
            read_only = "read-only"

        class ApprovalMode:
            deny_all = "deny-all"
            auto_review = "auto-review"

    monkeypatch.setitem(__import__("sys").modules, "openai_codex", FakeModule)
    session.start()
    client = session._codex
    session.reset_conversation()
    assert session._thread is None
    session.start()
    assert session._codex is client
    assert session._codex.starts == 2

