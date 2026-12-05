import json
import threading
from types import SimpleNamespace
from pathlib import Path
from urllib import request

from voice_codex.config import VoiceConfig
from voice_codex.web import create_server, pcm16_signal_level


def test_web_api_exposes_health_ui_and_mcp_manifest(tmp_path: Path) -> None:
    config = VoiceConfig(repo_root=tmp_path, codex_home=tmp_path / "codex-home")
    server = create_server(config, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with request.urlopen(base + "/api/health", timeout=2) as response:
            health = json.loads(response.read())
        with request.urlopen(base + "/api/permissions", timeout=2) as response:
            permissions = json.loads(response.read())
        with request.urlopen(base + "/api/layers", timeout=2) as response:
            layers = json.loads(response.read())
        with request.urlopen(base + "/api/layers/setup?layer=asr", timeout=2) as response:
            asr_setup = json.loads(response.read())
        with request.urlopen(base + "/api/vad", timeout=2) as response:
            vad = json.loads(response.read())
        with request.urlopen(base + "/api/mcp", timeout=2) as response:
            manifest = json.loads(response.read())
        with request.urlopen(base + "/api/pi-mic/state", timeout=2) as response:
            pi_state = json.loads(response.read())
        with request.urlopen(base + "/api/pi-audio/devices", timeout=2) as response:
            pi_audio = json.loads(response.read())
        with request.urlopen(base + "/api/workspace", timeout=2) as response:
            workspace = json.loads(response.read())
        with request.urlopen(base + "/", timeout=2) as response:
            html = response.read().decode("utf-8")
        mcp_request = request.Request(
            base + "/api/mcp",
            data=json.dumps({"jsonrpc": "2.0", "id": 7, "method": "initialize"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with request.urlopen(mcp_request, timeout=2) as response:
            mcp_initialize = json.loads(response.read())
        assert health["ok"] is True
        assert health["permissions"]["current"] == "full_access"
        assert permissions["ok"] is True
        assert permissions["current"] == "full_access"
        assert {choice["value"] for choice in permissions["choices"]} == {"full_access", "workspace_write", "read_only"}
        assert health["asr_selection"]["policy"] == "single selected provider; no automatic fallback"
        assert layers["ok"] is True
        assert layers["current"]["asr"] == "moonshine"
        assert any(layer["key"] == "asr" for layer in layers["layers"])
        assert asr_setup["ok"] is True
        assert asr_setup["layer"] == "asr"
        assert "key" in asr_setup["security"]
        assert vad["ok"] is True
        assert vad["sensitivity"] == 0.5
        assert vad["start_rms"] == 500.0
        assert vad["stop_rms"] == 360.0
        vad_request = request.Request(
            base + "/api/vad",
            data=json.dumps({"sensitivity": 0.8}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with request.urlopen(vad_request, timeout=2) as response:
            updated_vad = json.loads(response.read())
        assert updated_vad["sensitivity"] == 0.8
        assert updated_vad["start_rms"] == 260.0
        assert updated_vad["stop_rms"] == 199.2
        add_model = request.Request(
            base + "/api/layers/setup",
            data=json.dumps(
                {
                    "layer": "asr",
                    "model": "demo/asr",
                    "base_url": "https://example.test/v1",
                    "api_key": "unit-test-secret",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with request.urlopen(add_model, timeout=2) as response:
            added = json.loads(response.read())
        assert added["ok"] is True
        assert added["model"]["secret_configured"] is True
        assert "api_key" not in added["model"]
        assert pi_state["ok"] is True
        assert pi_state["state"]["running"] is False
        assert pi_state["state"]["vad_active"] is False
        assert pi_state["state"]["turn_error"] is None
        assert pi_audio["ok"] is True
        assert set(pi_audio["devices"]) == {"inputs", "outputs"}
        assert workspace["ok"] is True
        assert workspace["workspace"]["active_path"] == "."
        workspace_dir = tmp_path / "research"
        workspace_dir.mkdir()
        (workspace_dir / "notes.md").write_text("research notes", encoding="utf-8")
        set_workspace = request.Request(
            base + "/api/workspace",
            data=json.dumps({"path": "research"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with request.urlopen(set_workspace, timeout=2) as response:
            selected_workspace = json.loads(response.read())
        assert selected_workspace["workspace"]["active_path"] == "research"
        with request.urlopen(base + "/api/workspace/file?path=research%2Fnotes.md", timeout=2) as response:
            preview = json.loads(response.read())
        assert preview["file"]["content"] == "research notes"
        restart_calls: list[bool] = []
        server.runtime.request_service_restart = lambda: restart_calls.append(True)  # type: ignore[method-assign]
        restart_request = request.Request(
            base + "/api/restart",
            data=b"",
            headers={"Content-Length": "0"},
            method="POST",
        )
        with request.urlopen(restart_request, timeout=2) as response:
            restart_result = json.loads(response.read())
        assert restart_result == {"ok": True, "restarting": True}
        assert restart_calls == [True]
        assert {"web_search", "multi_agent", "mcp_resources_tools_prompts"} <= set(health["capabilities"])
        assert any(tool["name"] == "github_pages_publish" for tool in manifest["tools"])
        assert mcp_initialize["result"]["serverInfo"]["name"] == "DU-ME 4"
        assert "DU-ME 4" in html
        assert "renderMarkdown" in html
        assert "Model layers" in html
        assert "/api/layers" in html
        assert "Connect Pi audio" in html
        assert "Full permission" in html
        permission_request = request.Request(
            base + "/api/permissions",
            data=json.dumps({"mode": "read_only"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with request.urlopen(permission_request, timeout=2) as response:
            updated_permissions = json.loads(response.read())
        assert updated_permissions["current"] == "read_only"
        restore_permissions = request.Request(
            base + "/api/permissions",
            data=json.dumps({"mode": "full_access"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with request.urlopen(restore_permissions, timeout=2) as response:
            restored_permissions = json.loads(response.read())
        assert restored_permissions["current"] == "full_access"
    finally:
        server.shutdown()
        server.server_close()
        server.runtime.tasks.shutdown()


def test_pi_segment_queues_visible_partial_when_final_asr_is_empty() -> None:
    from voice_codex.web import WebRuntime

    queued: list[dict[str, object]] = []
    runtime = WebRuntime.__new__(WebRuntime)
    runtime._pi_turn_error = None
    runtime._tts_lock = threading.Lock()
    runtime.pipeline = SimpleNamespace(process_segment=lambda _segment: None)
    runtime._queue_pi_result = queued.append

    runtime._process_pi_segment(object(), "Hello from Fifine")

    assert queued == [
        {
            "ok": True,
            "input_mode": "voice",
            "transcript": "Hello from Fifine",
            "response": "",
            "audio_wav": None,
            "partial_fallback": True,
        }
    ]


def test_pcm16_signal_level_rejects_empty_capture() -> None:
    assert pcm16_signal_level(b"\x00\x00" * 4000) == (0, 0.0)
    assert pcm16_signal_level((2).to_bytes(2, "little", signed=True) * 4000) == (2, 2.0)


def test_explicit_faster_whisper_layer_is_selected_without_fallback(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ME4_ASR_MODE", "faster_whisper_tiny")
    config = VoiceConfig(repo_root=tmp_path, codex_home=tmp_path / "codex-home")
    server = create_server(config, host="127.0.0.1", port=0)
    try:
        assert server.runtime.layers()["current"]["asr"] == "faster_whisper_tiny"
    finally:
        server.server_close()
        server.runtime.tasks.shutdown()


def test_explicit_qwen_layer_uses_one_provider_and_hides_composite_choices(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ME4_ASR_MODE", "qwen")
    config = VoiceConfig(repo_root=tmp_path, codex_home=tmp_path / "codex-home")
    server = create_server(config, host="127.0.0.1", port=0)
    try:
        assert type(server.runtime.pipeline.asr).__name__ == "OpenAICompatibleAsr"
        asr_choices = next(layer["choices"] for layer in server.runtime.layers()["layers"] if layer["key"] == "asr")
        values = {choice["value"] for choice in asr_choices}
        labels = {choice["label"] for choice in asr_choices}
        assert values == {"qwen", "gemini", "faster_whisper_tiny", "faster_whisper_base", "moonshine_tiny", "moonshine", "whisper"}
        assert not any("→" in label for label in labels)
        assert all("selected only" in label or "Moonshine" in label or "Gemini" in label for label in labels)
    finally:
        server.server_close()
        server.runtime.tasks.shutdown()


def test_legacy_composite_asr_mode_maps_to_one_provider(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ME4_ASR_MODE", "qwen_local_whisper")
    config = VoiceConfig(repo_root=tmp_path, codex_home=tmp_path / "codex-home")
    server = create_server(config, host="127.0.0.1", port=0)
    try:
        assert server.runtime.layers()["current"]["asr"] == "qwen"
        assert type(server.runtime.pipeline.asr).__name__ == "OpenAICompatibleAsr"
    finally:
        server.server_close()
        server.runtime.tasks.shutdown()


def test_explicit_moonshine_layer_is_exposed_without_changing_default(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ME4_ASR_MODE", "moonshine")
    config = VoiceConfig(repo_root=tmp_path, codex_home=tmp_path / "codex-home")
    server = create_server(config, host="127.0.0.1", port=0)
    try:
        layers = server.runtime.layers()
        assert layers["current"]["asr"] == "moonshine"
        asr_choices = next(layer["choices"] for layer in layers["layers"] if layer["key"] == "asr")
        moonshine = next(choice for choice in asr_choices if choice["value"] == "moonshine")
        assert moonshine["label"] == "Moonshine v2 Small Streaming (local)"
    finally:
        server.server_close()
        server.runtime.tasks.shutdown()


def test_explicit_gemini_layer_uses_gemini_adapter(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ME4_ASR_MODE", "gemini")
    config = VoiceConfig(repo_root=tmp_path, codex_home=tmp_path / "codex-home")
    server = create_server(config, host="127.0.0.1", port=0)
    try:
        assert server.runtime.layers()["current"]["asr"] == "gemini"
        assert type(server.runtime.pipeline.asr).__name__ == "GeminiAsr"
        choice = next(
            choice
            for choice in next(layer["choices"] for layer in server.runtime.layers()["layers"] if layer["key"] == "asr")
            if choice["value"] == "gemini"
        )
        assert "Gemini" in choice["label"]
    finally:
        server.server_close()
        server.runtime.tasks.shutdown()


def test_apply_gemini_layer_settings_rebinds_selected_asr(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("ME4_ASR_MODE", raising=False)
    config = VoiceConfig(repo_root=tmp_path, codex_home=tmp_path / "codex-home")
    server = create_server(config, host="127.0.0.1", port=0)
    try:
        result = server.runtime.set_layers({"asr": "gemini"})
        assert result["current"]["asr"] == "gemini"
        assert type(server.runtime.pipeline.asr).__name__ == "GeminiAsr"
    finally:
        server.server_close()
        server.runtime.tasks.shutdown()


def test_switching_asr_closes_the_previous_selected_adapter(tmp_path: Path) -> None:
    config = VoiceConfig(repo_root=tmp_path, codex_home=tmp_path / "codex-home")
    server = create_server(config, host="127.0.0.1", port=0)

    class ClosableAsr:
        closed = False

        def close(self) -> None:
            self.closed = True

    previous = ClosableAsr()
    server.runtime.pipeline.asr = previous
    try:
        result = server.runtime.set_layers({"asr": "gemini"})
        assert result["current"]["asr"] == "gemini"
        assert previous.closed is True
    finally:
        server.server_close()
        server.runtime.tasks.shutdown()


def test_submit_voice_drops_near_silence_before_provider_call(tmp_path: Path) -> None:
    config = VoiceConfig(repo_root=tmp_path, codex_home=tmp_path / "codex-home")
    server = create_server(config, host="127.0.0.1", port=0)
    try:
        def unexpected_provider_call(_frame: bytes) -> None:
            raise AssertionError("near-silence must not reach the voice pipeline")

        server.runtime.pipeline.feed_audio = unexpected_provider_call  # type: ignore[method-assign]
        result = server.runtime.submit_voice(b"\x00\x00" * 8000, 16_000)
        assert result["ok"] is True
        assert result["transcript"] == ""
        assert result["voice_diagnostic"]["reason"] == "near_silence"
    finally:
        server.server_close()
        server.runtime.tasks.shutdown()


def test_partial_voice_returns_asr_text_without_running_agent(tmp_path: Path) -> None:
    config = VoiceConfig(repo_root=tmp_path, codex_home=tmp_path / "codex-home")
    server = create_server(config, host="127.0.0.1", port=0)
    try:
        class PartialAsr:
            def transcribe(self, pcm16: bytes, sample_rate: int) -> str:
                assert pcm16
                assert sample_rate == 16_000
                return "partial words"

        server.runtime.pipeline.asr = PartialAsr()
        result = server.runtime.transcribe_partial_voice(b"\xe8\x03" * 8000, 16_000)
        assert result == {"ok": True, "partial": True, "transcript": "partial words", "busy": False}
    finally:
        server.server_close()
        server.runtime.tasks.shutdown()


def test_transcribe_voice_returns_text_without_running_agent_or_tts(tmp_path: Path) -> None:
    config = VoiceConfig(repo_root=tmp_path, codex_home=tmp_path / "codex-home")
    server = create_server(config, host="127.0.0.1", port=0)
    try:
        server.runtime.pipeline.transcribe_audio = lambda pcm16, sample_rate: "complete voice text"  # type: ignore[method-assign]
        result = server.runtime.transcribe_voice(b"\xe8\x03" * 8000, 16_000)
        assert result == {
            "ok": True,
            "input_mode": "voice",
            "input_source": "laptop",
            "transcript": "complete voice text",
        }
    finally:
        server.server_close()
        server.runtime.tasks.shutdown()


def test_pi_start_is_idempotent_for_an_already_active_device(tmp_path: Path) -> None:
    config = VoiceConfig(repo_root=tmp_path, codex_home=tmp_path / "codex-home")
    server = create_server(config, host="127.0.0.1", port=0)

    class RunningCapture:
        running = True

        def status(self) -> dict[str, object]:
            return {
                "running": True,
                "device": 0,
                "error": None,
                "sample_rate": 16_000,
                "frame_ms": 20,
            }

    try:
        server.runtime.pi_microphone = RunningCapture()  # type: ignore[assignment]
        server.runtime.pi_microphone_devices = lambda: [{"id": 0}]  # type: ignore[method-assign]
        state = server.runtime.start_pi_microphone(0)
        assert state["running"] is True
        assert state["device"] == 0
    finally:
        server.server_close()
        server.runtime.tasks.shutdown()

