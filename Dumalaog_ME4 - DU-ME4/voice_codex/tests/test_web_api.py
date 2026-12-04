import json
import threading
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
        with request.urlopen(base + "/api/layers", timeout=2) as response:
            layers = json.loads(response.read())
        with request.urlopen(base + "/api/layers/setup?layer=asr", timeout=2) as response:
            asr_setup = json.loads(response.read())
        with request.urlopen(base + "/api/mcp", timeout=2) as response:
            manifest = json.loads(response.read())
        with request.urlopen(base + "/api/pi-mic/state", timeout=2) as response:
            pi_state = json.loads(response.read())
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
        assert layers["ok"] is True
        assert layers["current"]["asr"] == "qwen"
        assert any(layer["key"] == "asr" for layer in layers["layers"])
        assert asr_setup["ok"] is True
        assert asr_setup["layer"] == "asr"
        assert "key" in asr_setup["security"]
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
    finally:
        server.shutdown()
        server.server_close()
        server.runtime.tasks.shutdown()


def test_pcm16_signal_level_rejects_empty_capture() -> None:
    assert pcm16_signal_level(b"\x00\x00" * 4000) == (0, 0.0)
    assert pcm16_signal_level((2).to_bytes(2, "little", signed=True) * 4000) == (2, 2.0)


def test_explicit_faster_whisper_layer_overrides_fallback_default(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ME4_ASR_MODE", "faster_whisper_tiny")
    config = VoiceConfig(repo_root=tmp_path, codex_home=tmp_path / "codex-home")
    server = create_server(config, host="127.0.0.1", port=0)
    try:
        assert server.runtime.layers()["current"]["asr"] == "faster_whisper_tiny"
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

