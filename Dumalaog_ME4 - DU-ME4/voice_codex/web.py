from __future__ import annotations

import argparse
import array
import base64
import io
import json
import os
import shutil
import sys
import subprocess
import threading
import wave
from dataclasses import replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Empty, Full, Queue
from typing import Any
from urllib import request as urlrequest
from urllib.parse import parse_qs, urlparse

from .asr import (
    GeminiAsr,
    FasterWhisperAsr,
    MoonshineAsr,
    OpenAICompatibleAsr,
    OpenAIWhisperAsr,
)
from .codex_bridge import CodexSession
from .config import DEFAULT_PERMISSION_MODE, PERMISSION_MODES, VoiceConfig
from .github_pages import GitHubPagesPublisher
from .layer_models import LayerModelRegistry
from .local_asr_models import FASTER_WHISPER_SPECS
from .market import get_stock_quote
from .mic import PiMicrophoneCapture
from .mcp_surface import McpSurface
from .memory import MemoryStore
from .persona import DU_ME_4_NAME, DU_ME_4_PRONUNCIATION, sanitize_user_response
from .pipeline import PipelineResponse, VoiceCodexPipeline
from .rag import WorkspaceRetriever
from .tasks import CodexTaskManager
from .tts import OpenAICompatibleTts, play_wav_on_device
from .ui import DUME_INDEX_HTML
from .vad import EnergyVad, VadConfig
from .web_search import WebSearch
from .workspace import WorkspaceScope


class WavCaptureOutput:
    """Capture the latest Qwen TTS WAV so a browser can play it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: bytes | None = None

    def play_wav(self, wav_bytes: bytes) -> None:
        with self._lock:
            self._latest = bytes(wav_bytes)

    def pop(self) -> bytes | None:
        with self._lock:
            latest = self._latest
            self._latest = None
            return latest


PERMISSION_CHOICES = [
    {
        "value": "full_access",
        "label": "Full permission",
        "description": "Unrestricted project and tool access without approval prompts.",
    },
    {
        "value": "workspace_write",
        "label": "Project write",
        "description": "Read and write inside the active project scope.",
    },
    {
        "value": "read_only",
        "label": "Read-only",
        "description": "Inspect and retrieve without modifying project files.",
    },
]


def resample_pcm16(pcm16: bytes, input_rate: int, output_rate: int) -> bytes:
    """Convert browser PCM16 to the 16-kHz format owned by the VAD."""

    if input_rate <= 0 or output_rate <= 0:
        raise ValueError("sample rate must be positive")
    usable = len(pcm16) - (len(pcm16) % 2)
    if not usable or input_rate == output_rate:
        return pcm16[:usable]

    source = array.array("h")
    source.frombytes(pcm16[:usable])
    if source.itemsize != 2:
        raise RuntimeError("platform does not provide 16-bit audio samples")
    if sys.byteorder != "little":
        source.byteswap()

    output_count = max(1, round(len(source) * output_rate / input_rate))
    target = array.array("h")
    source_last = len(source) - 1
    for index in range(output_count):
        position = index * source_last / max(1, output_count - 1)
        left = int(position)
        right = min(left + 1, source_last)
        fraction = position - left
        value = round(source[left] + (source[right] - source[left]) * fraction)
        target.append(max(-32768, min(32767, value)))
    if sys.byteorder != "little":
        target.byteswap()
    return target.tobytes()


def pcm16_signal_level(pcm16: bytes) -> tuple[int, float]:
    """Return the peak and RMS of a little-endian PCM16 buffer.

    Browser microphone captures can contain a valid-looking PCM payload even
    when the selected device is muted, disconnected, or returning only the
    audio floor. Measuring before VAD/ASR keeps those captures from becoming
    repeated provider requests.
    """

    usable = len(pcm16) - (len(pcm16) % 2)
    if not usable:
        return 0, 0.0
    samples = array.array("h")
    samples.frombytes(pcm16[:usable])
    if sys.byteorder != "little":
        samples.byteswap()
    if not samples:
        return 0, 0.0
    peak = max(abs(value) for value in samples)
    rms = (sum(value * value for value in samples) / len(samples)) ** 0.5
    return peak, round(rms, 2)


class WebRuntime:
    def __init__(self, config: VoiceConfig) -> None:
        self.config = config
        config.ensure_codex_home()
        self.layer_models = LayerModelRegistry(
            config.codex_home / "layer-models.json",
            config.codex_home / "layer-secrets.json",
        )
        self.workspace = WorkspaceScope(config.repo_root)
        self._workspace_lock = threading.RLock()
        self.tts_output = WavCaptureOutput()
        self._tts_lock = threading.Lock()
        self._pi_partial_lock = threading.Lock()
        self._pi_partial_frames: list[bytes] = []
        self._pi_partial_transcript = ""
        self._pi_partial_busy = False
        self._pi_partial_generation = 0
        self._pi_vad_lock = threading.Lock()
        self._vad_lock = threading.Lock()
        self._pi_turn_error: str | None = None
        self._model_mode = config.model
        self._vad_mode = "energy_vad"
        self._vad_sensitivity = 0.5
        self._tts_mode = config.tts_model
        self.agent = CodexSession(config)
        self.tts = OpenAICompatibleTts(
            base_url=config.tts_base_url,
            model=config.tts_model,
            voice=config.tts_voice,
            api_key_env=config.tts_api_key_env,
            output=self.tts_output,
        )
        self._asr_mode = self._configured_asr_mode()
        self.pipeline = VoiceCodexPipeline(
            agent=self.agent,
            asr=self._build_asr(self._asr_mode),
            tts=self.tts,
            vad=EnergyVad(self._vad_config(self._vad_sensitivity)),
        )
        self._pi_mic_results: Queue[dict[str, Any]] = Queue(maxsize=8)
        self.pi_microphone = PiMicrophoneCapture(
            self._process_pi_audio_frame,
            sample_rate=config.sample_rate,
            frame_ms=config.frame_ms,
        )
        self.memory = MemoryStore(config.codex_home / "memory.sqlite3")
        self.tasks = CodexTaskManager(
            self.agent,
            repo_root=config.repo_root,
            web_search=WebSearch(),
            publisher=GitHubPagesPublisher(),
            memory=self.memory,
        )
        self.mcp = McpSurface(
            repo_root=config.repo_root,
            health=self.health,
            retriever=WorkspaceRetriever(config.repo_root),
            web_search=self.tasks.web_search,
            publisher=self.tasks.publisher,
            memory=self.memory,
        )

    def _configured_asr_mode(self) -> str:
        explicit = os.getenv("ME4_ASR_MODE", "").strip().lower()
        aliases = {
            # Older deployments used these names for a primary-plus-fallback
            # chain. Preserve startup compatibility, but select only one
            # provider now.
            "qwen_local_whisper": "qwen",
            "qwen_whisper": "whisper",
            "local_whisper": "faster_whisper_base",
        }
        if explicit in aliases:
            return aliases[explicit]
        if explicit in {"qwen", "gemini", "whisper", "faster_whisper_tiny", "faster_whisper_base", "moonshine", "moonshine_tiny"}:
            return explicit
        # Moonshine is the installed local default. Other providers must be
        # selected explicitly in Layers; no automatic ASR fallback is used.
        return "moonshine"

    def _build_asr(self, mode: str) -> Any:
        mode = {
            "qwen_local_whisper": "qwen",
            "qwen_whisper": "whisper",
            "local_whisper": "faster_whisper_base",
        }.get(mode, mode)
        if mode == "qwen":
            return OpenAICompatibleAsr(
                base_url=self.config.asr_base_url,
                model=self.config.asr_model,
                api_key_env=self.config.asr_api_key_env,
                timeout_s=self.config.asr_timeout_s,
                protocol=self.config.asr_protocol,
                language=self.config.asr_language,
                prompt=self.config.asr_prompt,
            )
        if mode == "gemini":
            return GeminiAsr(
                base_url=self.config.asr_gemini_base_url,
                model=self.config.asr_gemini_model,
                api_key_env=self.config.asr_gemini_api_key_env,
                timeout_s=self.config.asr_gemini_timeout_s,
                language=self.config.asr_language,
                prompt=self.config.asr_prompt,
            )
        if mode == "whisper":
            return OpenAIWhisperAsr(
                base_url=self.config.asr_fallback_base_url,
                model=self.config.asr_fallback_model,
                api_key_env=self.config.asr_fallback_api_key_env,
                language=self.config.asr_language,
            )
        local_model = self.config.asr_fallback_model
        if mode == "faster_whisper_tiny":
            local_model = "tiny"
        elif mode == "faster_whisper_base":
            local_model = "base"
        if mode in {"moonshine", "moonshine_tiny"}:
            return MoonshineAsr(
                language=self.config.asr_language,
                model_arch="tiny_streaming" if mode == "moonshine_tiny" else self.config.asr_moonshine_model_arch,
                model_cache_dir=self.config.asr_moonshine_model_dir or None,
            )
        if mode in {"local_whisper", "faster_whisper_tiny", "faster_whisper_base"}:
            spec = FASTER_WHISPER_SPECS.get(local_model)
            return FasterWhisperAsr(
                model=local_model,
                device=self.config.asr_fallback_device,
                compute_type=self.config.asr_fallback_compute_type,
                model_download_root=self.config.asr_fallback_model_dir or None,
                revision=spec.revision if spec else None,
                local_files_only=True,
                language=self.config.asr_language,
                initial_prompt=self.config.asr_prompt,
            )
        raise ValueError(f"unsupported ASR layer: {mode}")

    @staticmethod
    def _close_asr(asr: Any) -> None:
        close = getattr(asr, "close", None)
        if callable(close):
            close()

    def _custom_layer(self, model_id: str, layer: str) -> dict[str, Any]:
        record = self.layer_models.get(model_id)
        if record is None or record.get("layer") != layer:
            raise ValueError(f"unknown custom {layer} model")
        return record

    def _custom_asr(self, record: dict[str, Any]) -> Any:
        return OpenAICompatibleAsr(
            base_url=str(record.get("base_url", "")),
            model=str(record.get("model", "")),
            api_key_env=str(record.get("key_env") or self.config.asr_api_key_env),
            timeout_s=self.config.asr_timeout_s,
            protocol="chat_completions",
        )

    def _custom_tts(self, record: dict[str, Any]) -> Any:
        return OpenAICompatibleTts(
            base_url=str(record.get("base_url", "")),
            model=str(record.get("model", "")),
            voice=str(record.get("voice") or "aiden"),
            api_key_env=str(record.get("key_env") or self.config.tts_api_key_env),
            output=self.tts_output,
        )

    def _rebind_agent(self, config: VoiceConfig) -> None:
        active = [task for task in self.tasks.list() if task.get("status") in {"queued", "running"}]
        if active:
            raise RuntimeError("finish active work before changing the text model")
        web_search = self.tasks.web_search
        publisher = self.tasks.publisher
        self.agent.close()
        self.tasks.shutdown()
        self.config = config
        self.agent = CodexSession(config)
        self.pipeline.agent = self.agent
        self.tasks = CodexTaskManager(
            self.agent,
            repo_root=self.workspace.root,
            web_search=web_search,
            publisher=publisher,
            memory=self.memory,
        )
        self.mcp = McpSurface(
            repo_root=self.workspace.root,
            health=self.health,
            retriever=WorkspaceRetriever(self.workspace.root),
            web_search=self.tasks.web_search,
            publisher=self.tasks.publisher,
            memory=self.memory,
        )

    def layers(self) -> dict[str, Any]:
        asr_choices = [
            {"value": "qwen", "label": "Qwen2-Audio (selected only)"},
            {"value": "gemini", "label": f"Gemini · {self.config.asr_gemini_model} (cloud)"},
            {"value": "faster_whisper_tiny", "label": "Faster-Whisper tiny (selected only)"},
            {"value": "faster_whisper_base", "label": "Faster-Whisper base (selected only)"},
            {"value": "moonshine_tiny", "label": "Moonshine v2 Tiny Streaming (faster, local)"},
            {"value": "moonshine", "label": "Moonshine v2 Small Streaming (local)"},
            {"value": "whisper", "label": "Cloud Whisper (selected only)"},
        ]
        model_choices = [{"value": self.config.model, "label": self.config.model}]
        model_choices.extend({"value": item["id"], "label": f"{item['model']} · custom"} for item in self.layer_models.list("model"))
        vad_choices = [{"value": "energy_vad", "label": "Energy VAD"}]
        vad_choices.extend({"value": item["id"], "label": f"{item['model']} · custom"} for item in self.layer_models.list("vad"))
        tts_choices = [{"value": self.config.tts_model, "label": f"{self.config.tts_model} · {self.config.tts_voice}"}]
        tts_choices.extend({"value": item["id"], "label": f"{item['model']} · custom"} for item in self.layer_models.list("tts"))
        return {
            "ok": True,
            "current": {
                "mic": "browser or Pi selection",
                "vad": "energy_vad",
                "asr": self._asr_mode,
                "model": self._model_mode,
                "tts": self._tts_mode,
            },
            "layers": [
                {"key": "mic", "label": "Mic", "active": "Browser or Pi device", "choices": [
                    {"value": "browser", "label": "Laptop microphone"},
                    {"value": "pi", "label": "Pi microphone"},
                ]},
                {"key": "vad", "label": "VAD", "active": "Energy VAD", "value": self._vad_mode, "choices": vad_choices},
                {"key": "asr", "label": "ASR", "active": next((item["label"] for item in asr_choices if item["value"] == self._asr_mode), self._asr_mode), "value": self._asr_mode, "choices": asr_choices},
                {"key": "model", "label": "Model", "active": self.config.model, "value": self._model_mode, "choices": model_choices},
                {"key": "tts", "label": "TTS", "active": f"{self.config.tts_model} · {self.config.tts_voice}", "value": self._tts_mode, "choices": tts_choices},
            ],
        }

    @staticmethod
    def _vad_thresholds(sensitivity: float) -> tuple[float, float]:
        """Map the UI's 0..1 sensitivity to Energy VAD RMS thresholds.

        The midpoint uses 500/360 so the Pi Fifine endpoint sits above its
        measured idle floor around RMS 300. The curve returns to the original
        high-sensitivity endpoint, where quieter speech must remain accepted.
        Higher sensitivity lowers both thresholds so quieter speech can start
        and sustain a turn; lower sensitivity filters more background noise.
        """

        value = max(0.0, min(1.0, float(sensitivity)))
        start_rms = round(900.0 - (800.0 * value), 2)
        stop_rms = round(468.0 - (416.0 * value) + (400.0 * value * (1.0 - value)), 2)
        return start_rms, stop_rms

    def _vad_config(self, sensitivity: float) -> VadConfig:
        start_rms, stop_rms = self._vad_thresholds(sensitivity)
        return VadConfig(
            sample_rate=self.config.sample_rate,
            frame_ms=self.config.frame_ms,
            start_rms=start_rms,
            stop_rms=stop_rms,
        )

    def vad_settings(self) -> dict[str, Any]:
        with self._vad_lock:
            config = self.pipeline.vad.config
            local = {
                "ok": True,
                "mode": self._vad_mode,
                "sensitivity": round(self._vad_sensitivity, 3),
                "start_rms": config.start_rms,
                "stop_rms": config.stop_rms,
                "description": "Higher values accept quieter speech; lower values filter more background noise.",
            }
        # The desktop owns the browser UI, but Pi capture and VAD run in the
        # configured Pi service. Keep the mic control authoritative for both
        # runtimes; speaker routing is deliberately not involved here.
        if self.config.pi_service_url:
            try:
                remote = self._pi_request("/api/vad")
                if remote.get("ok"):
                    return remote
            except Exception:
                pass
        return local

    def set_vad_settings(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            sensitivity = float(payload.get("sensitivity", self._vad_sensitivity))
        except (TypeError, ValueError) as exc:
            raise ValueError("VAD sensitivity must be a number from 0 to 1") from exc
        if not 0.0 <= sensitivity <= 1.0:
            raise ValueError("VAD sensitivity must be between 0 and 1")
        with self._vad_lock:
            self._vad_sensitivity = sensitivity
            self.pipeline.vad.config = self._vad_config(sensitivity)
            config = self.pipeline.vad.config
            local = {
                "ok": True,
                "mode": self._vad_mode,
                "sensitivity": round(self._vad_sensitivity, 3),
                "start_rms": config.start_rms,
                "stop_rms": config.stop_rms,
                "description": "Higher values accept quieter speech; lower values filter more background noise.",
            }
        if self.config.pi_service_url:
            try:
                remote = self._pi_request("/api/vad", {"sensitivity": sensitivity})
                if remote.get("ok"):
                    return remote
            except Exception:
                # Browser/laptop VAD should remain usable if the Pi is
                # temporarily unreachable; the next sync retries the Pi.
                pass
        return local

    def set_layers(self, payload: dict[str, Any]) -> dict[str, Any]:
        requested = str(payload.get("asr", self._asr_mode)).strip().lower()
        requested = {
            "qwen_local_whisper": "qwen",
            "qwen_whisper": "whisper",
            "local_whisper": "faster_whisper_base",
        }.get(requested, requested)
        choices = {"qwen", "gemini", "whisper", "faster_whisper_tiny", "faster_whisper_base", "moonshine_tiny", "moonshine"}
        requested_model = str(payload.get("model", self._model_mode)).strip()
        requested_vad = str(payload.get("vad", self._vad_mode)).strip()
        requested_tts = str(payload.get("tts", self._tts_mode)).strip()
        if requested in {"__add_model__", ""}:
            requested = self._asr_mode
        custom_asr = self.layer_models.get(requested) if requested.startswith("custom:") else None
        if requested not in choices and custom_asr is None:
            raise ValueError("unsupported ASR layer selection")
        with self._tts_lock:
            previous_asr = self.pipeline.asr
            if requested != self._asr_mode or requested.startswith("custom:"):
                next_asr = (
                    self._custom_asr(self._custom_layer(requested, "asr"))
                    if requested.startswith("custom:")
                    else self._build_asr(requested)
                )
                self.pipeline.asr = next_asr
                self._asr_mode = requested
                if next_asr is not previous_asr:
                    self._close_asr(previous_asr)
            if requested_vad not in {"energy_vad", self._vad_mode}:
                raise ValueError("custom VAD is saved in the catalog but has no runtime adapter yet")
            if requested_model not in {self._model_mode, self.config.model}:
                record = self._custom_layer(requested_model, "model")
                self._rebind_agent(replace(self.config, model=str(record["model"]), vllm_base_url=str(record["base_url"]), vllm_api_key_env=str(record.get("key_env") or self.config.vllm_api_key_env)))
                self._model_mode = requested_model
            if requested_tts not in {self._tts_mode, self.config.tts_model}:
                record = self._custom_layer(requested_tts, "tts")
                self.tts = self._custom_tts(record)
                self.pipeline.tts = self.tts
                self._tts_mode = requested_tts
        return self.layers()

    def layer_setup(self, layer: str) -> dict[str, Any]:
        return self.layer_models.schema(layer.strip().lower())

    def add_layer_model(self, payload: dict[str, Any]) -> dict[str, Any]:
        record = self.layer_models.add(
            layer=str(payload.get("layer", "")),
            model=str(payload.get("model", "")),
            base_url=str(payload.get("base_url", "")),
            voice=str(payload.get("voice", "aiden")),
            api_key=str(payload.get("api_key", "")),
        )
        return {"ok": True, "model": record, "layers": self.layers()}

    def submit_text(self, text: str) -> dict[str, Any]:
        result = self.pipeline.submit_text(text)
        return self._payload(result)

    def transcribe_voice(self, pcm16: bytes, input_rate: int) -> dict[str, Any]:
        """Transcribe a browser turn without waiting for agent work or TTS."""

        audio = resample_pcm16(pcm16, input_rate, self.config.sample_rate)
        peak, rms = pcm16_signal_level(audio)
        if peak < 160 and rms < 45:
            return {
                "ok": True,
                "input_mode": "voice",
                "input_source": "laptop",
                "transcript": "",
                "voice_diagnostic": {"reason": "near_silence", "peak": peak, "rms": rms},
            }
        transcript = self.pipeline.transcribe_audio(audio, self.config.sample_rate)
        return {
            "ok": True,
            "input_mode": "voice",
            "input_source": "laptop",
            "transcript": transcript,
        }

    def queue_text(
        self,
        text: str,
        *,
        background: bool | None = None,
        rag: bool | None = None,
        team: bool | None = None,
    ) -> dict[str, Any]:
        return self.tasks.submit(text, background=background, rag=rag, team=team)

    def workspace_state(self, browse: str | None = None) -> dict[str, Any]:
        return self.workspace.snapshot(browse)

    def workspace_file(self, path: str) -> dict[str, Any]:
        return self.workspace.read_text(path)

    def set_workspace_root(self, requested: str | None = None) -> dict[str, Any]:
        with self._workspace_lock:
            candidate = self.workspace.resolve_inside_base(requested)
            if not candidate.is_dir():
                raise ValueError("workspace path must be an existing directory")
            active = [
                task
                for task in self.tasks.list()
                if task.get("status") in {"queued", "running"}
            ]
            if active:
                raise RuntimeError("finish active work before changing the working directory")
            snapshot = self.workspace.set_root(candidate)
            self.agent.close()
            self.tasks.shutdown()
            self.config = replace(self.config, workspace_root=self.workspace.root)
            self.agent = CodexSession(self.config)
            self.pipeline.agent = self.agent
            self.tasks = CodexTaskManager(
                self.agent,
                repo_root=self.workspace.root,
                web_search=self.tasks.web_search,
                publisher=self.tasks.publisher,
                memory=self.memory,
            )
            self.mcp = McpSurface(
                repo_root=self.workspace.root,
                health=self.health,
                retriever=WorkspaceRetriever(self.workspace.root),
                web_search=self.tasks.web_search,
                publisher=self.tasks.publisher,
                memory=self.memory,
            )
            self.pipeline.vad.reset()
            return snapshot

    def submit_voice(self, pcm16: bytes, input_rate: int) -> dict[str, Any]:
        # Serialize the complete voice turn with browser-triggered text TTS so
        # the shared WAV capture sink cannot be consumed by another request.
        with self._tts_lock:
            audio = resample_pcm16(pcm16, input_rate, self.config.sample_rate)
            peak, rms = pcm16_signal_level(audio)
            # Do not send muted/empty microphone buffers through Qwen or
            # Whisper. This is intentionally a conservative near-silence
            # gate: ordinary quiet speech still reaches the VAD, while a
            # dead device such as peak=2/RMS=.68 is reported cleanly.
            if peak < 160 and rms < 45:
                return {
                    "ok": True,
                    "input_mode": "voice",
                    "input_source": "laptop",
                    "transcript": "",
                    "response": "",
                    "audio_wav": None,
                    "voice_diagnostic": {
                        "reason": "near_silence",
                        "peak": peak,
                        "rms": rms,
                    },
                }
            frame_bytes = self.config.sample_rate * 2 * self.config.frame_ms // 1000
            results: list[PipelineResponse] = []
            for offset in range(0, len(audio), frame_bytes):
                frame = audio[offset : offset + frame_bytes]
                if len(frame) < frame_bytes:
                    frame += b"\x00" * (frame_bytes - len(frame))
                response = self.pipeline.feed_audio(frame)
                if response is not None:
                    results.append(response)
            response = self.pipeline.flush_audio()
            if response is not None:
                results.append(response)
            if not results:
                return {"ok": True, "input_mode": "voice", "input_source": "laptop", "transcript": "", "response": "", "audio_wav": None}
            payload = self._payload(results[-1])
            payload["input_source"] = "laptop"
            return payload

    def transcribe_partial_voice(self, pcm16: bytes, input_rate: int) -> dict[str, Any]:
        """Return rolling ASR text without invoking the agent or TTS."""

        audio = resample_pcm16(pcm16, input_rate, self.config.sample_rate)
        peak, rms = pcm16_signal_level(audio)
        if peak < 160 and rms < 45:
            return {"ok": True, "partial": True, "transcript": "", "busy": False}
        transcript = self.pipeline.try_transcribe_audio(audio, self.config.sample_rate)
        if transcript is None:
            return {"ok": True, "partial": True, "transcript": "", "busy": True}
        return {"ok": True, "partial": True, "transcript": transcript, "busy": False}

    def _pi_request(self, path: str, payload: dict[str, object] | None = None) -> dict[str, Any]:
        if not self.config.pi_service_url:
            raise RuntimeError("Pi service URL is not configured")
        endpoint = self.config.pi_service_url.rstrip("/") + path
        if payload is None:
            req = urlrequest.Request(endpoint, headers={"Accept": "application/json"})
        else:
            req = urlrequest.Request(
                endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Accept": "application/json", "Content-Type": "application/json"},
                method="POST",
            )
        with urlrequest.urlopen(req, timeout=5.0) as response:
            result = json.loads(response.read().decode("utf-8"))
        if not isinstance(result, dict):
            raise RuntimeError("Pi service returned an invalid response")
        return result

    def _pi_audio_request(self, wav_bytes: bytes, device: object) -> dict[str, Any]:
        if not self.config.pi_service_url:
            raise RuntimeError("Pi service URL is not configured")
        endpoint = self.config.pi_service_url.rstrip("/") + "/api/pi-audio/play"
        req = urlrequest.Request(
            endpoint,
            data=wav_bytes,
            headers={
                "Accept": "application/json",
                "Content-Type": "audio/wav",
                "X-Audio-Device": str(device),
            },
            method="POST",
        )
        with urlrequest.urlopen(req, timeout=5.0) as response:
            result = json.loads(response.read().decode("utf-8"))
        if not isinstance(result, dict):
            raise RuntimeError("Pi service returned an invalid audio response")
        return result

    def pi_audio_devices(self) -> dict[str, list[dict[str, object]]]:
        if self.config.pi_service_url:
            result = self._pi_request("/api/pi-audio/devices")
            devices = result.get("devices")
            if isinstance(devices, dict):
                return {
                    "inputs": list(devices.get("inputs", [])),
                    "outputs": list(devices.get("outputs", [])),
                }
            raise RuntimeError("Pi service returned no audio device lists")
        return {
            "inputs": PiMicrophoneCapture.list_input_devices(),
            "outputs": PiMicrophoneCapture.list_output_devices(),
        }

    def pi_microphone_devices(self) -> list[dict[str, object]]:
        return self.pi_audio_devices()["inputs"]

    def pi_speaker_devices(self) -> list[dict[str, object]]:
        return self.pi_audio_devices()["outputs"]

    def start_pi_microphone(self, device: object = None) -> dict[str, object]:
        if self.config.pi_service_url:
            result = self._pi_request("/api/pi-mic/start", {"device": device})
            return dict(result.get("state", result))
        selected: int | str | None
        if device in (None, "", "default"):
            selected = None
        elif isinstance(device, int):
            selected = device
        else:
            value = str(device).strip()
            selected = int(value) if value.isdigit() else value
        devices = self.pi_microphone_devices()
        if not devices:
            raise RuntimeError("Pi has no audio input devices; connect a microphone and verify ALSA/PortAudio")
        if selected is not None and not any(str(item.get("id")) == str(selected) for item in devices):
            raise ValueError("Selected Pi microphone is no longer available")
        if self.pi_microphone.running:
            current = self.pi_microphone_status()
            if selected is None or str(current.get("device")) == str(selected):
                # Page reloads and the two device-discovery refreshes can race
                # with an already-active auto-listening session. Treat the
                # same-device start as a successful reconnect instead of
                # turning the browser HUD idle with "already running".
                self._pi_turn_error = None
                return current
            raise RuntimeError("A different Pi microphone is already running; pause it before switching devices")
        self._clear_pi_results()
        self._pi_turn_error = None
        self._reset_pi_partial()
        self.pi_microphone.start(selected)
        return self.pi_microphone_status()

    def stop_pi_microphone(self) -> dict[str, object]:
        if self.config.pi_service_url:
            result = self._pi_request("/api/pi-mic/stop", {})
            return dict(result.get("state", result))
        self.pi_microphone.stop()
        with self._tts_lock:
            response = self.pipeline.flush_audio()
            if response is not None:
                self._queue_pi_result(self._payload(response))
        self._reset_pi_partial()
        return self.pi_microphone_status()

    def pi_microphone_status(self) -> dict[str, object]:
        if self.config.pi_service_url:
            result = self._pi_request("/api/pi-mic/state")
            return dict(result.get("state", result))
        state = self.pi_microphone.status()
        state["queued_results"] = self._pi_mic_results.qsize()
        state["vad_active"] = self.pipeline.vad.active
        state["turn_error"] = self._pi_turn_error
        with self._pi_partial_lock:
            state["partial_transcript"] = self._pi_partial_transcript
            state["partial_busy"] = self._pi_partial_busy
        return state

    def request_service_restart(self) -> None:
        """Ask the systemd-managed Pi service to restart itself asynchronously."""

        if shutil.which("systemctl") is None:
            raise RuntimeError("Service restart is available from the systemd Pi deployment only")
        self.pi_microphone.stop()
        self._clear_pi_results()

        def restart() -> None:
            # Let the HTTP response leave the socket before systemd stops this
            # process. The service unit's Restart=on-failure brings it back on
            # the same bind address and port.
            threading.Event().wait(0.25)
            subprocess.run(
                ["systemctl", "--user", "restart", "du-me4.service"],
                check=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

        threading.Thread(target=restart, name="du-me-4-service-restart", daemon=True).start()

    def pop_pi_microphone_result(self) -> dict[str, Any] | None:
        if self.config.pi_service_url:
            result = self._pi_request("/api/pi-mic/result")
            value = result.get("result")
            return value if isinstance(value, dict) else None
        try:
            result = self._pi_mic_results.get_nowait()
            if result.get("error") == self._pi_turn_error:
                self._pi_turn_error = None
            return result
        except Empty:
            return None

    def play_pi_audio(self, wav_bytes: bytes, device: object) -> dict[str, object]:
        selected = None if device in (None, "", "default") else device
        if isinstance(selected, str) and selected.isdigit():
            selected = int(selected)
        if self.config.pi_service_url:
            return dict(self._pi_audio_request(wav_bytes, selected))

        with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
            duration_s = wav.getnframes() / max(1, wav.getframerate())
        threading.Thread(
            target=play_wav_on_device,
            args=(wav_bytes, selected),
            name="du-me-4-pi-speaker",
            daemon=True,
        ).start()
        return {"ok": True, "device": selected, "duration_s": duration_s}

    def _process_pi_audio_frame(self, frame: bytes) -> None:
        # VAD must stay on the capture worker and finish within one audio
        # callback interval.  ASR, the agent, and TTS can take seconds, so a
        # blocking call here used to fill the bounded frame queue and drop
        # spoken audio while the previous turn was still being processed.
        partial_snapshot: tuple[bytes, int] | None = None
        partial_fallback = ""
        with self._pi_vad_lock:
            was_active = self.pipeline.vad.active
            segment = self.pipeline.vad.feed(frame)
            if self.pipeline.vad.active:
                with self._pi_partial_lock:
                    if not was_active:
                        self._pi_partial_frames = [frame]
                    else:
                        self._pi_partial_frames.append(frame)
                    duration_ms = len(self._pi_partial_frames) * self.config.frame_ms
                    if duration_ms >= 2_000 and not self._pi_partial_busy:
                        self._pi_partial_busy = True
                        window_frames = self._pi_partial_frames[-min(len(self._pi_partial_frames), 350) :]
                        partial_snapshot = (b"".join(window_frames), self._pi_partial_generation)
            elif segment is not None:
                # Keep the latest rolling transcript before clearing the
                # partial buffer. Final ASR can legitimately return empty for
                # a noisy tail even though the browser already displayed a
                # usable partial phrase.
                with self._pi_partial_lock:
                    partial_fallback = self._pi_partial_transcript.strip()
                self._reset_pi_partial_locked()
        if segment is not None:
            threading.Thread(
                target=self._process_pi_segment,
                args=(segment, partial_fallback),
                name="du-me-4-pi-turn",
                daemon=True,
            ).start()
        if partial_snapshot is not None:
            threading.Thread(
                target=self._process_pi_partial,
                args=partial_snapshot,
                name="du-me-4-pi-partial-asr",
                daemon=True,
            ).start()

    def _process_pi_partial(self, pcm16: bytes, generation: int) -> None:
        try:
            transcript = self.pipeline.try_transcribe_audio(pcm16, self.config.sample_rate)
            if transcript:
                with self._pi_partial_lock:
                    if generation == self._pi_partial_generation:
                        self._pi_partial_transcript = transcript
        finally:
            with self._pi_partial_lock:
                self._pi_partial_busy = False

    def _reset_pi_partial_locked(self) -> None:
        self._pi_partial_generation += 1
        self._pi_partial_frames = []
        self._pi_partial_transcript = ""
        self._pi_partial_busy = False

    def _reset_pi_partial(self) -> None:
        with self._pi_partial_lock:
            self._reset_pi_partial_locked()

    def _process_pi_segment(self, segment: Any, partial_fallback: str = "") -> None:
        try:
            self._pi_turn_error = None
            with self._tts_lock:
                response = self.pipeline.process_segment(segment)
                if response is not None:
                    self._queue_pi_result(self._payload(response))
                elif partial_fallback:
                    self._queue_pi_result({
                        "ok": True,
                        "input_mode": "voice",
                        "transcript": partial_fallback,
                        "response": "",
                        "audio_wav": None,
                        "partial_fallback": True,
                    })
        except Exception as exc:
            message = sanitize_user_response(f"Voice pipeline failed: {exc}")
            self._pi_turn_error = message
            self._queue_pi_result({
                "ok": False,
                "input_mode": "voice",
                "transcript": partial_fallback,
                "response": "",
                "audio_wav": None,
                "error": message,
            })

    def _queue_pi_result(self, result: dict[str, Any]) -> None:
        result["input_source"] = "pi"
        try:
            self._pi_mic_results.put_nowait(result)
        except Full:
            try:
                self._pi_mic_results.get_nowait()
            except Empty:
                pass
            try:
                self._pi_mic_results.put_nowait(result)
            except Full:
                pass

    def _clear_pi_results(self) -> None:
        while True:
            try:
                self._pi_mic_results.get_nowait()
            except Empty:
                return

    def synthesize_speech(self, text: str) -> dict[str, Any]:
        """Synthesize a text-task response for automatic browser playback."""

        value = text.strip()
        if not value:
            raise ValueError("speech text must not be empty")
        with self._tts_lock:
            self.tts.speak(value)
            wav = self.tts_output.pop()
        if not wav:
            raise RuntimeError("TTS returned no audio")
        encoded = base64.b64encode(wav).decode("ascii")
        return {"ok": True, "audio_wav": f"data:audio/wav;base64,{encoded}"}

    def health(self) -> dict[str, Any]:
        fallback_provider = self.config.asr_fallback_provider.strip().lower()
        return {
            "ok": True,
            "brand": DU_ME_4_NAME,
            "pronunciation": DU_ME_4_PRONUNCIATION,
            "backend": "ME4 app-server",
            "persona": "formal, informative, English/Tagalog/Filipino/Taglish",
            "capabilities": [
                "text",
                "voice",
                "laptop_microphone",
                "pi_microphone",
                "full_duplex_barge_in",
                "background_tasks",
                "multi_agent",
                "automatic_rag",
                "short_term_web_cache",
                "long_term_memory",
                "web_search",
                "github_pages_plan_and_publish",
                "mcp_resources_tools_prompts",
                "read_only_memory_sql",
                "market_quotes",
                "workspace_code_and_test_tools",
                "project_scoped_working_directory",
            ],
            "model": self.config.model,
            "permissions": self.permission_settings(),
            "text_endpoint": self.config.vllm_base_url,
            "asr_endpoint": self.config.asr_base_url,
            "asr_selection": {
                "mode": self._asr_mode,
                "policy": "single selected provider; no automatic fallback",
                "gemini_model": self.config.asr_gemini_model,
                "gemini_key_configured": bool(os.getenv(self.config.asr_gemini_api_key_env)),
                "whisper_endpoint": self.config.asr_fallback_base_url
                if fallback_provider == "whisper"
                else None,
                "whisper_model": self.config.asr_fallback_model,
                "local_device": self.config.asr_fallback_device,
            },
            "layers": self.layers(),
            "tts_endpoint": self.config.tts_base_url,
            "tts_model": self.config.tts_model,
            "tts_voice": self.config.tts_voice,
            "workspace": self.workspace_state(),
        }

    def permission_settings(self) -> dict[str, Any]:
        current = self.config.permission_mode
        if current not in PERMISSION_MODES:
            current = DEFAULT_PERMISSION_MODE
        return {"current": current, "choices": PERMISSION_CHOICES}

    def set_permission_mode(self, mode: object) -> dict[str, Any]:
        selected = str(mode or DEFAULT_PERMISSION_MODE).strip().lower()
        if selected not in PERMISSION_MODES:
            raise ValueError("permission level must be full_access, workspace_write, or read_only")
        if selected != self.config.permission_mode:
            self._rebind_agent(replace(self.config, permission_mode=selected))
        return self.permission_settings()

    def reset(self) -> None:
        # Keep the shared app-server client alive, but discard the primary
        # provider conversation so a New conversation cannot inherit old facts.
        reset_conversation = getattr(self.agent, "reset_conversation", None)
        if callable(reset_conversation):
            reset_conversation()
        # Background workers use isolated CodexSession instances, so this does
        # not interrupt them. New-chat clears queued UI tasks; completed/running
        # background work remains safe and is still visible as its own task.
        self.pi_microphone.stop()
        self._clear_pi_results()
        self.tasks.reset()
        self.pipeline.vad.reset()
        self.tts_output.pop()

    def _payload(self, result: PipelineResponse) -> dict[str, Any]:
        wav = self.tts_output.pop()
        audio_wav = None
        if wav:
            encoded = base64.b64encode(wav).decode("ascii")
            audio_wav = f"data:audio/wav;base64,{encoded}"
        return {
            "ok": True,
            "input_mode": result.input_mode,
            "transcript": result.transcript,
            "response": result.response,
            "audio_wav": audio_wav,
        }


class CodexWebHandler(BaseHTTPRequestHandler):
    runtime: WebRuntime

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/" or parsed.path == "/index.html":
            self._send_html(DUME_INDEX_HTML)
            return
        if parsed.path == "/api/health":
            self._send_json(HTTPStatus.OK, self.runtime.health())
            return
        if parsed.path == "/api/layers":
            self._send_json(HTTPStatus.OK, self.runtime.layers())
            return
        if parsed.path == "/api/permissions":
            self._send_json(HTTPStatus.OK, {"ok": True, **self.runtime.permission_settings()})
            return
        if parsed.path == "/api/vad":
            self._send_json(HTTPStatus.OK, self.runtime.vad_settings())
            return
        if parsed.path in {"/api/layers/setup", "/api/layer-setup"}:
            layer = parse_qs(parsed.query).get("layer", [""])[0]
            try:
                self._send_json(HTTPStatus.OK, self.runtime.layer_setup(layer))
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
            return
        if parsed.path == "/api/mcp":
            self._send_json(HTTPStatus.OK, {"ok": True, **self.runtime.mcp.manifest()})
            return
        if parsed.path == "/api/tasks":
            task_id = parse_qs(parsed.query).get("id", [None])[0]
            if task_id:
                result = self.runtime.tasks.get(task_id)
                if result is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Task not found"})
                else:
                    self._send_json(HTTPStatus.OK, {"ok": True, "task": result})
            else:
                self._send_json(HTTPStatus.OK, {"ok": True, "tasks": self.runtime.tasks.list()})
            return
        if parsed.path == "/api/workspace":
            browse = parse_qs(parsed.query).get("path", [None])[0]
            try:
                self._send_json(HTTPStatus.OK, {"ok": True, "workspace": self.runtime.workspace_state(browse)})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
            return
        if parsed.path == "/api/workspace/file":
            path = parse_qs(parsed.query).get("path", [""])[0]
            try:
                self._send_json(HTTPStatus.OK, {"ok": True, "file": self.runtime.workspace_file(path)})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
            return
        if parsed.path == "/api/pi-mic/devices":
            try:
                devices = self.runtime.pi_microphone_devices()
                self._send_json(HTTPStatus.OK, {"ok": True, "devices": devices})
            except Exception as exc:
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {"ok": False, "error": sanitize_user_response(str(exc)), "devices": []},
                )
            return
        if parsed.path == "/api/pi-audio/devices":
            try:
                devices = self.runtime.pi_audio_devices()
                self._send_json(HTTPStatus.OK, {"ok": True, "devices": devices})
            except Exception as exc:
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {
                        "ok": False,
                        "error": sanitize_user_response(str(exc)),
                        "devices": {"inputs": [], "outputs": []},
                    },
                )
            return
        if parsed.path == "/api/pi-mic/state":
            self._send_json(HTTPStatus.OK, {"ok": True, "state": self.runtime.pi_microphone_status()})
            return
        if parsed.path == "/api/pi-mic/result":
            self._send_json(HTTPStatus.OK, {"ok": True, "result": self.runtime.pop_pi_microphone_result()})
            return
        if parsed.path == "/api/market":
            symbol = parse_qs(parsed.query).get("symbol", ["PSE:GCASH"])[0]
            try:
                result = get_stock_quote(symbol)
                status = HTTPStatus.OK if result.get("ok") else HTTPStatus.BAD_GATEWAY
            except ValueError as exc:
                result = {"ok": False, "error": str(exc)}
                status = HTTPStatus.BAD_REQUEST
            self._send_json(status, result)
            return
        if parsed.path == "/api/search":
            query = parse_qs(parsed.query).get("q", [""])[0]
            try:
                result = self.runtime.tasks.web_search.search(query)
                status = HTTPStatus.OK
            except ValueError as exc:
                result = {"ok": False, "error": str(exc), "results": []}
                status = HTTPStatus.BAD_REQUEST
            self._send_json(status, result)
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        length_header = self.headers.get("Content-Length", "")
        try:
            length = int(length_header)
        except ValueError:
            length = -1
        if length < 0 or length > 12 * 1024 * 1024:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"ok": False, "error": "Request is too large"})
            return
        body = self.rfile.read(length)
        try:
            parsed = urlparse(self.path)
            if parsed.path == "/api/chat":
                request = json.loads(body.decode("utf-8"))
                text = request.get("text", "") if isinstance(request, dict) else ""
                background = request.get("background") if isinstance(request, dict) else None
                rag = request.get("rag") if isinstance(request, dict) else None
                team = request.get("team") if isinstance(request, dict) else None
                result = self.runtime.queue_text(text, background=background, rag=rag, team=team)
                self._send_json(HTTPStatus.ACCEPTED, {"ok": True, "task": result})
                return
            if parsed.path == "/api/workspace":
                request_payload = json.loads(body.decode("utf-8")) if body else {}
                path = request_payload.get("path", ".") if isinstance(request_payload, dict) else "."
                result = self.runtime.set_workspace_root(str(path))
                self._send_json(HTTPStatus.OK, {"ok": True, "workspace": result})
                return
            if parsed.path == "/api/mcp":
                request = json.loads(body.decode("utf-8"))
                if not isinstance(request, dict):
                    raise ValueError("MCP request must be a JSON object")
                result = self.runtime.mcp.handle(request)
                self._send_json(HTTPStatus.OK, result)
                return
            if parsed.path == "/api/layers":
                request_payload = json.loads(body.decode("utf-8")) if body else {}
                if not isinstance(request_payload, dict):
                    raise ValueError("layer selection must be a JSON object")
                result = self.runtime.set_layers(request_payload)
                self._send_json(HTTPStatus.OK, result)
                return
            if parsed.path == "/api/permissions":
                request_payload = json.loads(body.decode("utf-8")) if body else {}
                if not isinstance(request_payload, dict):
                    raise ValueError("permission settings must be a JSON object")
                result = self.runtime.set_permission_mode(request_payload.get("mode"))
                self._send_json(HTTPStatus.OK, {"ok": True, **result})
                return
            if parsed.path == "/api/vad":
                request_payload = json.loads(body.decode("utf-8")) if body else {}
                if not isinstance(request_payload, dict):
                    raise ValueError("VAD settings must be a JSON object")
                result = self.runtime.set_vad_settings(request_payload)
                self._send_json(HTTPStatus.OK, result)
                return
            if parsed.path in {"/api/layers/setup", "/api/layer-setup"}:
                request_payload = json.loads(body.decode("utf-8")) if body else {}
                if not isinstance(request_payload, dict):
                    raise ValueError("layer model setup must be a JSON object")
                result = self.runtime.add_layer_model(request_payload)
                self._send_json(HTTPStatus.OK, result)
                return
            if parsed.path == "/api/speech":
                request = json.loads(body.decode("utf-8"))
                text = request.get("text", "") if isinstance(request, dict) else ""
                result = self.runtime.synthesize_speech(text)
                self._send_json(HTTPStatus.OK, result)
                return
            if parsed.path == "/api/github/pages":
                request_payload = json.loads(body.decode("utf-8"))
                if not isinstance(request_payload, dict):
                    raise ValueError("GitHub Pages request must be a JSON object")
                root = Path(str(request_payload.get("root", "agent_workspace")))
                if not root.is_absolute():
                    root = self.runtime.workspace.root / root
                root = root.resolve()
                try:
                    root.relative_to(self.runtime.workspace.root)
                except ValueError as exc:
                    raise ValueError("github_pages_root_must_stay_inside_workspace") from exc
                result = self.runtime.tasks.publisher.publish(
                    root,
                    str(request_payload.get("owner", "")),
                    str(request_payload.get("repository", "")),
                    branch=str(request_payload.get("branch", "main")),
                    confirm=bool(request_payload.get("confirm", False)),
                )
                self._send_json(HTTPStatus.OK, result)
                return
            if parsed.path == "/api/pi-mic/start":
                request_payload = json.loads(body.decode("utf-8")) if body else {}
                device = request_payload.get("device") if isinstance(request_payload, dict) else None
                result = self.runtime.start_pi_microphone(device)
                self._send_json(HTTPStatus.OK, {"ok": True, "state": result})
                return
            if parsed.path == "/api/pi-mic/stop":
                result = self.runtime.stop_pi_microphone()
                self._send_json(HTTPStatus.OK, {"ok": True, "state": result})
                return
            if parsed.path == "/api/pi-audio/play":
                device = self.headers.get("X-Audio-Device", "")
                result = self.runtime.play_pi_audio(body, device)
                self._send_json(HTTPStatus.OK, result)
                return
            if parsed.path == "/api/restart":
                self.runtime.request_service_restart()
                self._send_json(HTTPStatus.ACCEPTED, {"ok": True, "restarting": True})
                return
            if parsed.path == "/api/voice/transcribe":
                input_rate = int(self.headers.get("X-Sample-Rate", str(self.runtime.config.sample_rate)))
                result = self.runtime.transcribe_voice(body, input_rate)
                self._send_json(HTTPStatus.OK, result)
                return
            if parsed.path == "/api/voice":
                input_rate = int(self.headers.get("X-Sample-Rate", str(self.runtime.config.sample_rate)))
                result = self.runtime.submit_voice(body, input_rate)
                self._send_json(HTTPStatus.OK, result)
                return
            if parsed.path == "/api/voice/partial":
                input_rate = int(self.headers.get("X-Sample-Rate", str(self.runtime.config.sample_rate)))
                result = self.runtime.transcribe_partial_voice(body, input_rate)
                self._send_json(HTTPStatus.OK, result)
                return
            if parsed.path == "/api/reset":
                self.runtime.reset()
                self._send_json(HTTPStatus.OK, {"ok": True})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
        except Exception as exc:  # Provider and audio failures belong in the UI.
            message = sanitize_user_response(f"Provider request failed: {exc}")
            self._send_json(HTTPStatus.BAD_GATEWAY, {"ok": False, "error": message})

    def log_message(self, format: str, *args: object) -> None:
        # Keep the local server quiet; provider errors are returned to the UI.
        del format, args

    def _send_html(self, body: str) -> None:
        encoded = body.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


def create_server(config: VoiceConfig, host: str = "127.0.0.1", port: int = 8130) -> ThreadingHTTPServer:
    runtime = WebRuntime(config)

    class Handler(CodexWebHandler):
        pass

    Handler.runtime = runtime
    server = ThreadingHTTPServer((host, port), Handler)
    # Keep the runtime reachable for orderly shutdown in embedding hosts and
    # tests; the HTTP handler remains the only public request surface.
    server.runtime = runtime  # type: ignore[attr-defined]
    return server


def main() -> int:
    parser = argparse.ArgumentParser(description="DU-ME 4 browser interface for Qwen Voice")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8130)
    args = parser.parse_args()
    config = VoiceConfig.from_environment()
    server = create_server(config, host=args.host, port=args.port)
    print(f"DU-ME 4 web UI: http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        return 0
    finally:
        server.server_close()
    return 0


INDEX_HTML = r'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ME4 · Qwen Voice</title>
  <style>
    :root { color-scheme: dark; font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; --bg:#171717; --panel:#202020; --panel-2:#242424; --line:#343434; --muted:#9b9b9b; --text:#ececec; --blue:#5ea7ff; --blue-2:#1f6feb; }
    * { box-sizing: border-box; }
    body { margin: 0; min-height: 100vh; background: var(--bg); color: var(--text); }
    button, textarea { font: inherit; }
    button { color: inherit; }
    .app { display: flex; min-height: 100vh; }
    .sidebar { width: 264px; flex: 0 0 264px; display: flex; flex-direction: column; gap: 20px; padding: 14px; background: #101010; border-right: 1px solid #292929; }
    .brand-row { display: flex; align-items: center; gap: 10px; padding: 4px 8px 8px; }
    .brand-mark { display: grid; place-items: center; width: 28px; height: 28px; border-radius: 9px; background: linear-gradient(135deg, #6cc5ff, #356cff); color: #06111f; font-weight: 900; }
    .brand { font-weight: 700; letter-spacing: -.02em; }
    .new-chat { display: flex; align-items: center; gap: 9px; width: 100%; padding: 11px 12px; border: 1px solid #3a3a3a; border-radius: 9px; background: #1b1b1b; cursor: pointer; text-align: left; }
    .new-chat:hover, .nav-item:hover, .prompt-card:hover { background: #292929; }
    .plus { font-size: 20px; line-height: 14px; color: #bdbdbd; }
    .section-label { margin: 4px 8px 6px; color: #777; font-size: 11px; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; }
    .nav { display: grid; gap: 3px; }
    .nav-item { display: flex; align-items: center; gap: 10px; padding: 9px 10px; border-radius: 8px; color: #c9c9c9; font-size: 14px; cursor: default; }
    .nav-item.active { background: #292929; color: #fff; }
    .nav-icon { width: 18px; color: #8e8e8e; text-align: center; }
    .project-card { margin-top: auto; padding: 13px; border: 1px solid #303030; border-radius: 10px; background: #191919; }
    .project-title { color: #ddd; font-size: 13px; font-weight: 650; }
    .project-path { margin-top: 5px; overflow: hidden; color: #7c7c7c; font: 11px ui-monospace, SFMono-Regular, Consolas, monospace; text-overflow: ellipsis; white-space: nowrap; }
    .runtime { display: flex; align-items: center; gap: 7px; margin-top: 12px; color: #8a8a8a; font-size: 11px; }
    .dot { width: 7px; height: 7px; border-radius: 50%; background: #48c774; box-shadow: 0 0 0 3px rgba(72,199,116,.12); }
    .workspace { min-width: 0; flex: 1; display: flex; flex-direction: column; }
    .topbar { display: flex; align-items: center; justify-content: space-between; min-height: 58px; padding: 0 22px; border-bottom: 1px solid #292929; background: rgba(23,23,23,.94); }
    .breadcrumbs { display: flex; align-items: center; gap: 9px; color: #949494; font-size: 14px; }
    .breadcrumbs strong { color: #e6e6e6; font-weight: 600; }
    .model-pill { display: flex; align-items: center; gap: 8px; padding: 7px 10px; border: 1px solid #373737; border-radius: 8px; color: #c9c9c9; font-size: 12px; }
    .model-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--blue); }
    .content { width: min(980px, 100%); flex: 1; display: flex; flex-direction: column; margin: 0 auto; padding: 0 24px; }
    #conversation { flex: 1; overflow-y: auto; padding: 42px 0 24px; }
    .welcome { max-width: 720px; margin: 9vh auto 0; text-align: center; }
    .welcome-mark { display: grid; place-items: center; width: 54px; height: 54px; margin: 0 auto 20px; border: 1px solid #3b5c83; border-radius: 17px; background: #1a2a40; color: #83c7ff; font-size: 26px; box-shadow: 0 8px 30px rgba(0,0,0,.24); }
    .welcome h1 { margin: 0; color: #f2f2f2; font-size: clamp(26px, 4vw, 36px); letter-spacing: -.04em; }
    .welcome p { margin: 12px auto 28px; color: #9a9a9a; font-size: 14px; line-height: 1.6; }
    .prompt-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; text-align: left; }
    .prompt-card { min-height: 86px; padding: 13px; border: 1px solid #363636; border-radius: 10px; background: #202020; cursor: pointer; text-align: left; }
    .prompt-card strong { display: block; color: #e5e5e5; font-size: 13px; }
    .prompt-card span { display: block; margin-top: 7px; color: #858585; font-size: 12px; line-height: 1.35; }
    .message-row { display: flex; gap: 14px; max-width: 850px; margin: 0 auto 28px; line-height: 1.65; }
    .message-row.user { justify-content: flex-end; }
    .avatar { display: grid; place-items: center; flex: 0 0 28px; width: 28px; height: 28px; margin-top: 2px; border-radius: 8px; color: #111; font-size: 12px; font-weight: 800; }
    .avatar.user { background: #ddd; }
    .avatar.me4 { background: linear-gradient(135deg, #6cc5ff, #356cff); }
    .message-body { min-width: 0; white-space: pre-wrap; overflow-wrap: anywhere; }
    .message-row.user .message-body { max-width: 78%; padding: 10px 14px; border-radius: 14px; background: #2f2f2f; }
    .message-meta { margin-bottom: 3px; color: #8c8c8c; font-size: 12px; }
    .message-error { color: #ff9c9c; }
    .composer-area { padding: 8px 0 22px; }
    .composer { position: relative; display: flex; align-items: flex-end; gap: 8px; padding: 9px; border: 1px solid #484848; border-radius: 15px; background: #202020; box-shadow: 0 10px 35px rgba(0,0,0,.18); }
    textarea { min-height: 25px; max-height: 170px; flex: 1; resize: none; border: 0; outline: 0; background: transparent; color: var(--text); padding: 8px 7px; line-height: 1.45; }
    textarea::placeholder { color: #777; }
    .icon-button { display: grid; place-items: center; width: 36px; height: 36px; padding: 0; border: 0; border-radius: 9px; background: transparent; color: #a8a8a8; cursor: pointer; }
    .icon-button:hover { background: #303030; color: #fff; }
    .send-button { display: grid; place-items: center; width: 36px; height: 36px; padding: 0; border: 0; border-radius: 10px; background: #f2f2f2; color: #161616; cursor: pointer; font-weight: 800; }
    .send-button:hover { background: #fff; }
    .send-button:disabled, .icon-button:disabled { opacity: .45; cursor: wait; }
    .recording { background: #e96d77 !important; color: #24070b !important; }
    .composer-footer { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin: 9px 4px 0; color: #777; font-size: 11px; }
    #status { min-height: 16px; }
    .shortcut { color: #626262; }
    @media (max-width: 760px) { .sidebar { position: fixed; z-index: 3; inset: 0 auto 0 0; transform: translateX(-100%); transition: transform .2s ease; } .sidebar.open { transform: translateX(0); } .topbar { padding: 0 14px; } .content { padding: 0 14px; } .prompt-grid { grid-template-columns: 1fr; } .mobile-menu { display: grid !important; } }
    .mobile-menu { display: none; }
  </style>
</head>
<body>
  <div class="app">
    <aside class="sidebar" id="sidebar">
      <div class="brand-row"><div class="brand-mark">✦</div><div class="brand">ME4</div></div>
      <button class="new-chat" id="new-chat"><span class="plus">＋</span><span>New chat</span></button>
      <div><div class="section-label">Workspace</div><div class="nav"><div class="nav-item active"><span class="nav-icon">⌘</span><span>Qwen Voice</span></div><div class="nav-item"><span class="nav-icon">▱</span><span>Files & tools</span></div><div class="nav-item"><span class="nav-icon">◷</span><span>Activity</span></div></div></div>
      <div class="project-card"><div class="project-title">AI 231 · ME4 Voice</div><div class="project-path">me4-qwen-voice-dev</div><div class="runtime"><span class="dot"></span><span>Local runtime</span></div></div>
    </aside>
    <section class="workspace">
      <header class="topbar">
        <div class="breadcrumbs"><button class="icon-button mobile-menu" id="menu" aria-label="Open navigation">☰</button><span>ME4</span><span>/</span><strong>Qwen Voice</strong></div>
        <div class="model-pill"><span class="model-dot"></span><span>Qwen3.8 · vLLM</span><span id="health">checking</span></div>
      </header>
      <div class="content">
        <section id="conversation" aria-live="polite">
          <div class="welcome" id="welcome">
            <div class="welcome-mark">✦</div>
            <h1>What are we building?</h1>
            <p>Ask ME4 to inspect the workspace, plan a change, or work through a task. Text and microphone turns share the same native ME4 session.</p>
            <div class="prompt-grid">
              <button class="prompt-card" data-prompt="Inspect this repository and summarize its current architecture."><strong>Inspect the repo</strong><span>Understand the current ME4 and Qwen layers.</span></button>
              <button class="prompt-card" data-prompt="Plan the next implementation step for this project."><strong>Plan a change</strong><span>Turn an idea into a concrete coding plan.</span></button>
              <button class="prompt-card" data-prompt="Show me the current provider and audio status."><strong>Check runtime</strong><span>Review the model, ASR, TTS, and voice path.</span></button>
            </div>
          </div>
        </section>
        <div class="composer-area">
          <form id="chat-form" class="composer">
            <button type="button" class="icon-button" id="record" aria-label="Record microphone">◉</button>
            <textarea id="prompt" rows="1" autocomplete="off" placeholder="Message ME4…"></textarea>
            <button type="submit" class="send-button" id="send" aria-label="Send message">↑</button>
          </form>
          <div class="composer-footer"><span id="status"></span><span class="shortcut">Enter to send · Shift+Enter for a new line</span></div>
        </div>
      </div>
    </section>
  </div>
  <script>
    const conversation = document.getElementById('conversation');
    const welcome = document.getElementById('welcome');
    const form = document.getElementById('chat-form');
    const prompt = document.getElementById('prompt');
    const send = document.getElementById('send');
    const record = document.getElementById('record');
    const status = document.getElementById('status');
    const health = document.getElementById('health');
    const sidebar = document.getElementById('sidebar');
    let recording = false;
    let audioContext = null;
    let source = null;
    let processor = null;
    let stream = null;
    let audioChunks = [];

    function addMessage(kind, text) {
      if (welcome) welcome.style.display = 'none';
      const row = document.createElement('div');
      row.className = `message-row ${kind}`;
      const avatar = document.createElement('div');
      avatar.className = `avatar ${kind}`;
      avatar.textContent = kind === 'user' ? 'You' : '✦';
      const body = document.createElement('div');
      body.className = 'message-body';
      const meta = document.createElement('div');
      meta.className = 'message-meta';
      meta.textContent = kind === 'user' ? 'You' : 'ME4';
      body.append(meta);
      const content = document.createElement('div');
      content.textContent = text;
      body.append(content);
      if (kind === 'user') { row.append(body, avatar); } else { row.append(avatar, body); }
      conversation.appendChild(row);
      row.scrollIntoView({ behavior: 'smooth', block: 'end' });
    }

    function addError(text) {
      if (welcome) welcome.style.display = 'none';
      const row = document.createElement('div');
      row.className = 'message-row me4';
      const avatar = document.createElement('div'); avatar.className = 'avatar me4'; avatar.textContent = '!';
      const body = document.createElement('div'); body.className = 'message-body message-error'; body.textContent = text;
      row.append(avatar, body); conversation.appendChild(row); row.scrollIntoView({behavior:'smooth', block:'end'});
    }

    function playAudio(data) { if (data) { const audio = new Audio(data); audio.play().catch(() => {}); } }

    async function sendText(text) {
      const value = text.trim(); if (!value) return;
      addMessage('user', value); prompt.value = ''; resizePrompt(); send.disabled = true; record.disabled = true; status.textContent = 'Working…';
      try {
        const response = await fetch('/api/chat', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({text: value}) });
        const data = await response.json(); if (!data.ok) throw new Error(data.error || 'Request failed');
        addMessage('me4', data.response); playAudio(data.audio_wav); status.textContent = '';
      } catch (error) { addError(error.message); status.textContent = 'Provider request failed'; }
      finally { send.disabled = false; record.disabled = false; prompt.focus(); }
    }

    form.addEventListener('submit', event => { event.preventDefault(); sendText(prompt.value); });
    prompt.addEventListener('keydown', event => { if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); form.requestSubmit(); } });
    prompt.addEventListener('input', resizePrompt);
    function resizePrompt() { prompt.style.height = 'auto'; prompt.style.height = `${Math.min(prompt.scrollHeight, 170)}px`; }

    document.querySelectorAll('.prompt-card').forEach(card => card.addEventListener('click', () => { prompt.value = card.dataset.prompt; resizePrompt(); prompt.focus(); }));
    document.getElementById('menu').addEventListener('click', () => sidebar.classList.toggle('open'));
    document.getElementById('new-chat').addEventListener('click', async () => {
      try { await fetch('/api/reset', {method:'POST', headers:{'Content-Length':'0'}}); } catch (_) {}
      window.location.reload();
    });

    function floatToPcm(input) { const output = new Int16Array(input.length); for (let i = 0; i < input.length; i++) { const sample = Math.max(-1, Math.min(1, input[i])); output[i] = sample < 0 ? sample * 32768 : sample * 32767; } return output; }
    async function startRecording() {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true }); audioContext = new AudioContext({ sampleRate: 16000 }); source = audioContext.createMediaStreamSource(stream); processor = audioContext.createScriptProcessor(4096, 1, 1); audioChunks = [];
      processor.onaudioprocess = event => audioChunks.push(floatToPcm(event.inputBuffer.getChannelData(0))); source.connect(processor); processor.connect(audioContext.destination); recording = true; record.textContent = '■'; record.classList.add('recording'); status.textContent = 'Listening…';
    }
    async function stopRecording() {
      const sampleRate = audioContext.sampleRate; processor.disconnect(); source.disconnect(); stream.getTracks().forEach(track => track.stop()); await audioContext.close(); const length = audioChunks.reduce((sum, chunk) => sum + chunk.length, 0); const pcm = new Int16Array(length); let offset = 0; for (const chunk of audioChunks) { pcm.set(chunk, offset); offset += chunk.length; }
      recording = false; record.textContent = '◉'; record.classList.remove('recording'); status.textContent = 'Transcribing…';
      try { const response = await fetch('/api/voice', {method:'POST', headers:{'Content-Type':'application/octet-stream', 'X-Sample-Rate':String(sampleRate)}, body:pcm.buffer}); const data = await response.json(); if (!data.ok) throw new Error(data.error || 'Voice request failed'); if (data.transcript) addMessage('user', data.transcript); if (data.response) addMessage('me4', data.response); playAudio(data.audio_wav); status.textContent = data.transcript ? '' : 'No speech detected'; }
      catch (error) { addError(error.message); status.textContent = 'Voice request failed'; }
    }
    record.addEventListener('click', async () => { try { if (recording) await stopRecording(); else await startRecording(); } catch (error) { recording = false; record.textContent = '◉'; record.classList.remove('recording'); status.textContent = error.message; } });
    fetch('/api/health').then(response => response.json()).then(data => { health.textContent = data.ok ? 'ready' : 'offline'; }).catch(() => { health.textContent = 'offline'; });
  </script>
</body>
</html>'''

# The older inline template above is retained only for source compatibility.
# The served UI is the DU-ME 4 presentation layer and uses the task endpoints.
INDEX_HTML = DUME_INDEX_HTML


if __name__ == "__main__":
    raise SystemExit(main())
