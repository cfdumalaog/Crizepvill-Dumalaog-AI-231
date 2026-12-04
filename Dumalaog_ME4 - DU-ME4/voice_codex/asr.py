from __future__ import annotations

import base64
import array
import gc
import io
import json
import os
import re
import sys
import uuid
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
from urllib import request
from urllib.parse import quote

from .local_asr_models import MOONSHINE_SPECS, moonshine_model_root


class Asr(Protocol):
    def transcribe(self, pcm16: bytes, sample_rate: int) -> str:
        ...


_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]")


def sanitize_transcript(text: str, language: str | None = "en") -> str:
    """Keep ASR output bounded to the configured spoken-language context.

    The active voice agent is configured for English/Filipino/Tagalog/Taglish.
    Multilingual Whisper models can hallucinate CJK text from short noise tails;
    an empty turn is safer than submitting an invented prompt to the model.
    ``auto`` remains available for an explicitly multilingual deployment.
    """

    value = " ".join(str(text or "").split()).strip()
    mode = str(language or "auto").strip().lower()
    if value and mode not in {"auto", "multilingual", "zh", "ja", "ko"} and _CJK_RE.search(value):
        return ""
    return value


def pcm16_to_wav(pcm16: bytes, sample_rate: int) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm16)
    return output.getvalue()


@dataclass(slots=True)
class OpenAICompatibleAsr:
    """ASR adapter for Qwen2-Audio's OpenAI-compatible API.

    Qwen2-Audio served by the configured vLLM instance accepts audio as a
    multimodal ``audio_url`` in ``/chat/completions``.  The transcription
    route remains available as an explicit compatibility mode, but using it
    as the default makes this deployment fail with a reset/404 because the
    server is not exposing that legacy route.
    """

    base_url: str
    model: str
    api_key_env: str = "VLLM_API_KEY"
    timeout_s: float = 60.0
    protocol: str = "chat_completions"
    language: str | None = "en"
    prompt: str = (
        "Transcribe the spoken audio exactly. The speaker uses English, Filipino, "
        "Tagalog, or Taglish. Return only the words actually spoken in Latin script. "
        "Do not translate, summarize, or output Chinese, Japanese, Korean, or other "
        "CJK characters. If the audio is silent or unintelligible, return an empty "
        "transcript."
    )
    max_tokens: int = 256

    def transcribe(self, pcm16: bytes, sample_rate: int) -> str:
        wav = pcm16_to_wav(pcm16, sample_rate)
        if self.protocol.strip().lower() not in {"transcriptions", "audio_transcriptions"}:
            text = self._transcribe_chat_audio(wav)
        else:
            text = self._transcribe_legacy(wav)
        return sanitize_transcript(text, self.language)

    def _headers(self, content_type: str) -> dict[str, str]:
        headers = {"Content-Type": content_type}
        api_key = os.getenv(self.api_key_env)
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _transcribe_chat_audio(self, wav: bytes) -> str:
        audio_url = "data:audio/wav;base64," + base64.b64encode(wav).decode("ascii")
        payload = {
            "model": self.model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "audio_url", "audio_url": {"url": audio_url}},
                    {"type": "text", "text": self.prompt},
                ],
            }],
            "temperature": 0,
            "max_tokens": max(1, int(self.max_tokens)),
        }
        body = json.dumps(payload).encode("utf-8")
        endpoint = self.base_url.rstrip("/") + "/chat/completions"
        response = request.urlopen(
            request.Request(
                endpoint,
                data=body,
                headers=self._headers("application/json"),
            ),
            timeout=self.timeout_s,
        )
        return self._extract_text(json.loads(response.read().decode("utf-8")))

    def _transcribe_legacy(self, wav: bytes) -> str:
        boundary = f"----codex-qwen-{uuid.uuid4().hex}"
        body = b"".join(
            (
                (
                    f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n"
                    f"{self.model}\r\n"
                ).encode(),
                (
                    f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
                    "filename=\"turn.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
                ).encode(),
                wav,
                f"\r\n--{boundary}--\r\n".encode(),
            )
        )
        endpoint = self.base_url.rstrip("/") + "/audio/transcriptions"
        response = request.urlopen(
            request.Request(
                endpoint,
                data=body,
                headers=self._headers(f"multipart/form-data; boundary={boundary}"),
            ),
            timeout=self.timeout_s,
        )
        return self._extract_text(json.loads(response.read().decode("utf-8")))

    @staticmethod
    def _extract_text(payload: dict[str, object]) -> str:
        text = payload.get("text") or payload.get("transcript") or ""
        if not text:
            choices = payload.get("choices") or []
            if isinstance(choices, list) and choices:
                message = choices[0].get("message") if isinstance(choices[0], dict) else {}
                content = (message or {}).get("content", "") if isinstance(message, dict) else ""
                if isinstance(content, list):
                    content = " ".join(
                        str(item.get("text") or "")
                        for item in content
                        if isinstance(item, dict)
                    )
                text = content
        if not isinstance(text, str):
            raise RuntimeError("ASR response did not contain a text transcript")
        return text.strip()


@dataclass(slots=True)
class GeminiAsr:
    """Gemini audio-to-text adapter using the public GenerateContent API."""

    base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    model: str = "gemini-3.5-flash-lite"
    api_key_env: str = "GEMINI_API_KEY"
    timeout_s: float = 20.0
    language: str | None = "en"
    prompt: str = (
        "Transcribe the spoken audio exactly. The speaker uses English, Filipino, "
        "Tagalog, or Taglish. Return only the words actually spoken in Latin script. "
        "Do not translate, summarize, or output Chinese, Japanese, Korean, or other "
        "CJK characters. If the audio is silent or unintelligible, return an empty "
        "transcript."
    )
    max_tokens: int = 256

    def transcribe(self, pcm16: bytes, sample_rate: int) -> str:
        api_key = os.getenv(self.api_key_env)
        if not api_key:
            raise RuntimeError(f"{self.api_key_env} is not configured")
        wav = pcm16_to_wav(pcm16, sample_rate)
        payload = {
            "contents": [{
                "parts": [
                    {
                        "inline_data": {
                            "mime_type": "audio/wav",
                            "data": base64.b64encode(wav).decode("ascii"),
                        }
                    },
                    {"text": self.prompt},
                ]
            }],
            "generationConfig": {
                "temperature": 0,
                "maxOutputTokens": max(1, int(self.max_tokens)),
            },
        }
        endpoint = (
            f"{self.base_url.rstrip('/')}/models/"
            f"{quote(self.model, safe='')}:generateContent"
        )
        response = request.urlopen(
            request.Request(
                endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key,
                },
            ),
            timeout=self.timeout_s,
        )
        result = json.loads(response.read().decode("utf-8"))
        text_parts: list[str] = []
        for candidate in result.get("candidates", []) or []:
            content = candidate.get("content", {}) if isinstance(candidate, dict) else {}
            for part in content.get("parts", []) or []:
                if isinstance(part, dict) and part.get("text"):
                    text_parts.append(str(part["text"]))
        return sanitize_transcript(" ".join(text_parts), self.language)


@dataclass(slots=True)
class OpenAIWhisperAsr:
    """OpenAI Whisper ``/audio/transcriptions`` fallback adapter.

    This adapter is intentionally separate from the Qwen multimodal adapter:
    Whisper expects a multipart WAV upload rather than an ``audio_url`` chat
    message. The API key is read only from the protected process environment.
    """

    base_url: str = "https://api.openai.com/v1"
    model: str = "whisper-1"
    api_key_env: str = "OPENAI_API_KEY"
    timeout_s: float = 60.0
    language: str | None = "en"

    def transcribe(self, pcm16: bytes, sample_rate: int) -> str:
        api_key = os.getenv(self.api_key_env)
        if not api_key:
            raise RuntimeError(f"{self.api_key_env} is not configured")
        wav = pcm16_to_wav(pcm16, sample_rate)
        boundary = f"----du-me-4-whisper-{uuid.uuid4().hex}"
        fields = [
            ("model", self.model),
            ("response_format", "json"),
        ]
        if self.language:
            fields.append(("language", self.language))
        body_parts: list[bytes] = []
        for name, value in fields:
            body_parts.append(
                (
                    f"--{boundary}\r\n"
                    f"Content-Disposition: form-data; name=\"{name}\"\r\n\r\n"
                    f"{value}\r\n"
                ).encode("utf-8")
            )
        body_parts.extend(
            (
                (
                    f"--{boundary}\r\n"
                    "Content-Disposition: form-data; name=\"file\"; filename=\"turn.wav\"\r\n"
                    "Content-Type: audio/wav\r\n\r\n"
                ).encode("utf-8"),
                wav,
                f"\r\n--{boundary}--\r\n".encode("utf-8"),
            )
        )
        endpoint = self.base_url.rstrip("/") + "/audio/transcriptions"
        response = request.urlopen(
            request.Request(
                endpoint,
                data=b"".join(body_parts),
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": f"multipart/form-data; boundary={boundary}",
                },
            ),
            timeout=self.timeout_s,
        )
        text = OpenAICompatibleAsr._extract_text(json.loads(response.read().decode("utf-8")))
        return sanitize_transcript(text, self.language)


@dataclass(slots=True)
class FasterWhisperAsr:
    """Local CPU Whisper fallback for Pi deployments."""

    model: str = "base"
    device: str = "cpu"
    compute_type: str = "int8"
    model_download_root: str | None = None
    revision: str | None = None
    local_files_only: bool = True
    language: str | None = "en"
    initial_prompt: str | None = "English, Filipino, Tagalog, or Taglish conversation."
    beam_size: int = 1
    vad_filter: bool = False
    no_speech_threshold: float = 0.6
    log_prob_threshold: float = -1.0
    compression_ratio_threshold: float = 2.4
    _model: Any = field(default=None, init=False, repr=False)

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise RuntimeError("Local faster-whisper is not installed") from exc
            kwargs: dict[str, object] = {
                "device": self.device,
                "compute_type": self.compute_type,
            }
            if self.model_download_root:
                kwargs["download_root"] = self.model_download_root
            try:
                self._model = WhisperModel(
                    self.model,
                    local_files_only=self.local_files_only,
                    revision=self.revision,
                    **kwargs,
                )
            except Exception as exc:
                if self.local_files_only:
                    raise RuntimeError(
                        f"Faster-Whisper {self.model!r} is not installed in the local cache; "
                        "run voice_codex/scripts/prepare_local_asr_models.py first"
                    ) from exc
                raise
        return self._model

    def transcribe(self, pcm16: bytes, sample_rate: int) -> str:
        if sample_rate != 16_000:
            raise RuntimeError(
                f"Local Whisper expects 16000 Hz audio, received {sample_rate} Hz"
            )
        try:
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("Local Whisper requires numpy") from exc
        audio = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        language = None if str(self.language or "").strip().lower() in {"", "auto"} else self.language
        segments, _info = self._get_model().transcribe(
            audio,
            language=language,
            initial_prompt=self.initial_prompt,
            beam_size=max(1, int(self.beam_size)),
            no_speech_threshold=float(self.no_speech_threshold),
            log_prob_threshold=float(self.log_prob_threshold),
            compression_ratio_threshold=float(self.compression_ratio_threshold),
            # The outer EnergyVad already extracts a speech segment. Keeping
            # faster-whisper's second VAD off prevents short or quiet valid
            # turns from being discarded a second time.
            vad_filter=bool(self.vad_filter),
            condition_on_previous_text=False,
        )
        text = " ".join(str(segment.text).strip() for segment in segments).strip()
        # Whisper can legitimately return no text for a short tail, a muted
        # capture, or a segment that contains only room noise. The pipeline
        # treats an empty ASR result as "no speech detected"; it is not a
        # provider outage and should not be rendered as a red error banner.
        return sanitize_transcript(text, self.language)

    def close(self) -> None:
        """Release the native model and its memory before another ASR is selected."""

        model = self._model
        self._model = None
        if model is None:
            return
        close = getattr(model, "close", None)
        if callable(close):
            close()
        del model
        gc.collect()


@dataclass(slots=True)
class MoonshineAsr:
    """Optional on-device Moonshine ASR adapter.

    Moonshine is loaded lazily so the normal ME4 startup path does not download
    a speech model. The first turn after selecting this layer resolves the
    requested model into Moonshine's local cache and keeps the transcriber
    alive for subsequent turns.
    """

    language: str = "en"
    model_arch: str = "small_streaming"
    model_cache_dir: str | None = None
    local_files_only: bool = True
    _transcriber: Any = field(default=None, init=False, repr=False)

    def _get_transcriber(self) -> Any:
        if self._transcriber is not None:
            return self._transcriber
        try:
            from moonshine_voice import ModelArch, Transcriber, get_model_for_language
        except ImportError as exc:
            raise RuntimeError(
                "Moonshine ASR is not installed; install voice_codex/requirements-optional.txt"
            ) from exc

        requested_arch = str(self.model_arch or "small_streaming").strip().upper()
        aliases = {
            "TINY": "TINY_STREAMING",
            "BASE": "BASE_STREAMING",
            "SMALL": "SMALL_STREAMING",
            "MEDIUM": "MEDIUM_STREAMING",
        }
        requested_arch = aliases.get(requested_arch, requested_arch)
        arch = getattr(ModelArch, requested_arch, None)
        if arch is None:
            raise RuntimeError(f"unsupported Moonshine model architecture: {self.model_arch}")

        cache_root = (
            Path(self.model_cache_dir).expanduser()
            if str(self.model_cache_dir or "").strip()
            else None
        )
        if self.local_files_only:
            if cache_root is None:
                from moonshine_voice.download import get_cache_dir

                cache_root = get_cache_dir()
            mode = requested_arch.lower()
            spec = MOONSHINE_SPECS.get(
                "moonshine_tiny" if mode == "tiny_streaming" else "moonshine"
                if mode == "small_streaming"
                else ""
            )
            if spec is None:
                raise RuntimeError(
                    f"unsupported cache-only Moonshine architecture: {self.model_arch}"
                )
            model_root = moonshine_model_root(cache_root, spec.mode)
            missing = [
                name
                for name, expected_size in spec.required_sizes
                if not (model_root / name).is_file()
                or (model_root / name).stat().st_size != expected_size
            ]
            if missing:
                raise RuntimeError(
                    "Moonshine model is not installed or failed its size check: "
                    + ", ".join(missing)
                    + "; run voice_codex/scripts/prepare_local_asr_models.py first"
                )
            model_path, resolved_arch = str(model_root), arch
        else:
            model_path, resolved_arch = get_model_for_language(
                str(self.language or "en").strip().lower() or "en",
                arch,
                cache_root=cache_root,
            )
        self._transcriber = Transcriber(model_path, model_arch=resolved_arch)
        return self._transcriber

    @staticmethod
    def _pcm16_to_float(pcm16: bytes) -> list[float]:
        usable = len(pcm16) - (len(pcm16) % 2)
        if not usable:
            return []
        samples = array.array("h")
        samples.frombytes(pcm16[:usable])
        if sys.byteorder != "little":
            samples.byteswap()
        return [sample / 32768.0 for sample in samples]

    def transcribe(self, pcm16: bytes, sample_rate: int) -> str:
        if sample_rate <= 0:
            raise RuntimeError("Moonshine ASR requires a positive sample rate")
        audio = self._pcm16_to_float(pcm16)
        if not audio:
            return ""
        transcript = self._get_transcriber().transcribe_without_streaming(audio, sample_rate)
        if isinstance(transcript, str):
            text = transcript
        else:
            lines = getattr(transcript, "lines", []) or []
            text = " ".join(str(getattr(line, "text", "")).strip() for line in lines).strip()
        return sanitize_transcript(text, self.language)

    def close(self) -> None:
        if self._transcriber is not None:
            close = getattr(self._transcriber, "close", None)
            if callable(close):
                close()
            self._transcriber = None


@dataclass(slots=True)
class FallbackAsr:
    """Try the private primary ASR, then an explicitly enabled fallback."""

    primary: Asr
    secondary: Asr
    secondary_name: str = "secondary ASR"

    def transcribe(self, pcm16: bytes, sample_rate: int) -> str:
        try:
            return self.primary.transcribe(pcm16, sample_rate)
        except Exception as primary_error:
            try:
                return self.secondary.transcribe(pcm16, sample_rate)
            except Exception as secondary_error:
                raise RuntimeError(
                    f"Primary ASR failed ({primary_error}); "
                    f"{self.secondary_name} failed ({secondary_error})"
                ) from secondary_error

