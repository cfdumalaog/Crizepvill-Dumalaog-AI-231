from __future__ import annotations

import os
import wave
from dataclasses import dataclass, field
from typing import Protocol
from urllib import request
import json


class Tts(Protocol):
    def speak(self, text: str) -> None:
        ...


@dataclass(slots=True)
class RecordingTts:
    """Test and dry-run sink; it never opens an audio device."""

    texts: list[str] = field(default_factory=list)

    def speak(self, text: str) -> None:
        if text.strip():
            self.texts.append(text)


class NullAudioOutput:
    def play_wav(self, wav_bytes: bytes) -> None:
        del wav_bytes


class SoundDeviceAudioOutput:
    def play_wav(self, wav_bytes: bytes) -> None:
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError("Install sounddevice to enable speaker playback") from exc
        import io

        with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
            frames = wav.readframes(wav.getnframes())
            sd.play(frames, wav.getframerate(), channels=wav.getnchannels(), dtype="int16")
            sd.wait()


@dataclass(slots=True)
class OpenAICompatibleTts:
    """TTS adapter for a Qwen-compatible `/audio/speech` endpoint."""

    base_url: str
    model: str
    voice: str
    api_key_env: str = "VLLM_API_KEY"
    output: object = field(default_factory=SoundDeviceAudioOutput)
    timeout_s: float = 60.0

    def speak(self, text: str) -> None:
        payload = json.dumps(
            {"model": self.model, "input": text, "voice": self.voice, "response_format": "wav"}
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        api_key = os.getenv(self.api_key_env)
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        endpoint = self.base_url.rstrip("/") + "/audio/speech"
        response = request.urlopen(request.Request(endpoint, data=payload, headers=headers), timeout=self.timeout_s)
        self.output.play_wav(response.read())

