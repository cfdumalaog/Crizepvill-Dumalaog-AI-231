from __future__ import annotations

import os
import wave
import array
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


def _resample_pcm16(pcm16: bytes, input_rate: int, output_rate: int, channels: int) -> bytes:
    """Linearly resample interleaved signed-16 PCM for a fixed ALSA device rate."""

    usable = len(pcm16) - (len(pcm16) % 2)
    if not usable or input_rate == output_rate or channels <= 0:
        return pcm16[:usable]
    source = array.array("h")
    source.frombytes(pcm16[:usable])
    frame_count = len(source) // channels
    if frame_count <= 1:
        return pcm16[:usable]
    output_count = max(1, round(frame_count * output_rate / input_rate))
    target = array.array("h")
    last = frame_count - 1
    for index in range(output_count):
        position = index * last / max(1, output_count - 1)
        left = int(position)
        right = min(left + 1, last)
        fraction = position - left
        for channel in range(channels):
            left_value = source[left * channels + channel]
            right_value = source[right * channels + channel]
            value = round(left_value + (right_value - left_value) * fraction)
            target.append(max(-32768, min(32767, value)))
    return target.tobytes()


def play_wav_on_device(wav_bytes: bytes, device: int | str | None = None) -> float:
    """Play a WAV through a named PortAudio output and return its duration."""

    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError("Install sounddevice to enable speaker playback") from exc
    import io

    with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
        frames = wav.readframes(wav.getnframes())
        input_rate = wav.getframerate()
        channels = wav.getnchannels()
        duration_s = wav.getnframes() / max(1, input_rate)
        try:
            info = sd.query_devices(device, "output")
            output_rate = max(1, round(float(info.get("default_samplerate", input_rate))))
        except Exception:
            output_rate = input_rate
        frames = _resample_pcm16(frames, input_rate, output_rate, channels)
        # `sd.play()` expects a NumPy array, not the raw bytes returned by
        # `wave.readframes()`.  The Pi web route receives WAV PCM bytes, so
        # use the raw stream API and write those bytes directly.  This keeps
        # playback dependency-light and matches the USB/ALSA path that the
        # Pi's browser audio already uses successfully.
        with sd.RawOutputStream(
            samplerate=output_rate,
            device=device,
            channels=channels,
            dtype="int16",
        ) as stream:
            stream.write(frames)
    return duration_s


class SoundDeviceAudioOutput:
    def play_wav(self, wav_bytes: bytes) -> None:
        play_wav_on_device(wav_bytes)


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

