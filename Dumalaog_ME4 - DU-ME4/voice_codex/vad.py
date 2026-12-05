from __future__ import annotations

import math
import struct
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class VadConfig:
    sample_rate: int = 16_000
    frame_ms: int = 20
    start_rms: float = 500.0
    # Fifine's Pi capture has a measured idle floor around RMS 300. Keep the
    # default endpoint above that floor so a spoken turn can finish after the
    # user stops talking instead of remaining active forever.
    stop_rms: float = 360.0
    end_silence_ms: int = 3000
    min_speech_ms: int = 120


@dataclass(frozen=True, slots=True)
class VoiceSegment:
    pcm16: bytes
    sample_rate: int

    @property
    def duration_ms(self) -> int:
        samples = len(self.pcm16) // 2
        return round(samples * 1000 / self.sample_rate)


def pcm16_rms(pcm16: bytes) -> float:
    """Calculate RMS without requiring NumPy on the Raspberry Pi."""

    if len(pcm16) < 2:
        return 0.0
    sample_count = len(pcm16) // 2
    samples = struct.unpack(f"<{sample_count}h", pcm16[: sample_count * 2])
    return math.sqrt(sum(sample * sample for sample in samples) / sample_count)


class EnergyVad:
    """Small deterministic VAD seam used before a production VAD is selected."""

    def __init__(self, config: VadConfig | None = None) -> None:
        self.config = config or VadConfig()
        self._frames: list[bytes] = []
        self._active = False
        self._silence_frames = 0

    @property
    def active(self) -> bool:
        return self._active

    def feed(self, frame: bytes) -> VoiceSegment | None:
        if not frame:
            return None
        level = pcm16_rms(frame)
        if not self._active:
            if level < self.config.start_rms:
                return None
            self._active = True
            self._frames = [frame]
            self._silence_frames = 0
            return None

        self._frames.append(frame)
        frame_is_silent = level < self.config.stop_rms
        self._silence_frames = self._silence_frames + 1 if frame_is_silent else 0
        silence_limit = max(1, math.ceil(self.config.end_silence_ms / self.config.frame_ms))
        if self._silence_frames < silence_limit:
            return None
        return self._finish()

    def flush(self) -> VoiceSegment | None:
        if not self._active:
            return None
        return self._finish()

    def reset(self) -> None:
        self._frames.clear()
        self._active = False
        self._silence_frames = 0

    def _finish(self) -> VoiceSegment | None:
        pcm16 = b"".join(self._frames)
        self.reset()
        segment = VoiceSegment(pcm16=pcm16, sample_rate=self.config.sample_rate)
        if segment.duration_ms < self.config.min_speech_ms:
            return None
        return segment

