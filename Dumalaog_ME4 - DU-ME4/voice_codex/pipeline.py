from __future__ import annotations

import threading
from dataclasses import dataclass

from .asr import Asr
from .codex_bridge import TextAgent
from .persona import sanitize_user_response
from .vad import EnergyVad, VoiceSegment
from .tts import Tts


@dataclass(frozen=True, slots=True)
class PipelineResponse:
    input_mode: str
    transcript: str
    response: str


class VoiceCodexPipeline:
    """Connect microphone -> VAD -> ASR -> DU-ME 4 -> TTS, plus direct text."""

    def __init__(self, agent: TextAgent, asr: Asr, tts: Tts, vad: EnergyVad) -> None:
        self.agent = agent
        self.asr = asr
        self.tts = tts
        self.vad = vad
        self._turn_lock = threading.Lock()
        self._asr_lock = threading.Lock()

    def submit_text(self, text: str) -> PipelineResponse:
        prompt = text.strip()
        if not prompt:
            raise ValueError("text input must not be empty")
        return self._run_turn(input_mode="text", transcript=prompt)

    def feed_audio(self, frame: bytes) -> PipelineResponse | None:
        segment = self.vad.feed(frame)
        if segment is None:
            return None
        return self.process_segment(segment)

    def flush_audio(self) -> PipelineResponse | None:
        segment = self.vad.flush()
        return None if segment is None else self.process_segment(segment)

    def process_segment(self, segment: VoiceSegment) -> PipelineResponse | None:
        """Run ASR and the response pipeline for an already-segmented turn.

        Pi capture uses this seam to keep VAD on the real-time audio worker;
        network/model work then runs on a separate turn worker and cannot
        starve the next microphone frames.
        """

        return self._submit_segment(segment)

    def transcribe_audio(self, pcm16: bytes, sample_rate: int) -> str:
        """Transcribe a partial or final audio buffer without running the agent."""

        with self._asr_lock:
            return self.asr.transcribe(pcm16, sample_rate).strip()

    def try_transcribe_audio(self, pcm16: bytes, sample_rate: int) -> str | None:
        """Return a partial transcript without waiting behind final ASR."""

        if not self._asr_lock.acquire(blocking=False):
            return None
        try:
            return self.asr.transcribe(pcm16, sample_rate).strip()
        finally:
            self._asr_lock.release()

    def _submit_segment(self, segment: VoiceSegment) -> PipelineResponse | None:
        transcript = self.transcribe_audio(segment.pcm16, segment.sample_rate)
        if not transcript:
            return None
        return self._run_turn(input_mode="voice", transcript=transcript)

    def _run_turn(self, input_mode: str, transcript: str) -> PipelineResponse:
        with self._turn_lock:
            response = sanitize_user_response(self.agent.run(transcript))
            self.tts.speak(response)
            return PipelineResponse(input_mode=input_mode, transcript=transcript, response=response)

