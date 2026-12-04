import struct

from voice_codex.pipeline import VoiceCodexPipeline
from voice_codex.tts import RecordingTts
from voice_codex.vad import EnergyVad, VadConfig


class FakeAgent:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def run(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return f"done: {prompt}"


class FakeAsr:
    def transcribe(self, pcm16: bytes, sample_rate: int) -> str:
        assert pcm16
        assert sample_rate == 16_000
        return "build the project"


def frame(value: int) -> bytes:
    return struct.pack("<320h", *([value] * 320))


def make_pipeline() -> tuple[VoiceCodexPipeline, FakeAgent, RecordingTts]:
    agent = FakeAgent()
    tts = RecordingTts()
    vad = EnergyVad(VadConfig(start_rms=500, stop_rms=200, end_silence_ms=40, min_speech_ms=40))
    return VoiceCodexPipeline(agent, FakeAsr(), tts, vad), agent, tts


def test_text_input_uses_codex_thread_and_tts() -> None:
    pipeline, agent, tts = make_pipeline()
    result = pipeline.submit_text("list the files")
    assert result.input_mode == "text"
    assert agent.prompts == ["list the files"]
    assert tts.texts == ["done: list the files"]


def test_partial_transcription_does_not_run_agent_or_tts() -> None:
    pipeline, agent, tts = make_pipeline()

    assert pipeline.transcribe_audio(b"\x01\x00" * 320, 16_000) == "build the project"
    assert pipeline.try_transcribe_audio(b"\x01\x00" * 320, 16_000) == "build the project"
    assert agent.prompts == []
    assert tts.texts == []


def test_voice_input_uses_same_agent_after_vad_and_asr() -> None:
    pipeline, agent, tts = make_pipeline()
    assert pipeline.feed_audio(frame(1000)) is None
    assert pipeline.feed_audio(frame(1000)) is None
    assert pipeline.feed_audio(frame(0)) is None
    result = pipeline.feed_audio(frame(0))
    assert result is not None
    assert result.input_mode == "voice"
    assert result.transcript == "build the project"
    assert agent.prompts == ["build the project"]
    assert tts.texts == ["done: build the project"]

