import struct

from voice_codex.vad import EnergyVad, VadConfig, pcm16_rms


def frame(value: int, samples: int = 320) -> bytes:
    return struct.pack(f"<{samples}h", *([value] * samples))


def test_pcm16_rms_and_segment_completion() -> None:
    assert pcm16_rms(frame(1000)) == 1000
    vad = EnergyVad(
        VadConfig(
            sample_rate=16_000,
            frame_ms=20,
            start_rms=500,
            stop_rms=200,
            end_silence_ms=40,
            min_speech_ms=40,
        )
    )
    assert vad.feed(frame(1000)) is None
    assert vad.feed(frame(1000)) is None
    assert vad.feed(frame(0)) is None
    segment = vad.feed(frame(0))
    assert segment is not None
    assert segment.duration_ms == 80
    assert not vad.active


def test_short_noise_does_not_become_a_segment() -> None:
    vad = EnergyVad(VadConfig(min_speech_ms=100, end_silence_ms=20))
    assert vad.feed(frame(1000)) is None
    assert vad.feed(frame(0)) is None
    assert vad.flush() is None

