import struct

from voice_codex.web import resample_pcm16


def test_resample_pcm16_changes_sample_count_and_keeps_little_endian() -> None:
    source = struct.pack("<4h", -1000, 1000, -1000, 1000)
    result = resample_pcm16(source, input_rate=8_000, output_rate=16_000)
    assert len(result) == 16
    assert result[:2] == struct.pack("<h", -1000)
    assert result[-2:] == struct.pack("<h", 1000)


def test_resample_pcm16_trims_incomplete_sample() -> None:
    assert resample_pcm16(b"\x01\x00\xff", input_rate=16_000, output_rate=16_000) == b"\x01\x00"
