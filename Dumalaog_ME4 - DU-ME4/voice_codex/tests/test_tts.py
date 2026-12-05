import io
import sys
import wave
from types import SimpleNamespace

from voice_codex.tts import play_wav_on_device


def _wav_bytes() -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16_000)
        wav.writeframes(b"\x00\x00" * 160)
    return output.getvalue()


def test_play_wav_on_device_writes_raw_pcm_to_selected_output(monkeypatch) -> None:
    calls: dict[str, object] = {}

    class FakeRawOutputStream:
        def __init__(self, **kwargs):
            calls["kwargs"] = kwargs

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def write(self, frames: bytes) -> None:
            calls["frames"] = frames

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(RawOutputStream=FakeRawOutputStream))

    duration = play_wav_on_device(_wav_bytes(), device=1)

    assert duration == 0.01
    assert calls["kwargs"] == {
        "samplerate": 16_000,
        "device": 1,
        "channels": 1,
        "dtype": "int16",
    }
    assert calls["frames"] == b"\x00\x00" * 160


def test_play_wav_on_device_resamples_to_native_output_rate(monkeypatch) -> None:
    calls: dict[str, object] = {}

    class FakeRawOutputStream:
        def __init__(self, **kwargs):
            calls["kwargs"] = kwargs

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def write(self, frames: bytes) -> None:
            calls["frames"] = frames

    fake_sounddevice = SimpleNamespace(
        query_devices=lambda device, kind: {"default_samplerate": 44_100},
        RawOutputStream=FakeRawOutputStream,
    )
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sounddevice)

    play_wav_on_device(_wav_bytes(), device=1)

    assert calls["kwargs"]["samplerate"] == 44_100
    assert len(calls["frames"]) == 882
