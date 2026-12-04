import sys
import threading
import time
from types import SimpleNamespace

from voice_codex.mic import Microphone, PiMicrophoneCapture, _mono_pcm16, _resample_pcm16


def test_stereo_audio_is_downmixed_and_resampled() -> None:
    import array

    stereo = array.array("h", [1000, 3000, -1000, -3000]).tobytes()
    assert array.array("h", _mono_pcm16(stereo, 2)).tolist() == [2000, -2000]
    assert len(_resample_pcm16(_mono_pcm16(stereo, 2), 4, 2)) == 2


def test_microphone_uses_device_native_rate_and_channels(monkeypatch) -> None:
    received: list[bytes] = []
    stop_event = threading.Event()
    stream_options: dict[str, object] = {}

    class FakeStream:
        def __init__(self, **kwargs):
            stream_options.update(kwargs)

        def __enter__(self):
            stream_options["callback"](b"\xe8\x03\xb8\x0b\x18\xfcH\xf4", 2, None, None)
            stop_event.set()
            return self

        def __exit__(self, *_args):
            return False

    fake_sounddevice = SimpleNamespace(
        query_devices=lambda _device=None: {"default_samplerate": 44100, "max_input_channels": 2},
        RawInputStream=FakeStream,
    )
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sounddevice)

    Microphone(received.append).run(stop_event, device=0)

    assert stream_options["samplerate"] == 44100
    assert stream_options["channels"] == 2
    assert received


def test_pi_microphone_lists_only_input_devices(monkeypatch) -> None:
    fake_sounddevice = SimpleNamespace(
        default=SimpleNamespace(device=(1, 3)),
        query_devices=lambda: [
            {"name": "Pi output", "max_input_channels": 0, "default_samplerate": 48000},
            {"name": "USB microphone", "max_input_channels": 1, "default_samplerate": 16000},
            {"name": "Pi headset", "max_input_channels": 2, "default_samplerate": 48000},
        ],
    )
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sounddevice)

    devices = PiMicrophoneCapture.list_input_devices()

    assert [device["id"] for device in devices] == [1, 2]
    assert devices[0]["name"] == "USB microphone"
    assert devices[0]["default"] is True
    assert devices[1]["default"] is False


def test_pi_audio_lists_filter_virtual_and_wrong_direction_devices(monkeypatch) -> None:
    fake_sounddevice = SimpleNamespace(
        default=SimpleNamespace(device=(1, 4)),
        query_devices=lambda: [
            {"name": "USB microphone", "max_input_channels": 1, "max_output_channels": 0, "default_samplerate": 16000},
            {"name": "Stereo Mix (virtual)", "max_input_channels": 2, "max_output_channels": 0, "default_samplerate": 48000},
            {"name": "Pi speaker", "max_input_channels": 0, "max_output_channels": 2, "default_samplerate": 48000},
            {"name": "System Virtual Line", "max_input_channels": 0, "max_output_channels": 2, "default_samplerate": 48000},
        ],
    )
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sounddevice)

    assert [device["name"] for device in PiMicrophoneCapture.list_input_devices()] == ["USB microphone"]
    assert [device["name"] for device in PiMicrophoneCapture.list_output_devices()] == ["Pi speaker"]


def test_pi_microphone_capture_forwards_frames_and_stops(monkeypatch) -> None:
    received: list[bytes] = []

    def fake_run(self: Microphone, stop_event, device=None) -> None:
        del device
        self.on_frame(b"pcm-frame")
        stop_event.wait(0.1)

    monkeypatch.setattr(Microphone, "run", fake_run)
    capture = PiMicrophoneCapture(received.append)
    capture.start(2)
    time.sleep(0.05)
    capture.stop()

    assert received == [b"pcm-frame"]
    assert capture.status()["running"] is False
    assert capture.status()["device"] == 2
    assert capture.status()["error"] is None
