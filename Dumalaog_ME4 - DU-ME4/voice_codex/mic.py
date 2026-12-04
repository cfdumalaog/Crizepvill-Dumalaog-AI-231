from __future__ import annotations

import array
import threading
from queue import Empty, Full, Queue
from collections.abc import Callable


_VIRTUAL_AUDIO_MARKERS = (
    "virtual",
    "stereo mix",
    "noise-cancelling",
    "noise cancelling",
    "intelligo vac",
    "fxsound",
    "sound mapper",
    "capture driver",
    "communications",
    "default -",
)


def _usable_audio_device(info: dict[str, object], direction: str) -> bool:
    """Keep named physical endpoints out of the selector aliases and loopbacks."""

    channels_key = "max_input_channels" if direction == "input" else "max_output_channels"
    if int(info.get(channels_key, 0) or 0) <= 0:
        return False
    name = str(info.get("name", "")).strip().lower()
    if not name or any(marker in name for marker in _VIRTUAL_AUDIO_MARKERS):
        return False
    if direction == "input":
        return "speaker" not in name and "output" not in name
    return not any(marker in name for marker in ("microphone", "mic", "input", "stereo mix"))


def _mono_pcm16(pcm16: bytes, channels: int) -> bytes:
    """Downmix interleaved signed-16 PCM without adding an audio dependency."""

    usable = len(pcm16) - (len(pcm16) % 2)
    if channels <= 1 or usable == 0:
        return pcm16[:usable]
    samples = array.array("h")
    samples.frombytes(pcm16[:usable])
    output = array.array("h")
    frame_count = len(samples) // channels
    for frame in range(frame_count):
        start = frame * channels
        value = round(sum(samples[start : start + channels]) / channels)
        output.append(max(-32768, min(32767, value)))
    return output.tobytes()


def _resample_pcm16(pcm16: bytes, input_rate: int, output_rate: int) -> bytes:
    """Linear-resample mono signed-16 PCM for the fixed VAD rate."""

    usable = len(pcm16) - (len(pcm16) % 2)
    if not usable or input_rate == output_rate:
        return pcm16[:usable]
    source = array.array("h")
    source.frombytes(pcm16[:usable])
    if not source:
        return b""
    output_count = max(1, round(len(source) * output_rate / input_rate))
    target = array.array("h")
    last = len(source) - 1
    for index in range(output_count):
        position = index * last / max(1, output_count - 1)
        left = int(position)
        right = min(left + 1, last)
        fraction = position - left
        value = round(source[left] + (source[right] - source[left]) * fraction)
        target.append(max(-32768, min(32767, value)))
    return target.tobytes()


def _pcm_level(pcm16: bytes) -> tuple[int, float]:
    samples = array.array("h")
    usable = len(pcm16) - (len(pcm16) % 2)
    samples.frombytes(pcm16[:usable])
    if not samples:
        return 0, 0.0
    peak = max(abs(value) for value in samples)
    rms = (sum(value * value for value in samples) / len(samples)) ** 0.5
    return peak, round(rms, 2)


class Microphone:
    """Raw 16-kHz mono PCM capture; VAD owns turn segmentation."""

    def __init__(self, on_frame: Callable[[bytes], None], sample_rate: int = 16_000, frame_ms: int = 20):
        self.on_frame = on_frame
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms

    def run(self, stop_event: threading.Event, device: int | str | None = None) -> None:
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError("Install sounddevice to enable microphone capture") from exc

        try:
            info = sd.query_devices(device)
            capture_rate = max(1, round(float(info.get("default_samplerate", self.sample_rate))))
            max_channels = max(1, int(info.get("max_input_channels", 1)))
        except Exception:
            capture_rate = self.sample_rate
            max_channels = 1
        channels = 2 if max_channels >= 2 else 1
        blocksize = round(capture_rate * self.frame_ms / 1000)

        def callback(indata, frames, _time, status) -> None:
            if status:
                # The frame remains usable; the caller's event/logging layer can
                # add structured status reporting later.
                pass
            del frames
            pcm16 = _mono_pcm16(bytes(indata), channels)
            self.on_frame(_resample_pcm16(pcm16, capture_rate, self.sample_rate))

        with sd.RawInputStream(
            samplerate=capture_rate,
            blocksize=blocksize,
            channels=channels,
            dtype="int16",
            device=device,
            callback=callback,
        ):
            while not stop_event.wait(0.1):
                pass


class PiMicrophoneCapture:
    """Non-blocking Pi capture worker that feeds 16-kHz PCM frames upstream."""

    def __init__(self, on_frame: Callable[[bytes], None], sample_rate: int = 16_000, frame_ms: int = 20):
        self.on_frame = on_frame
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._frames: Queue[bytes] = Queue(maxsize=160)
        self._capture_thread: threading.Thread | None = None
        self._worker_thread: threading.Thread | None = None
        self._device: int | str | None = None
        self._error: str | None = None
        self._captured_frames = 0
        self._forwarded_frames = 0
        self._dropped_frames = 0
        self._last_peak = 0
        self._last_rms = 0.0

    @staticmethod
    def list_input_devices() -> list[dict[str, object]]:
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError("Install sounddevice to enable Pi microphone capture") from exc

        default_device = sd.default.device
        default_input = default_device[0] if isinstance(default_device, (tuple, list)) else default_device
        devices: list[dict[str, object]] = []
        for index, info in enumerate(sd.query_devices()):
            if not _usable_audio_device(info, "input"):
                continue
            devices.append(
                {
                    "id": index,
                    "name": str(info.get("name", f"Input {index}")),
                    "default": index == default_input,
                    "max_input_channels": int(info.get("max_input_channels", 0)),
                    "sample_rate": float(info.get("default_samplerate", 0.0)),
                }
            )
        return devices

    @staticmethod
    def list_output_devices() -> list[dict[str, object]]:
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError("Install sounddevice to enable Pi speaker playback") from exc

        default_device = sd.default.device
        default_output = default_device[1] if isinstance(default_device, (tuple, list)) else default_device
        devices: list[dict[str, object]] = []
        for index, info in enumerate(sd.query_devices()):
            if not _usable_audio_device(info, "output"):
                continue
            devices.append(
                {
                    "id": index,
                    "name": str(info.get("name", f"Output {index}")),
                    "default": index == default_output,
                    "max_output_channels": int(info.get("max_output_channels", 0)),
                    "sample_rate": float(info.get("default_samplerate", 0.0)),
                }
            )
        return devices

    def start(self, device: int | str | None = None) -> None:
        with self._lock:
            if self.running:
                raise RuntimeError("Pi microphone is already running")
            self._stop.clear()
            self._error = None
            self._device = device
            self._captured_frames = 0
            self._forwarded_frames = 0
            self._dropped_frames = 0
            self._last_peak = 0
            self._last_rms = 0.0
            while True:
                try:
                    self._frames.get_nowait()
                except Empty:
                    break
            self._capture_thread = threading.Thread(
                target=self._capture_loop,
                name="du-me-4-pi-microphone",
                daemon=True,
            )
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                name="du-me-4-pi-audio-worker",
                daemon=True,
            )
            self._worker_thread.start()
            self._capture_thread.start()

    def stop(self) -> None:
        self._stop.set()
        capture = self._capture_thread
        worker = self._worker_thread
        if capture is not None:
            capture.join(timeout=2.0)
        if worker is not None:
            worker.join(timeout=2.0)

    @property
    def running(self) -> bool:
        return bool(
            (self._capture_thread is not None and self._capture_thread.is_alive())
            or (self._worker_thread is not None and self._worker_thread.is_alive())
        )

    def status(self) -> dict[str, object]:
        return {
            "running": self.running,
            "device": self._device,
            "error": self._error,
            "sample_rate": self.sample_rate,
            "frame_ms": self.frame_ms,
            "captured_frames": self._captured_frames,
            "forwarded_frames": self._forwarded_frames,
            "dropped_frames": self._dropped_frames,
            "last_peak": self._last_peak,
            "last_rms": self._last_rms,
        }

    def _enqueue(self, frame: bytes) -> None:
        peak, rms = _pcm_level(frame)
        self._captured_frames += 1
        self._last_peak = peak
        self._last_rms = rms
        try:
            self._frames.put_nowait(frame)
        except Full:
            self._dropped_frames += 1
            try:
                self._frames.get_nowait()
            except Empty:
                pass
            try:
                self._frames.put_nowait(frame)
            except Full:
                pass

    def _capture_loop(self) -> None:
        try:
            Microphone(self._enqueue, self.sample_rate, self.frame_ms).run(self._stop, self._device)
        except Exception as exc:
            self._error = str(exc)[:500]
            self._stop.set()

    def _worker_loop(self) -> None:
        while not self._stop.is_set() or not self._frames.empty():
            try:
                frame = self._frames.get(timeout=0.1)
            except Empty:
                continue
            try:
                self.on_frame(frame)
                self._forwarded_frames += 1
            except Exception as exc:
                self._error = str(exc)[:500]
                self._stop.set()
                break

