from __future__ import annotations

import argparse
import queue
import threading

from .asr import OpenAICompatibleAsr
from .codex_bridge import CodexSession
from .config import VoiceConfig
from .mic import Microphone
from .pipeline import VoiceCodexPipeline
from .tts import NullAudioOutput, OpenAICompatibleTts, SoundDeviceAudioOutput
from .vad import EnergyVad, VadConfig


def build_pipeline(config: VoiceConfig, no_tts: bool = False) -> VoiceCodexPipeline:
    agent = CodexSession(config)
    asr = OpenAICompatibleAsr(
        base_url=config.asr_base_url,
        model=config.asr_model,
        api_key_env=config.asr_api_key_env,
        protocol=config.asr_protocol,
    )
    tts = OpenAICompatibleTts(
        base_url=config.tts_base_url,
        model=config.tts_model,
        voice=config.tts_voice,
        api_key_env=config.tts_api_key_env,
        output=NullAudioOutput() if no_tts else SoundDeviceAudioOutput(),
    )
    vad = EnergyVad(VadConfig(sample_rate=config.sample_rate, frame_ms=config.frame_ms))
    return VoiceCodexPipeline(agent=agent, asr=asr, tts=tts, vad=vad)


def main() -> int:
    parser = argparse.ArgumentParser(description="DU-ME 4 with Qwen vLLM text and voice entry points")
    parser.add_argument("--text", help="Run one text turn and exit")
    parser.add_argument("--voice", action="store_true", help="Capture microphone turns after text mode starts")
    parser.add_argument("--no-tts", action="store_true", help="Do not play the TTS response")
    parser.add_argument("--device", help="sounddevice input device name or index")
    args = parser.parse_args()

    config = VoiceConfig.from_environment()
    pipeline = build_pipeline(config, no_tts=args.no_tts)
    if args.text:
        result = pipeline.submit_text(args.text)
        print(result.response)
        return 0

    if not args.voice:
        print("DU-ME 4 text mode. Type /exit to quit.")
        try:
            while True:
                text = input("you> ").strip()
                if text in {"/exit", "/quit"}:
                    return 0
                if text:
                    print(f"du-me-4> {pipeline.submit_text(text).response}")
        except (KeyboardInterrupt, EOFError):
            return 0

    stop = threading.Event()
    frames: queue.Queue[bytes] = queue.Queue(maxsize=100)

    def enqueue_frame(frame: bytes) -> None:
        try:
            frames.put_nowait(frame)
        except queue.Full:
            # Never block the audio callback on network/model work. Dropping a
            # frame is preferable to starving the capture device.
            pass

    def process_frames() -> None:
        while not stop.is_set() or not frames.empty():
            try:
                frame = frames.get(timeout=0.1)
            except queue.Empty:
                continue
            _handle_audio_frame(pipeline, frame)

    worker = threading.Thread(target=process_frames, name="du-me-4-voice-worker", daemon=True)
    worker.start()
    microphone = Microphone(
        on_frame=enqueue_frame,
        sample_rate=config.sample_rate,
        frame_ms=config.frame_ms,
    )
    try:
        microphone.run(stop, device=args.device)
    except KeyboardInterrupt:
        stop.set()
    finally:
        stop.set()
        worker.join(timeout=2.0)
        result = pipeline.flush_audio()
        if result:
            print(f"du-me-4> {result.response}")
    return 0


def _handle_audio_frame(pipeline: VoiceCodexPipeline, frame: bytes) -> None:
    result = pipeline.feed_audio(frame)
    if result:
        print(f"you ({result.input_mode})> {result.transcript}")
        print(f"du-me-4> {result.response}")


if __name__ == "__main__":
    raise SystemExit(main())

