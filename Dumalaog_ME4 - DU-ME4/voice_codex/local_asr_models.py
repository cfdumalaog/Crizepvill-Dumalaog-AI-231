"""Pinned local ASR model identities and cache layouts.

The runtime is deliberately cache-only for local ASR.  This module keeps the
model identities used by the runtime and the explicit prefetch/verification
script in one place, so a speech turn cannot silently fetch an unreviewed
model or a moving ``main`` revision.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class FasterWhisperSpec:
    model_size: str
    repo_id: str
    revision: str
    required_files: tuple[str, ...] = (
        "config.json",
        "model.bin",
        "tokenizer.json",
        "vocabulary.txt",
    )


@dataclass(frozen=True, slots=True)
class MoonshineSpec:
    mode: str
    model_arch: str
    relative_root: str
    required_sizes: tuple[tuple[str, int], ...]


# These are the exact model revisions already present in the accepted Pi
# deployment.  Runtime loading remains local-only; the prefetch script is the
# only path that may populate these caches.
FASTER_WHISPER_SPECS: dict[str, FasterWhisperSpec] = {
    "tiny": FasterWhisperSpec(
        model_size="tiny",
        repo_id="Systran/faster-whisper-tiny",
        revision="d90ca5fe260221311c53c58e660288d3deb8d356",
    ),
    "base": FasterWhisperSpec(
        model_size="base",
        repo_id="Systran/faster-whisper-base",
        revision="ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66",
    ),
}


MOONSHINE_SPECS: dict[str, MoonshineSpec] = {
    "moonshine_tiny": MoonshineSpec(
        mode="moonshine_tiny",
        model_arch="tiny_streaming",
        relative_root="download.moonshine.ai/model/tiny-streaming-en/quantized_26_11_02",
        required_sizes=(
            ("adapter.ort", 1_319_616),
            ("cross_kv.ort", 1_287_504),
            ("decoder_kv.ort", 32_748_720),
            ("encoder.ort", 7_675_392),
            ("frontend.model.ort", 23_392),
            ("frontend.weights.ort", 2_093_416),
            ("streaming_config.json", 509),
            ("tokenizer.bin", 249_974),
        ),
    ),
    "moonshine": MoonshineSpec(
        mode="moonshine",
        model_arch="small_streaming",
        relative_root="download.moonshine.ai/model/small-streaming-en/quantized_26_11_02",
        required_sizes=(
            ("adapter.ort", 2_870_320),
            ("cross_kv.ort", 5_356_496),
            ("decoder_kv.ort", 82_043_616),
            ("encoder.ort", 44_148_536),
            ("frontend.model.ort", 26_992),
            ("frontend.weights.ort", 7_769_416),
            ("streaming_config.json", 512),
            ("tokenizer.bin", 249_974),
        ),
    ),
}


def moonshine_model_root(cache_root: Path, mode: str) -> Path:
    """Return the expected local model directory for an exposed Moonshine mode."""

    try:
        spec = MOONSHINE_SPECS[mode]
    except KeyError as exc:
        raise ValueError(f"unsupported local Moonshine mode: {mode}") from exc
    return cache_root.expanduser() / spec.relative_root
