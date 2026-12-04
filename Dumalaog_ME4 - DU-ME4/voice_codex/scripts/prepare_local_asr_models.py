"""Prefetch and verify the pinned local ASR model caches.

Normal speech runtime is cache-only.  Run this script during installation or
deployment when the machine has the approved HTTPS routes available.  Each
model is prepared and loaded one at a time, then released, so preparation does
not leave every ASR model resident in memory.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from voice_codex.local_asr_models import (  # noqa: E402
    FASTER_WHISPER_SPECS,
    MOONSHINE_SPECS,
    moonshine_model_root,
)


MODEL_CHOICES = tuple(FASTER_WHISPER_SPECS) + tuple(MOONSHINE_SPECS)


def _private_dir(path: Path) -> Path:
    path = path.expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        path.chmod(0o700)
    return path


def _close_and_collect(model: Any) -> None:
    close = getattr(model, "close", None)
    if callable(close):
        close()
    del model
    gc.collect()


def _verify_faster_whisper(spec: Any, cache_root: Path) -> dict[str, Any]:
    from faster_whisper import WhisperModel
    from huggingface_hub import snapshot_download

    snapshot = Path(
        snapshot_download(
            spec.repo_id,
            revision=spec.revision,
            cache_dir=str(cache_root),
            local_files_only=True,
            allow_patterns=list(spec.required_files),
        )
    )
    missing = [name for name in spec.required_files if not (snapshot / name).is_file()]
    if missing:
        raise RuntimeError(f"{spec.model_size}: missing cached files: {', '.join(missing)}")

    model = WhisperModel(
        spec.model_size,
        device="cpu",
        compute_type="int8",
        download_root=str(cache_root),
        local_files_only=True,
        revision=spec.revision,
    )
    _close_and_collect(model)
    return {
        "model": spec.model_size,
        "repo_id": spec.repo_id,
        "revision": spec.revision,
        "snapshot": str(snapshot),
        "files": {name: (snapshot / name).stat().st_size for name in spec.required_files},
    }


def _prepare_faster_whisper(spec: Any, cache_root: Path, verify_only: bool) -> dict[str, Any]:
    if not verify_only:
        from faster_whisper import WhisperModel

        model = WhisperModel(
            spec.model_size,
            device="cpu",
            compute_type="int8",
            download_root=str(cache_root),
            local_files_only=False,
            revision=spec.revision,
        )
        _close_and_collect(model)
    return _verify_faster_whisper(spec, cache_root)


def _verify_moonshine(spec: Any, cache_root: Path) -> dict[str, Any]:
    from moonshine_voice import ModelArch, Transcriber

    model_root = moonshine_model_root(cache_root, spec.mode)
    missing = [
        name
        for name, expected_size in spec.required_sizes
        if not (model_root / name).is_file()
        or (model_root / name).stat().st_size != expected_size
    ]
    if missing:
        raise RuntimeError(f"{spec.mode}: missing or invalid cached files: {', '.join(missing)}")

    transcriber = Transcriber(
        str(model_root),
        model_arch=getattr(ModelArch, spec.model_arch.upper()),
    )
    _close_and_collect(transcriber)
    return {
        "model": spec.mode,
        "model_arch": spec.model_arch,
        "root": str(model_root),
        "files": dict(spec.required_sizes),
    }


def _prepare_moonshine(spec: Any, cache_root: Path, verify_only: bool) -> dict[str, Any]:
    if not verify_only:
        from moonshine_voice import ModelArch, get_model_for_language

        get_model_for_language(
            "en",
            getattr(ModelArch, spec.model_arch.upper()),
            cache_root=cache_root,
        )
    return _verify_moonshine(spec, cache_root)


def _write_manifest(path: Path, results: list[dict[str, Any]]) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "runtime_policy": "local ASR loads only from these verified caches",
                "models": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if os.name != "nt":
        path.chmod(0o600)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("all", *MODEL_CHOICES),
        default=["all"],
        help="models to prepare or verify (default: all exposed local ASR models)",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="never download; verify that every selected cache is complete and loadable",
    )
    parser.add_argument(
        "--whisper-cache",
        type=Path,
        default=Path(os.getenv("ME4_ASR_FALLBACK_MODEL_DIR", "~/.cache/huggingface/hub")),
    )
    parser.add_argument(
        "--moonshine-cache",
        type=Path,
        default=Path(os.getenv("ME4_MOONSHINE_MODEL_DIR", "~/.cache/moonshine")),
    )
    parser.add_argument("--manifest", type=Path, help="optional non-secret JSON installation manifest")
    args = parser.parse_args()

    selected = MODEL_CHOICES if "all" in args.models else tuple(dict.fromkeys(args.models))
    whisper_cache = _private_dir(args.whisper_cache)
    moonshine_cache = _private_dir(args.moonshine_cache)
    results: list[dict[str, Any]] = []

    for name in selected:
        print(f"{'Verifying' if args.verify_only else 'Preparing'} {name}...", flush=True)
        if name in FASTER_WHISPER_SPECS:
            result = _prepare_faster_whisper(FASTER_WHISPER_SPECS[name], whisper_cache, args.verify_only)
        else:
            result = _prepare_moonshine(MOONSHINE_SPECS[name], moonshine_cache, args.verify_only)
        results.append(result)
        print(f"  OK: {result['model']}", flush=True)

    if args.manifest:
        _write_manifest(args.manifest, results)
        print(f"Wrote non-secret manifest: {args.manifest}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
