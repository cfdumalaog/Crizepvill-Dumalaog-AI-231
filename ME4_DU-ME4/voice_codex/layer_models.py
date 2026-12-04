from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


LAYER_KEYS = ("model", "asr", "vad", "tts")
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


class LayerModelRegistry:
    """Private catalog for user-added layer models.

    The catalog contains only non-secret metadata. API keys are kept in a
    separate file under the private runtime directory and loaded into process
    memory at startup. No endpoint returns a key or its value.
    """

    def __init__(self, catalog_path: Path, secrets_path: Path) -> None:
        self.catalog_path = catalog_path
        self.secrets_path = secrets_path
        self._lock = threading.RLock()
        self._models: list[dict[str, Any]] = []
        self._secrets: dict[str, str] = {}
        self._load()

    @staticmethod
    def _secure(path: Path) -> None:
        if os.name != "nt":
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass

    @staticmethod
    def _read_json(path: Path, fallback: Any) -> Any:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            return fallback

    def _write_json(self, path: Path, value: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        self._secure(path)

    def _load(self) -> None:
        with self._lock:
            catalog = self._read_json(self.catalog_path, [])
            secrets = self._read_json(self.secrets_path, {})
            self._models = [
                item
                for item in catalog
                if isinstance(item, dict)
                and item.get("layer") in LAYER_KEYS
                and isinstance(item.get("id"), str)
            ] if isinstance(catalog, list) else []
            self._secrets = {
                str(name): str(value)
                for name, value in secrets.items()
                if isinstance(name, str) and isinstance(value, str)
            } if isinstance(secrets, dict) else {}
            for name, value in self._secrets.items():
                os.environ.setdefault(name, value)

    def list(self, layer: str) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._models if item.get("layer") == layer]

    def get(self, model_id: str) -> dict[str, Any] | None:
        with self._lock:
            for item in self._models:
                if item.get("id") == model_id:
                    return dict(item)
        return None

    def schema(self, layer: str) -> dict[str, Any]:
        if layer not in LAYER_KEYS:
            raise ValueError("unsupported model layer")
        titles = {
            "model": "Text model",
            "asr": "Speech recognition (ASR)",
            "vad": "Voice activity detection (VAD)",
            "tts": "Speech synthesis (TTS)",
        }
        return {
            "ok": True,
            "layer": layer,
            "title": titles[layer],
            "fields": [
                {"name": "model", "label": "Model ID", "type": "text", "required": True},
                {"name": "base_url", "label": "OpenAI-compatible base URL", "type": "url", "required": layer != "vad"},
                *([{"name": "voice", "label": "Voice (TTS only)", "type": "text", "required": False}] if layer == "tts" else []),
                {"name": "api_key", "label": "API key", "type": "password", "required": False},
            ],
            "security": "The key is stored only in the private runtime credential file and is never returned by this API.",
        }

    def add(
        self,
        *,
        layer: str,
        model: str,
        base_url: str = "",
        voice: str = "aiden",
        api_key: str = "",
    ) -> dict[str, Any]:
        layer = layer.strip().lower()
        model = model.strip()
        base_url = base_url.strip()
        voice = voice.strip() or "aiden"
        api_key = api_key.strip()
        if layer not in LAYER_KEYS:
            raise ValueError("unsupported model layer")
        if not model or len(model) > 256:
            raise ValueError("model ID is required and must be at most 256 characters")
        if any(char in model for char in "\r\n"):
            raise ValueError("model ID contains a forbidden line break")
        if layer != "vad":
            parsed = urlparse(base_url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise ValueError("an http:// or https:// base URL is required for this layer")
        if any(char in api_key for char in "\r\n") or len(api_key) > 4096:
            raise ValueError("API key contains a forbidden line break or is too long")
        digest = hashlib.sha256(f"{layer}\0{model}\0{base_url}".encode()).hexdigest()[:12]
        model_id = f"custom:{layer}:{digest}"
        key_env = f"DU_ME_4_{layer.upper()}_{digest}_API_KEY" if api_key else ""
        record = {
            "id": model_id,
            "layer": layer,
            "model": model,
            "base_url": base_url,
            "key_env": key_env,
            "secret_configured": bool(api_key),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        if layer == "tts":
            record["voice"] = voice
        with self._lock:
            self._models = [item for item in self._models if item.get("id") != model_id]
            self._models.append(record)
            if api_key:
                self._secrets[key_env] = api_key
                os.environ[key_env] = api_key
            self._write_json(self.catalog_path, self._models)
            self._write_json(self.secrets_path, self._secrets)
        return dict(record)

