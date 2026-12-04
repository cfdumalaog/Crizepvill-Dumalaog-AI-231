from __future__ import annotations

from pathlib import Path
from threading import RLock
from typing import Any


_HIDDEN_NAMES = {
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".env",
    ".env.local",
    "secrets.txt",
    "credentials.json",
    "api_keys.json",
}
_TEXT_SUFFIXES = {
    ".c",
    ".cpp",
    ".css",
    ".csv",
    ".html",
    ".js",
    ".json",
    ".md",
    ".py",
    ".ps1",
    ".rs",
    ".sh",
    ".toml",
    ".ts",
    ".tsx",
    ".txt",
    ".yaml",
    ".yml",
}


class WorkspaceScope:
    """Project-scoped file surface and active working-directory guard."""

    def __init__(self, base_root: Path) -> None:
        self.base_root = Path(base_root).expanduser().resolve()
        if not self.base_root.is_dir():
            raise ValueError("workspace base directory does not exist")
        self._root = self.base_root
        self._lock = RLock()

    @property
    def root(self) -> Path:
        with self._lock:
            return self._root

    def resolve_inside_base(self, requested: str | Path | None = None) -> Path:
        value = Path(".") if requested in (None, "") else Path(str(requested)).expanduser()
        candidate = value if value.is_absolute() else self.base_root / value
        resolved = candidate.resolve()
        if not resolved.is_relative_to(self.base_root):
            raise ValueError("workspace path must stay inside the project folder")
        return resolved

    def set_root(self, requested: str | Path | None = None) -> dict[str, Any]:
        resolved = self.resolve_inside_base(requested)
        if not resolved.is_dir():
            raise ValueError("workspace path must be an existing directory")
        with self._lock:
            self._root = resolved
        return self.snapshot()

    def snapshot(self, browse: str | Path | None = None) -> dict[str, Any]:
        with self._lock:
            active_root = self._root
        browse_root = self.resolve_inside_base(browse if browse not in (None, "") else active_root)
        if not browse_root.is_dir():
            raise ValueError("workspace browse path must be a directory")
        entries: list[dict[str, Any]] = []
        for child in sorted(browse_root.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower())):
            if child.name in _HIDDEN_NAMES or child.name.startswith("."):
                continue
            resolved = child.resolve()
            if not resolved.is_relative_to(self.base_root):
                continue
            relative = resolved.relative_to(self.base_root).as_posix()
            if child.is_dir():
                entries.append({"name": child.name, "path": relative, "kind": "directory"})
                continue
            try:
                size = child.stat().st_size
            except OSError:
                continue
            entries.append({"name": child.name, "path": relative, "kind": "file", "size": size})
        return {
            "base_root": str(self.base_root),
            "active_root": str(active_root),
            "active_path": "." if active_root == self.base_root else active_root.relative_to(self.base_root).as_posix(),
            "browse_path": "." if browse_root == self.base_root else browse_root.relative_to(self.base_root).as_posix(),
            "entries": entries[:300],
        }

    def read_text(self, requested: str | Path) -> dict[str, Any]:
        path = self.resolve_inside_base(requested)
        if not path.is_file():
            raise ValueError("workspace file does not exist")
        if path.name in _HIDDEN_NAMES or path.name.startswith("."):
            raise ValueError("workspace file is protected")
        if path.suffix.lower() not in _TEXT_SUFFIXES:
            raise ValueError("workspace preview supports text files only")
        if path.stat().st_size > 512_000:
            raise ValueError("workspace file is too large to preview")
        return {
            "path": path.relative_to(self.base_root).as_posix(),
            "content": path.read_text(encoding="utf-8", errors="replace"),
        }
