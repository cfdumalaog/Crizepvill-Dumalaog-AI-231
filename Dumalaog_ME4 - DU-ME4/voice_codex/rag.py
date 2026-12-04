from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_/-]{2,}")
_ALLOWED_SUFFIXES = {
    ".md",
    ".mdx",
    ".py",
    ".rs",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".json",
    ".toml",
    ".yaml",
    ".yml",
    ".html",
    ".css",
    ".txt",
}
_SKIP_DIRS = {
    ".git",
    ".venv",
    "node_modules",
    "target",
    "dist",
    "build",
    "__pycache__",
    ".pytest_cache",
    "codex-rs",
    "codex-cli",
    "sdk",
    "third_party",
    "tools",
    "patches",
    ".github",
}
_SENSITIVE_NAMES = {
    ".env",
    ".env.local",
    "secrets.txt",
    "api_keys.json",
    "credentials.json",
}


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    path: str
    start_line: int
    end_line: int
    text: str
    score: float


class WorkspaceRetriever:
    """Conservative, dependency-free lexical retrieval for DU-ME 4 context."""

    def __init__(self, root: Path, *, max_files: int = 1200, chunk_lines: int = 48) -> None:
        self.root = root.resolve()
        self.max_files = max_files
        self.chunk_lines = chunk_lines

    def retrieve(self, query: str, *, limit: int = 6) -> list[RetrievedChunk]:
        terms = {token.lower() for token in _TOKEN_RE.findall(query)}
        if not terms or not self.root.exists():
            return []

        ranked: list[RetrievedChunk] = []
        for path in self._files():
            try:
                lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
            except OSError:
                continue
            if not lines:
                continue
            for start in range(0, len(lines), self.chunk_lines):
                chunk = lines[start : start + self.chunk_lines]
                text = "\n".join(chunk)
                haystack = text.lower()
                hits = sum(haystack.count(term) for term in terms)
                if not hits:
                    continue
                path_bonus = sum(1 for term in terms if term in str(path).lower()) * 0.5
                ranked.append(
                    RetrievedChunk(
                        path=str(path.relative_to(self.root)),
                        start_line=start + 1,
                        end_line=start + len(chunk),
                        text=text[:4000],
                        score=float(hits) + path_bonus,
                    )
                )
        ranked.sort(key=lambda item: (-item.score, item.path, item.start_line))
        return ranked[: max(0, limit)]

    def context(self, query: str, *, limit: int = 6) -> str:
        chunks = self.retrieve(query, limit=limit)
        if not chunks:
            return "No matching local workspace snippets were found. Use DU-ME 4's read-only workspace tools as the authoritative retrieval path."
        return "\n\n".join(
            f"[{chunk.path}:{chunk.start_line}-{chunk.end_line}]\n{chunk.text}"
            for chunk in chunks
        )

    def _files(self) -> list[Path]:
        files: list[Path] = []
        for path in self.root.rglob("*"):
            if len(files) >= self.max_files:
                break
            if not path.is_file() or path.suffix.lower() not in _ALLOWED_SUFFIXES:
                continue
            try:
                if path.stat().st_size > 256_000:
                    continue
            except OSError:
                continue
            relative_parts = path.relative_to(self.root).parts
            if path.name.lower() in _SENSITIVE_NAMES:
                continue
            if any(part.lower() in _SKIP_DIRS for part in relative_parts):
                continue
            files.append(path)
        return files


RAG_GUIDANCE = """RAG mode is enabled for this DU-ME 4 turn.
Use the supplied workspace snippets as retrieval hints, then verify important
claims with DU-ME 4's read-only workspace tools. Separate retrieved evidence,
inference, and the final recommendation. Cite repository paths and line ranges
when discussing code or documents. Never invent a source, result, benchmark
number, or tool action that was not observed."""


def build_rag_prompt(prompt: str, retriever: WorkspaceRetriever) -> tuple[str, int]:
    chunks = retriever.retrieve(prompt)
    context = retriever.context(prompt)
    enriched = f"{RAG_GUIDANCE}\n\nRetrieved workspace evidence:\n{context}\n\nUser request:\n{prompt}"
    return enriched, len(chunks)
