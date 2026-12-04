"""Safe mixed-format reference-corpus ingestion for the ME4 workspace.

The live retriever intentionally reads bounded text files.  This module keeps
that boundary while accepting a supplied ZIP containing common office formats:
the originals are copied below ``sources/`` and a UTF-8 Markdown index with
source/page/sheet metadata is written below ``index/``.  The index is what the
normal project-scoped retriever should use at runtime.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import zipfile
from dataclasses import dataclass, asdict
from pathlib import Path, PurePosixPath
from typing import Iterable
from xml.etree import ElementTree


SUPPORTED_SUFFIXES = {".pdf", ".docx", ".xlsx", ".csv", ".md", ".mdx", ".txt", ".pptx"}
MAX_INDEX_CHARS = 180_000
_WORD_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


@dataclass(frozen=True, slots=True)
class SourceRecord:
    source_file: str
    page_or_sheet: str
    text: str


def _archive_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_member_path(name: str) -> PurePosixPath | None:
    """Return a safe relative member path, or ``None`` for metadata entries."""

    normalized = name.replace("\\", "/")
    parts = PurePosixPath(normalized).parts
    if not parts or normalized.endswith("/"):
        return None
    if any(part in {"", ".", ".."} for part in parts):
        return None
    if parts[0] == "__MACOSX" or any(part.startswith("._") for part in parts):
        return None
    if PurePosixPath(normalized).is_absolute():
        return None
    return PurePosixPath(*parts)


def _safe_extract(archive: Path, destination: Path) -> tuple[list[str], list[str]]:
    """Extract regular files without allowing traversal or symlink tricks."""

    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []
    skipped: list[str] = []
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            relative = _safe_member_path(member.filename)
            if relative is None:
                skipped.append(member.filename)
                continue
            target = (destination / Path(*relative.parts)).resolve()
            if not target.is_relative_to(destination):
                skipped.append(member.filename)
                continue
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(bundle.read(member))
            extracted.append(relative.as_posix())
    return extracted, skipped


def _clean(value: object) -> str:
    return re.sub(r"\s+", " ", str(value)).strip()


def _parse_pdf(path: Path, source: str) -> Iterable[SourceRecord]:
    import fitz  # PyMuPDF is an optional parser dependency.

    document = fitz.open(path)
    try:
        for number, page in enumerate(document, start=1):
            yield SourceRecord(source, f"page {number}", page.get_text().strip())
    finally:
        document.close()


def _docx_paragraph_or_row(node: ElementTree.Element) -> str:
    return _clean(" ".join(text for text in node.itertext() if text))


def _parse_docx(path: Path, source: str) -> Iterable[SourceRecord]:
    with zipfile.ZipFile(path) as document:
        xml = document.read("word/document.xml")
    root = ElementTree.fromstring(xml)
    body = root.find(f".//{{{_WORD_NS}}}body")
    if body is None:
        return
    sections: list[str] = []
    for child in body:
        if child.tag == f"{{{_WORD_NS}}}p":
            text = _docx_paragraph_or_row(child)
            if text:
                sections.append(text)
        elif child.tag == f"{{{_WORD_NS}}}tbl":
            for row in child.findall(f"./{{{_WORD_NS}}}tr"):
                cells = [
                    _docx_paragraph_or_row(cell)
                    for cell in row.findall(f"./{{{_WORD_NS}}}tc")
                ]
                cells = [cell for cell in cells if cell]
                if cells:
                    sections.append(" | ".join(cells))
    yield SourceRecord(source, "document", "\n".join(sections))


def _xlsx_row_text(row: tuple[object, ...], number: int) -> str:
    values = [_clean(value) for value in row]
    while values and not values[-1]:
        values.pop()
    return f"row {number}: " + " | ".join(values) if any(values) else ""


def _parse_xlsx(path: Path, source: str) -> Iterable[SourceRecord]:
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        for sheet in workbook.worksheets:
            lines = [
                line
                for number, row in enumerate(sheet.iter_rows(values_only=True), start=1)
                if (line := _xlsx_row_text(row, number))
            ]
            yield SourceRecord(source, f"sheet {sheet.title}", "\n".join(lines))
    finally:
        workbook.close()


def _parse_csv(path: Path, source: str) -> Iterable[SourceRecord]:
    lines: list[str] = []
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        for number, row in enumerate(csv.reader(handle), start=1):
            values = [_clean(value) for value in row]
            if any(values):
                lines.append(f"row {number}: " + " | ".join(values))
    yield SourceRecord(source, "sheet CSV", "\n".join(lines))


def _parse_pptx(path: Path, source: str) -> Iterable[SourceRecord]:
    from pptx import Presentation

    presentation = Presentation(path)
    for number, slide in enumerate(presentation.slides, start=1):
        parts = [shape.text.strip() for shape in slide.shapes if getattr(shape, "has_text_frame", False)]
        try:
            notes = slide.notes_slide.notes_text_frame.text.strip()
        except (AttributeError, KeyError):
            notes = ""
        if notes:
            parts.append("Speaker notes: " + notes)
        yield SourceRecord(source, f"slide {number}", "\n".join(part for part in parts if part))


def _parse_file(path: Path, source: str) -> Iterable[SourceRecord]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _parse_pdf(path, source)
    if suffix == ".docx":
        return _parse_docx(path, source)
    if suffix == ".xlsx":
        return _parse_xlsx(path, source)
    if suffix == ".csv":
        return _parse_csv(path, source)
    if suffix == ".pptx":
        return _parse_pptx(path, source)
    if suffix in {".md", ".mdx", ".txt"}:
        return iter([SourceRecord(source, "document", path.read_text(encoding="utf-8", errors="replace"))])
    return iter(())


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._") or "source"


def _split_record(record: SourceRecord) -> Iterable[str]:
    lines = record.text.splitlines() or [""]
    current: list[str] = []
    size = 0
    for line in lines:
        addition = len(line) + 1
        if current and size + addition > MAX_INDEX_CHARS:
            yield "\n".join(current)
            current = []
            size = 0
        current.append(line)
        size += addition
    if current:
        yield "\n".join(current)


def _write_index(index_root: Path, records: Iterable[SourceRecord]) -> list[dict[str, object]]:
    index_root.mkdir(parents=True, exist_ok=True)
    manifest_records: list[dict[str, object]] = []
    counters: dict[str, int] = {}
    for record in records:
        if not record.text.strip():
            continue
        base = f"{_slug(record.source_file)}__{_slug(record.page_or_sheet)}"
        for part, text in enumerate(_split_record(record), start=1):
            counters[base] = counters.get(base, 0) + 1
            name = f"{base}__part-{part}.md"
            target = index_root / name
            target.write_text(
                "\n".join(
                    (
                        f"# Reference: {record.source_file}",
                        f"- Source file: {record.source_file}",
                        f"- Page or sheet: {record.page_or_sheet}",
                        f"- Index part: {part}",
                        "",
                        text,
                    )
                ),
                encoding="utf-8",
            )
            manifest_records.append(
                {
                    "source_file": record.source_file,
                    "page_or_sheet": record.page_or_sheet,
                    "index_file": name,
                    "index_part": part,
                    "characters": len(text),
                }
            )
    return manifest_records


def ingest_zip(archive: str | Path, output_root: str | Path) -> dict[str, object]:
    """Safely ingest ``archive`` into a generated sources/index tree."""

    archive_path = Path(archive).expanduser().resolve()
    if not archive_path.is_file() or archive_path.suffix.lower() != ".zip":
        raise ValueError("archive must be an existing .zip file")
    output = Path(output_root).expanduser().resolve()
    sources_root = output / "sources"
    index_root = output / "index"
    sources_root.mkdir(parents=True, exist_ok=True)
    index_root.mkdir(parents=True, exist_ok=True)
    extracted, skipped = _safe_extract(archive_path, sources_root)
    records: list[SourceRecord] = []
    errors: list[dict[str, str]] = []
    for path in sorted(sources_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        source = path.relative_to(sources_root).as_posix()
        try:
            records.extend(record for record in _parse_file(path, source) if record.text.strip())
        except Exception as exc:  # Report a source-specific parser failure, not a partial crash.
            errors.append({"source_file": source, "error": f"{type(exc).__name__}: {exc}"})
    index_records = _write_index(index_root, records)
    manifest = {
        "ok": not errors,
        "archive": str(archive_path),
        "archive_sha256": _archive_sha256(archive_path),
        "extracted_files": extracted,
        "skipped_members": skipped,
        "source_count": len({record.source_file for record in records}),
        "record_count": len(records),
        "index_file_count": len(index_records),
        "index_records": index_records,
        "errors": errors,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest a mixed-format ME4 reference ZIP safely")
    parser.add_argument("--zip", dest="archive", required=True, help="source ZIP")
    parser.add_argument("--output", required=True, help="generated corpus root")
    args = parser.parse_args()
    manifest = ingest_zip(args.archive, args.output)
    print(json.dumps({key: manifest[key] for key in ("ok", "archive_sha256", "source_count", "record_count", "index_file_count", "errors")}, indent=2))
    return 0 if manifest["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
