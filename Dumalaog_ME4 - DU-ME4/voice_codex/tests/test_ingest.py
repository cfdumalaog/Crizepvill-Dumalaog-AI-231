from __future__ import annotations

import json
import zipfile
from pathlib import Path

from voice_codex.ingest import ingest_zip


def test_ingest_skips_zip_metadata_and_path_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "mixed.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("me4/notes.md", "The local source says retrieval is grounded.\n")
        bundle.writestr("me4/data.csv", "name,value\nalpha,42\n")
        bundle.writestr("__MACOSX/me4/._notes.md", "metadata")
        bundle.writestr("../outside.txt", "must not be extracted")

    manifest = ingest_zip(archive, tmp_path / "corpus")

    assert manifest["ok"] is True
    assert "me4/notes.md" in manifest["extracted_files"]
    assert "__MACOSX/me4/._notes.md" in manifest["skipped_members"]
    assert "../outside.txt" in manifest["skipped_members"]
    assert not (tmp_path / "outside.txt").exists()
    indexed = list((tmp_path / "corpus" / "index").glob("*.md"))
    assert indexed
    all_index = "\n".join(path.read_text(encoding="utf-8") for path in indexed)
    assert "Source file: me4/notes.md" in all_index
    saved = json.loads((tmp_path / "corpus" / "manifest.json").read_text(encoding="utf-8"))
    assert saved["archive_sha256"] == manifest["archive_sha256"]


def test_ingest_parses_pdf_docx_and_xlsx_when_optional_parsers_are_available(tmp_path: Path) -> None:
    fitz = __import__("fitz")
    openpyxl = __import__("openpyxl")
    archive = tmp_path / "office.zip"
    pdf = tmp_path / "chart.pdf"
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "Chancellor Amara Reyes")
    document.save(pdf)
    document.close()
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = "Inventory"
    sheet.append(["SKU", "Product", "Qty"])
    sheet.append(["SKU-1", "Coca-Cola", 13])
    xlsx = tmp_path / "inventory.xlsx"
    workbook.save(xlsx)
    workbook.close()
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.write(pdf, "me4/chart.pdf")
        bundle.write(xlsx, "me4/inventory.xlsx")

    manifest = ingest_zip(archive, tmp_path / "corpus")
    all_index = "\n".join(path.read_text(encoding="utf-8") for path in (tmp_path / "corpus" / "index").glob("*.md"))

    assert manifest["errors"] == []
    assert "Chancellor Amara Reyes" in all_index
    assert "Source file: me4/inventory.xlsx" in all_index
    assert "sheet Inventory" in all_index
    assert "Coca-Cola" in all_index
