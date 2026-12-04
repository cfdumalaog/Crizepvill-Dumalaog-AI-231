from pathlib import Path

from voice_codex.ui import DUME_INDEX_HTML


def test_fr01_text_markdown_and_safe_links() -> None:
    assert "renderMarkdown" in DUME_INDEX_HTML
    assert "<pre><code>" in DUME_INDEX_HTML
    assert r"https?:\/\/" in DUME_INDEX_HTML
    assert "noopener noreferrer" in DUME_INDEX_HTML


def test_fr02_full_duplex_surface() -> None:
    assert "startDuplexMonitor" in DUME_INDEX_HTML
    assert "Playback interrupted by microphone activity" in DUME_INDEX_HTML
    assert "echoCancellation:true" in DUME_INDEX_HTML
    assert "getByteTimeDomainData" in DUME_INDEX_HTML
    assert "if (!recording) startRecording()" in DUME_INDEX_HTML


def test_requirements_document_covers_all_lesson_derived_capabilities() -> None:
    path = Path(__file__).parents[2] / "docs" / "ME4_SOFTWARE_REQUIREMENTS.md"
    text = path.read_text(encoding="utf-8")
    for requirement in ("FR-01", "FR-02", "FR-03", "FR-04", "FR-05", "FR-06", "FR-07", "FR-08", "FR-09", "FR-10", "FR-11", "FR-12"):
        assert requirement in text
    for term in ("web search", "RAG", "reflection", "multi-agent", "MCP", "GitHub Pages", "full-duplex"):
        assert term.lower() in text.lower()

