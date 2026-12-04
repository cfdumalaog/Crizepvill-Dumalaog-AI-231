from pathlib import Path

from voice_codex.rag import WorkspaceRetriever, build_rag_prompt


def test_retriever_returns_bounded_cited_context_and_skips_secret_names(tmp_path: Path) -> None:
    (tmp_path / "architecture.md").write_text("Codex RAG retrieval architecture", encoding="utf-8")
    (tmp_path / "secrets.txt").write_text("retrieval SHOULD NOT APPEAR", encoding="utf-8")
    retriever = WorkspaceRetriever(tmp_path, chunk_lines=2)

    prompt, count = build_rag_prompt("Explain the Codex retrieval architecture", retriever)

    assert count == 1
    assert "architecture.md:1-1" in prompt
    assert "SHOULD NOT APPEAR" not in prompt
    assert "RAG mode is enabled" in prompt


def test_retriever_skips_private_runtime_state(tmp_path: Path) -> None:
    (tmp_path / "data" / "extracted" / "index").mkdir(parents=True)
    (tmp_path / "data" / "extracted" / "index" / "reference.md").write_text(
        "ME4 reference document", encoding="utf-8"
    )
    (tmp_path / "runtime" / "codex-home").mkdir(parents=True)
    (tmp_path / "runtime" / "codex-home" / "old-session.md").write_text(
        "ME4 private runtime transcript", encoding="utf-8"
    )

    chunks = WorkspaceRetriever(tmp_path).retrieve("ME4 reference document", limit=10)

    assert [Path(chunk.path) for chunk in chunks] == [
        Path("data/extracted/index/reference.md")
    ]


def test_zip_summary_query_prefers_ingested_reference_index(tmp_path: Path) -> None:
    index_root = tmp_path / "data" / "extracted" / "index"
    index_root.mkdir(parents=True)
    (index_root / "course.md").write_text(
        "# Reference: course.pdf\nME4zip file: a supplied course document", encoding="utf-8"
    )
    (tmp_path / "old-search.html").write_text(
        "Summarize all the documents in the ME4zip file", encoding="utf-8"
    )
    chunks = WorkspaceRetriever(tmp_path).retrieve(
        "Summarize all the documents in the ME4zip file", limit=10
    )

    assert [Path(chunk.path) for chunk in chunks] == [
        Path("data/extracted/index/course.md")
    ]
