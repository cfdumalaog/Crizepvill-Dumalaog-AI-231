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
