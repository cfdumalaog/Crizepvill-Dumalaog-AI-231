from voice_codex.reflection import reflect_on_outcome, revision_prompt


def test_reflection_passes_bounded_outcome() -> None:
    result = reflect_on_outcome("status", "The service is healthy.")
    assert result.ok is True
    assert result.needs_revision is False


def test_reflection_records_failure_without_chain_of_thought() -> None:
    result = reflect_on_outcome("do work", "", error="provider unavailable")
    assert result.ok is False
    assert result.needs_revision is True
    prompt = revision_prompt("do work", "", result.findings)
    assert "Self-check" in prompt
    assert "hidden" not in prompt.lower()

