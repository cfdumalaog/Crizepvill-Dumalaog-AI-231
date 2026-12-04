from voice_codex.persona import sanitize_user_response


def test_user_response_removes_retired_implementation_names() -> None:
    value = sanitize_user_response(
        "The Codex API and Jarvis fork were used by the old implementation."
    )
    assert "Codex" not in value
    assert "Jarvis" not in value
    assert "DU-ME 4 engine" in value
