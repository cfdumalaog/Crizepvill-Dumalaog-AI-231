from voice_codex.persona import DU_ME_4_PERSONA_PROMPT, DU_ME_4_PRONUNCIATION, sanitize_user_response


def test_du_me_4_spoken_pronunciation_is_explicit() -> None:
    assert DU_ME_4_PRONUNCIATION == "DU-EM-EH-four"
    assert '"DU-EM-EH-four"' in DU_ME_4_PERSONA_PROMPT


def test_user_response_removes_retired_implementation_names() -> None:
    value = sanitize_user_response(
        "The Codex API and Jarvis fork were used by the old implementation."
    )
    assert "Codex" not in value
    assert "Jarvis" not in value
    assert "DU-ME 4 engine" in value
