import json

from voice_codex.layer_models import LayerModelRegistry


def test_layer_model_registry_keeps_api_key_out_of_catalog(tmp_path) -> None:
    registry = LayerModelRegistry(tmp_path / "models.json", tmp_path / "secrets.json")
    record = registry.add(
        layer="asr",
        model="demo/asr",
        base_url="https://example.test/v1",
        api_key="unit-test-secret",
    )
    assert record["id"].startswith("custom:asr:")
    assert record["secret_configured"] is True
    assert "api_key" not in record
    assert "voice" not in record
    catalog = json.loads((tmp_path / "models.json").read_text(encoding="utf-8"))
    assert "unit-test-secret" not in json.dumps(catalog)
    assert registry.schema("asr")["security"]
    assert [field["name"] for field in registry.schema("asr")["fields"]] == ["model", "base_url", "api_key"]
    assert [field["name"] for field in registry.schema("tts")["fields"]] == ["model", "base_url", "voice", "api_key"]

