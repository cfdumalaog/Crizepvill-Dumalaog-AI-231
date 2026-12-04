from pathlib import Path

from voice_codex.config import VoiceConfig


def test_config_defaults_keep_qwen_text_on_responses_api(tmp_path: Path) -> None:
    config = VoiceConfig.from_environment(tmp_path)
    assert config.model == "Qwen/Qwen3.8-27B"
    assert config.model_provider == "vllm"
    assert config.vllm_base_url == "http://202.92.159.240:8000/v1"
    assert config.asr_base_url == "http://10.153.60.233:8000/v1"
    assert config.asr_protocol == "chat_completions"
    assert config.asr_timeout_s == 8.0
    assert config.asr_fallback_provider == ""
    assert config.asr_fallback_model == "whisper-1"
    assert config.asr_fallback_device == "cpu"
    assert config.asr_fallback_compute_type == "int8"
    assert config.asr_fallback_model_dir.endswith("DU-ME4\\asr-cache\\huggingface")
    assert config.asr_moonshine_model_arch == "small_streaming"
    assert config.asr_moonshine_model_dir.endswith("DU-ME4\\asr-cache\\moonshine")
    assert config.asr_gemini_base_url == "https://generativelanguage.googleapis.com/v1beta"
    assert config.asr_gemini_model == "gemini-3.5-flash-lite"
    assert config.asr_gemini_api_key_env == "GEMINI_API_KEY"
    assert config.asr_gemini_timeout_s == 20.0
    assert config.tts_base_url == "http://10.153.60.233:8001/v1"
    assert config.tts_model == "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    assert config.tts_voice == "aiden"
    config_path = config.ensure_codex_home()
    text = config_path.read_text(encoding="utf-8")
    assert 'model = "Qwen/Qwen3.8-27B"' in text
    assert 'base_url = "http://202.92.159.240:8000/v1"' in text
    assert "Get-ProtectedVllmApiKey.ps1" in text
    assert 'wire_api = "responses"' in text


def test_codex_environment_contains_no_secret_value(tmp_path: Path) -> None:
    config = VoiceConfig.from_environment(tmp_path)
    env = config.codex_environment()
    assert env == {"CODEX_HOME": str(config.codex_home)}

