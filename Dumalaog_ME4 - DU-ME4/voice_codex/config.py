from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PERMISSION_MODES = ("full_access", "workspace_write", "read_only")
DEFAULT_PERMISSION_MODE = "full_access"


@dataclass(frozen=True, slots=True)
class VoiceConfig:
    """Configuration for the Codex voice adapter.

    The Qwen 3.8 text model is the active vLLM provider. ASR and TTS are kept
    as separate OpenAI-compatible seams because the text model is not an audio
    model. The defaults point at the existing Qwen services; environment
    variables can override them for a local vLLM stack or a Pi tunnel.
    """

    repo_root: Path
    codex_home: Path
    workspace_root: Path | None = None
    codex_bin: str | None = None
    model: str = "Qwen/Qwen3.8-27B"
    model_provider: str = "vllm"
    vllm_base_url: str = "http://202.92.159.240:8000/v1"
    vllm_api_key_env: str = "VLLM_API_KEY"
    asr_base_url: str = "http://10.153.60.233:8000/v1"
    asr_model: str = "Qwen/Qwen2-Audio-7B-Instruct"
    asr_api_key_env: str = "QWEN_INSTRUCT_API_KEY"
    asr_protocol: str = "chat_completions"
    asr_language: str = "en"
    asr_prompt: str = (
        "Transcribe the spoken audio exactly. The speaker uses English, Filipino, "
        "Tagalog, or Taglish. Return only the words actually spoken in Latin script. "
        "Do not translate, summarize, or output Chinese, Japanese, Korean, or other "
        "CJK characters. If the audio is silent or unintelligible, return an empty transcript."
    )
    asr_timeout_s: float = 8.0
    asr_fallback_provider: str = ""
    asr_fallback_base_url: str = "https://api.openai.com/v1"
    asr_fallback_model: str = "whisper-1"
    asr_fallback_api_key_env: str = "OPENAI_API_KEY"
    asr_fallback_device: str = "cpu"
    asr_fallback_compute_type: str = "int8"
    asr_fallback_model_dir: str = ""
    asr_moonshine_model_arch: str = "small_streaming"
    asr_moonshine_model_dir: str = ""
    asr_gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    asr_gemini_model: str = "gemini-3.5-flash-lite"
    asr_gemini_api_key_env: str = "GEMINI_API_KEY"
    asr_gemini_timeout_s: float = 20.0
    tts_base_url: str = "http://10.153.60.233:8001/v1"
    tts_model: str = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    tts_voice: str = "aiden"
    tts_api_key_env: str = "QWEN_INSTRUCT_API_KEY"
    pi_service_url: str = ""
    permission_mode: str = DEFAULT_PERMISSION_MODE
    sample_rate: int = 16_000
    frame_ms: int = 20

    @classmethod
    def from_environment(cls, repo_root: Path | None = None) -> "VoiceConfig":
        root = (repo_root or Path(__file__).resolve().parents[1]).resolve()
        codex_home = Path(
            os.getenv("CODEX_QWEN_VOICE_CODEX_HOME", str(root / "runtime" / "codex-home"))
        ).expanduser()
        if os.name == "nt":
            local_asr_root = Path(
                os.getenv("LOCALAPPDATA", str(Path.home()))
            ) / "DU-ME4" / "asr-cache"
            default_whisper_cache = local_asr_root / "huggingface"
            default_moonshine_cache = local_asr_root / "moonshine"
        else:
            # The Pi deployment already uses these user-scoped caches and the
            # systemd unit supplies the same values explicitly.
            default_whisper_cache = Path.home() / ".cache" / "huggingface" / "hub"
            default_moonshine_cache = Path.home() / ".cache" / "moonshine"
        permission_mode = os.getenv("ME4_PERMISSION_MODE", DEFAULT_PERMISSION_MODE).strip().lower()
        if permission_mode not in PERMISSION_MODES:
            permission_mode = DEFAULT_PERMISSION_MODE
        return cls(
            repo_root=root,
            codex_home=codex_home,
            codex_bin=os.getenv("CODEX_BIN") or None,
            model=os.getenv("CODEX_MODEL", "Qwen/Qwen3.8-27B"),
            model_provider=os.getenv("CODEX_MODEL_PROVIDER", "vllm"),
            vllm_base_url=os.getenv("VLLM_BASE_URL", "http://202.92.159.240:8000/v1"),
            vllm_api_key_env=os.getenv("VLLM_API_KEY_ENV", "VLLM_API_KEY"),
            asr_base_url=os.getenv(
                "QWEN_ASR_BASE_URL",
                os.getenv("QWEN_INSTRUCT_ASR_BASE_URL", "http://10.153.60.233:8000/v1"),
            ),
            asr_model=os.getenv("QWEN_ASR_MODEL", "Qwen/Qwen2-Audio-7B-Instruct"),
            asr_api_key_env=os.getenv("QWEN_ASR_API_KEY_ENV", "QWEN_INSTRUCT_API_KEY"),
            asr_protocol=os.getenv("QWEN_ASR_PROTOCOL", "chat_completions"),
            asr_language=os.getenv("ME4_ASR_LANGUAGE", "en"),
            asr_prompt=os.getenv(
                "ME4_ASR_PROMPT",
                "Transcribe the spoken audio exactly. The speaker uses English, Filipino, "
                "Tagalog, or Taglish. Return only the words actually spoken in Latin script. "
                "Do not translate, summarize, or output Chinese, Japanese, Korean, or other "
                "CJK characters. If the audio is silent or unintelligible, return an empty transcript.",
            ),
            asr_timeout_s=float(os.getenv("QWEN_ASR_TIMEOUT_S", "8")),
            asr_fallback_provider=os.getenv("ME4_ASR_FALLBACK_PROVIDER", ""),
            asr_fallback_base_url=os.getenv(
                "ME4_ASR_FALLBACK_BASE_URL", "https://api.openai.com/v1"
            ),
            asr_fallback_model=os.getenv("ME4_ASR_FALLBACK_MODEL", "whisper-1"),
            asr_fallback_api_key_env=os.getenv(
                "ME4_ASR_FALLBACK_API_KEY_ENV", "OPENAI_API_KEY"
            ),
            asr_fallback_device=os.getenv("ME4_ASR_FALLBACK_DEVICE", "cpu"),
            asr_fallback_compute_type=os.getenv(
                "ME4_ASR_FALLBACK_COMPUTE_TYPE", "int8"
            ),
            asr_fallback_model_dir=os.getenv(
                "ME4_ASR_FALLBACK_MODEL_DIR", str(default_whisper_cache)
            ),
            asr_moonshine_model_arch=os.getenv("ME4_MOONSHINE_MODEL_ARCH", "small_streaming"),
            asr_moonshine_model_dir=os.getenv(
                "ME4_MOONSHINE_MODEL_DIR", str(default_moonshine_cache)
            ),
            asr_gemini_base_url=os.getenv(
                "ME4_GEMINI_ASR_BASE_URL",
                "https://generativelanguage.googleapis.com/v1beta",
            ),
            asr_gemini_model=os.getenv("ME4_GEMINI_ASR_MODEL", "gemini-3.5-flash-lite"),
            asr_gemini_api_key_env=os.getenv("ME4_GEMINI_ASR_API_KEY_ENV", "GEMINI_API_KEY"),
            asr_gemini_timeout_s=float(os.getenv("ME4_GEMINI_ASR_TIMEOUT_S", "20")),
            tts_base_url=os.getenv(
                "QWEN_TTS_BASE_URL",
                os.getenv("QWEN_INSTRUCT_TTS_BASE_URL", "http://10.153.60.233:8001/v1"),
            ),
            tts_model=os.getenv(
                "QWEN_TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
            ),
            tts_voice=os.getenv("QWEN_TTS_VOICE", "aiden"),
            tts_api_key_env=os.getenv("QWEN_TTS_API_KEY_ENV", "QWEN_INSTRUCT_API_KEY"),
            pi_service_url=os.getenv("ME4_PI_SERVICE_URL", "").strip().rstrip("/"),
            permission_mode=permission_mode,
            sample_rate=int(os.getenv("CODEX_AUDIO_SAMPLE_RATE", "16000")),
            frame_ms=int(os.getenv("CODEX_AUDIO_FRAME_MS", "20")),
        )

    def ensure_codex_home(self) -> Path:
        """Create the private runtime directory and write its non-secret config."""

        self.codex_home.mkdir(parents=True, exist_ok=True)
        target = self.codex_home / "config.toml"
        template = self.repo_root / "config" / "qwen_codex.example.toml"
        if not template.exists():
            template = Path(__file__).resolve().parents[1] / "config" / "qwen_codex.example.toml"
        text = template.read_text(encoding="utf-8")
        text = text.replace('model = "Qwen/Qwen3.8-27B"', f'model = "{self.model}"')
        text = text.replace(
            'base_url = "http://202.92.159.240:8000/v1"',
            f'base_url = "{self.vllm_base_url}"',
        )
        if os.name == "nt":
            auth_script = (self.repo_root / "scripts" / "Get-ProtectedVllmApiKey.ps1").as_posix()
            text = text.replace("scripts/Get-ProtectedVllmApiKey.ps1", auth_script)
        else:
            # Linux deployments load the protected Qwen environment through
            # systemd. The auth command reads the inherited variable in memory
            # and never writes its value to CODEX_HOME or the repository.
            text = text.replace(
                'command = "powershell.exe"\n'
                'args = ["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", "scripts/Get-ProtectedVllmApiKey.ps1"]',
                'command = "bash"\n'
                'args = ["-lc", "printf \\\"%s\\\" \\\"${VLLM_API_KEY:-${QWEN_INSTRUCT_API_KEY:-}}\\\""]',
            )
        target.write_text(text, encoding="utf-8")
        return target

    def codex_environment(self) -> dict[str, str]:
        """Return only non-secret runtime overrides for the app-server child."""

        return {"CODEX_HOME": str(self.codex_home)}

