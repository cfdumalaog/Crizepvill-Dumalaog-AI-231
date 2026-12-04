import json
import sys
import types

from voice_codex import asr


class _Response:
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self.payload


def test_qwen_audio_uses_multimodal_chat_completions_by_default(monkeypatch) -> None:
    calls: list[tuple[str, dict[str, object]]] = []

    def fake_urlopen(req, timeout):
        del timeout
        calls.append((req.full_url, json.loads(req.data.decode("utf-8"))))
        return _Response({"choices": [{"message": {"content": "  hello from audio  "}}]})

    monkeypatch.setattr(asr.request, "urlopen", fake_urlopen)
    result = asr.OpenAICompatibleAsr(
        base_url="http://qwen.test/v1",
        model="Qwen/Qwen2-Audio-7B-Instruct",
    ).transcribe(b"\x00\x00" * 32, 16_000)

    assert result == "hello from audio"
    assert calls[0][0] == "http://qwen.test/v1/chat/completions"
    content = calls[0][1]["messages"][0]["content"]
    assert content[0]["type"] == "audio_url"
    assert content[0]["audio_url"]["url"].startswith("data:audio/wav;base64,")
    assert content[1]["text"].startswith("Transcribe the spoken audio")
    assert "CJK" in content[1]["text"]


def test_asr_rejects_cjk_hallucination_in_latin_script_mode() -> None:
    assert asr.sanitize_transcript("你好世界", "en") == ""
    assert asr.sanitize_transcript("hello 世界", "en") == ""
    assert asr.sanitize_transcript("你好世界", "auto") == "你好世界"


def test_legacy_transcriptions_protocol_remains_explicit(monkeypatch) -> None:
    urls: list[str] = []

    def fake_urlopen(req, timeout):
        del timeout
        urls.append(req.full_url)
        return _Response({"text": "legacy transcript"})

    monkeypatch.setattr(asr.request, "urlopen", fake_urlopen)
    result = asr.OpenAICompatibleAsr(
        base_url="http://qwen.test/v1",
        model="legacy",
        protocol="transcriptions",
    ).transcribe(b"\x00\x00" * 8, 16_000)

    assert result == "legacy transcript"
    assert urls == ["http://qwen.test/v1/audio/transcriptions"]


def test_gemini_audio_uses_generate_content_and_protected_header(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    calls: list[tuple[str, dict[str, object], dict[str, str]]] = []

    def fake_urlopen(req, timeout):
        del timeout
        calls.append((req.full_url, json.loads(req.data.decode("utf-8")), dict(req.header_items())))
        return _Response({"candidates": [{"content": {"parts": [{"text": " hello from Gemini "}]}}]})

    monkeypatch.setattr(asr.request, "urlopen", fake_urlopen)
    result = asr.GeminiAsr(
        base_url="https://generativelanguage.googleapis.com/v1beta",
        model="gemini-3.5-flash-lite",
    ).transcribe(b"\x00\x00" * 32, 16_000)

    assert result == "hello from Gemini"
    assert calls[0][0].endswith("/models/gemini-3.5-flash-lite:generateContent")
    assert "test-gemini-key" not in calls[0][0]
    headers = {key.lower(): value for key, value in calls[0][2].items()}
    assert headers["x-goog-api-key"] == "test-gemini-key"
    part = calls[0][1]["contents"][0]["parts"][0]
    assert part["inline_data"]["mime_type"] == "audio/wav"
    assert calls[0][1]["generationConfig"]["temperature"] == 0


def test_whisper_fallback_uses_multipart_transcription(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    calls: list[tuple[str, bytes, dict[str, str]]] = []

    def fake_urlopen(req, timeout):
        del timeout
        calls.append((req.full_url, req.data, dict(req.header_items())))
        return _Response({"text": "fallback transcript"})

    monkeypatch.setattr(asr.request, "urlopen", fake_urlopen)
    result = asr.OpenAIWhisperAsr().transcribe(b"\x00\x00" * 32, 16_000)

    assert result == "fallback transcript"
    assert calls[0][0] == "https://api.openai.com/v1/audio/transcriptions"
    assert b'name="model"' in calls[0][1]
    assert b"whisper-1" in calls[0][1]
    assert b'name="file"' in calls[0][1]


def test_fallback_asr_uses_secondary_when_primary_fails() -> None:
    class Failing:
        def transcribe(self, pcm16: bytes, sample_rate: int) -> str:
            raise ConnectionError("primary unavailable")

    class Working:
        def transcribe(self, pcm16: bytes, sample_rate: int) -> str:
            return "secondary transcript"

    result = asr.FallbackAsr(Failing(), Working(), "Whisper fallback").transcribe(
        b"\x00\x00", 16_000
    )
    assert result == "secondary transcript"


def test_local_faster_whisper_transcribes_16khz_pcm(monkeypatch) -> None:
    class FakeModel:
        def __init__(self, model, **kwargs):
            assert model == "base"
            assert kwargs["device"] == "cpu"
            assert kwargs["compute_type"] == "int8"
            assert kwargs["local_files_only"] is True

        def transcribe(self, audio, **kwargs):
            assert len(audio) == 32
            assert kwargs["language"] == "en"
            assert kwargs["initial_prompt"]
            assert kwargs["no_speech_threshold"] == 0.6
            assert kwargs["vad_filter"] is False
            assert kwargs["condition_on_previous_text"] is False
            return ([types.SimpleNamespace(text=" local transcript ")], object())

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeModel))
    result = asr.FasterWhisperAsr().transcribe(b"\x00\x00" * 32, 16_000)
    assert result == "local transcript"


def test_local_faster_whisper_empty_result_means_no_speech(monkeypatch) -> None:
    class EmptyModel:
        def __init__(self, model, **kwargs):
            pass

        def transcribe(self, audio, **kwargs):
            return ([], object())

    monkeypatch.setitem(
        sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=EmptyModel)
    )
    assert asr.FasterWhisperAsr().transcribe(b"\x00\x00" * 32, 16_000) == ""


def test_moonshine_transcribes_pcm16_with_lazy_model_resolution(monkeypatch) -> None:
    class FakeModelArch:
        TINY_STREAMING = "tiny-streaming"

    calls: list[tuple[str, object, object]] = []

    def fake_get_model_for_language(language, model_arch, *, cache_root=None, **_kwargs):
        calls.append((language, model_arch, cache_root))
        return ("/tmp/moonshine-tiny", model_arch)

    class FakeTranscriber:
        def __init__(self, model_path, *, model_arch):
            assert model_path == "/tmp/moonshine-tiny"
            assert model_arch == "tiny-streaming"

        def transcribe_without_streaming(self, audio, sample_rate):
            assert sample_rate == 16_000
            assert audio[0] == 0.0
            assert audio[1] > 0.03
            return types.SimpleNamespace(
                lines=[types.SimpleNamespace(text=" moonshine transcript ")]
            )

    monkeypatch.setitem(
        sys.modules,
        "moonshine_voice",
        types.SimpleNamespace(
            ModelArch=FakeModelArch,
            Transcriber=FakeTranscriber,
            get_model_for_language=fake_get_model_for_language,
        ),
    )
    result = asr.MoonshineAsr(
        model_arch="tiny_streaming",
        model_cache_dir="~/moonshine-test",
        local_files_only=False,
    ).transcribe(
        b"\x00\x00\x00\x04" * 8,
        16_000,
    )
    assert result == "moonshine transcript"
    assert calls == [("en", "tiny-streaming", asr.Path("~/moonshine-test").expanduser())]


def test_local_faster_whisper_close_releases_native_model() -> None:
    class FakeModel:
        closed = False

        def close(self):
            self.closed = True

    adapter = asr.FasterWhisperAsr()
    model = FakeModel()
    adapter._model = model
    adapter.close()
    assert model.closed is True
    assert adapter._model is None
