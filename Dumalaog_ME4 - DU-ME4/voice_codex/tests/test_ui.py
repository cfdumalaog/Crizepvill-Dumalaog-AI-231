from voice_codex.ui import DUME_INDEX_HTML


def test_du_me_4_ui_has_dynamic_hud_chat_and_background_activity_surface() -> None:
    assert "<title>DU-ME 4 · Voice workspace</title>" in DUME_INDEX_HTML
    assert "DU-ME 4" in DUME_INDEX_HTML
    assert "JARVIS" not in DUME_INDEX_HTML
    assert "DYNAMIC VOICE INTERFACE" in DUME_INDEX_HTML
    assert "Background activity" in DUME_INDEX_HTML
    assert "/api/tasks" in DUME_INDEX_HTML
    assert "/api/speech" in DUME_INDEX_HTML
    assert "speakResponse" in DUME_INDEX_HTML
    assert "if (becameCompleted) speakResponse" not in DUME_INDEX_HTML
    assert "RAG tuned" not in DUME_INDEX_HTML
    assert "rag:true" in DUME_INDEX_HTML
    assert "panel-resizer" in DUME_INDEX_HTML
    assert "Submitting to DU-ME 4" in DUME_INDEX_HTML
    assert "created_at" in DUME_INDEX_HTML
    assert "running for" in DUME_INDEX_HTML
    assert "function:" in DUME_INDEX_HTML
    assert "web_search" in DUME_INDEX_HTML
    assert "bash" in DUME_INDEX_HTML
    assert "grep" in DUME_INDEX_HTML
    assert "commands" in DUME_INDEX_HTML
    assert "tool call · workspace search" in DUME_INDEX_HTML
    assert "audio-signal" in DUME_INDEX_HTML
    assert "signal captured" in DUME_INDEX_HTML
    assert "MIC MUTED · no capture" in DUME_INDEX_HTML
    assert 'id="vad-sensitivity"' in DUME_INDEX_HTML
    assert 'VAD filter' in DUME_INDEX_HTML
    assert 'class="vad-control-row"' in DUME_INDEX_HTML
    assert 'class="vad-control"' not in DUME_INDEX_HTML
    assert "/api/vad" in DUME_INDEX_HTML
    assert "browserVadThresholds" in DUME_INDEX_HTML
    assert "activity-log" in DUME_INDEX_HTML
    assert "Thinking / tool activity" in DUME_INDEX_HTML
    assert "activity-event-function" in DUME_INDEX_HTML
    assert "mic-select" in DUME_INDEX_HTML
    assert "speaker-select" in DUME_INDEX_HTML
    assert "connect-pi-audio" in DUME_INDEX_HTML
    assert "Connect Pi audio" in DUME_INDEX_HTML
    assert "audio-route-status" in DUME_INDEX_HTML
    assert "permission-select" in DUME_INDEX_HTML
    assert "/api/permissions" in DUME_INDEX_HTML
    assert "Full permission" in DUME_INDEX_HTML
    assert "full_access" in DUME_INDEX_HTML
    assert "mic-icon" in DUME_INDEX_HTML
    assert "microphoneIcon" in DUME_INDEX_HTML
    assert "layers-toggle" in DUME_INDEX_HTML
    assert "Model layers" in DUME_INDEX_HTML
    assert "Add model…" in DUME_INDEX_HTML
    assert "only the selected provider runs" in DUME_INDEX_HTML
    assert "no automatic Qwen→Whisper fallback" in DUME_INDEX_HTML
    assert "layer-setup-overlay" in DUME_INDEX_HTML
    assert 'id="layer-setup-voice-wrap" hidden' in DUME_INDEX_HTML
    assert "layerSetupVoiceWrap.hidden = !isTts" in DUME_INDEX_HTML
    assert "layerSetupVoice.disabled = !isTts" in DUME_INDEX_HTML
    assert "if (layerSetupKey === 'tts') payload.voice = layerSetupVoice.value" in DUME_INDEX_HTML
    assert "/api/layers/setup" in DUME_INDEX_HTML
    assert "Faster-Whisper tiny/base" in DUME_INDEX_HTML
    assert "browserVoiceGeneration" in DUME_INDEX_HTML
    assert "stale turn must" in DUME_INDEX_HTML
    assert "turn.generation !== browserVoiceGeneration" in DUME_INDEX_HTML
    assert "assistantSpeaking" in DUME_INDEX_HTML
    assert "const speaking = assistantSpeaking || hudMode === 'SPEAKING'" in DUME_INDEX_HTML
    assert "if(assistantSpeaking){setHud('SPEAKING');return;}" in DUME_INDEX_HTML
    assert "cancelBrowserTurns" in DUME_INDEX_HTML
    assert "state.vad_active" in DUME_INDEX_HTML
    assert "renderMarkdown" in DUME_INDEX_HTML
    assert "content.innerHTML = renderMarkdown(text)" in DUME_INDEX_HTML
    assert "message-content pre" in DUME_INDEX_HTML
    assert "inputLevel" in DUME_INDEX_HTML
    assert "updateInputLevel" in DUME_INDEX_HTML
    assert "lastVoiceError" in DUME_INDEX_HTML
    assert "lastVoiceErrorAt" in DUME_INDEX_HTML
    assert "Speech detected · " in DUME_INDEX_HTML
    assert "Voice transcription failed — still listening" in DUME_INDEX_HTML
    assert "echoCancellation:true" in DUME_INDEX_HTML
    assert "getByteTimeDomainData" in DUME_INDEX_HTML
    assert "Playback interrupted by microphone activity" in DUME_INDEX_HTML
    assert "stopPlayback" in DUME_INDEX_HTML
    assert "speech-fallback" not in DUME_INDEX_HTML
    assert "Voice playback unavailable" in DUME_INDEX_HTML
    assert "warmupUntil = performance.now() + 650" in DUME_INDEX_HTML
    assert "loudFrames >= 5" in DUME_INDEX_HTML
    assert "restart-service" in DUME_INDEX_HTML
    assert "/api/restart" in DUME_INDEX_HTML
    assert "Laptop microphone (browser)" in DUME_INDEX_HTML
    assert "Pi microphone" in DUME_INDEX_HTML
    assert 'title="Mute microphone"' in DUME_INDEX_HTML
    assert "setMicrophoneControl" in DUME_INDEX_HTML
    assert "Mute microphone" in DUME_INDEX_HTML
    assert "Unmute microphone" in DUME_INDEX_HTML
    assert "Microphone muted" in DUME_INDEX_HTML
    assert "Pause microphone" not in DUME_INDEX_HTML
    assert "Resume microphone" not in DUME_INDEX_HTML
    assert "/api/pi-audio/devices" in DUME_INDEX_HTML
    assert "/api/pi-audio/play" in DUME_INDEX_HTML
    assert "Pi microphone · " in DUME_INDEX_HTML
    assert "Pi speaker · " in DUME_INDEX_HTML
    assert "Pi USB speaker · " in DUME_INDEX_HTML
    assert "du-me-4-speaker" in DUME_INDEX_HTML
    assert "selectableAudioLabel" in DUME_INDEX_HTML
    assert "/api/pi-mic/start" in DUME_INDEX_HTML
    assert "/api/pi-mic/result" in DUME_INDEX_HTML
    assert "processBrowserAudio" in DUME_INDEX_HTML
    assert 'id="live-transcript"' in DUME_INDEX_HTML
    assert "/api/voice/partial" in DUME_INDEX_HTML
    assert "/api/voice/transcribe" in DUME_INDEX_HTML
    assert "requestBrowserPartialTranscript" in DUME_INDEX_HTML
    assert "browserPartialIntervalMs = 2000" in DUME_INDEX_HTML
    assert "partial_transcript" in DUME_INDEX_HTML
    assert "orbHue" in DUME_INDEX_HTML
    assert "orbPhase" in DUME_INDEX_HTML
    assert "hud-metrics" in DUME_INDEX_HTML
    assert "MIC LEVEL" in DUME_INDEX_HTML
    assert "ctx.ellipse" in DUME_INDEX_HTML
    assert "count = 72" in DUME_INDEX_HTML
    assert "const live = speaking || (!microphoneMuted" in DUME_INDEX_HTML
    assert "const coreColor = speaking ? '#f2b84b'" in DUME_INDEX_HTML
    assert "microphoneMuted || piMicSelected()" in DUME_INDEX_HTML
    assert "if (microphoneMuted) stopDuplexMonitor();" in DUME_INDEX_HTML
    assert "requestAnimationFrame(hudFrame)" in DUME_INDEX_HTML
    assert "face_model" not in DUME_INDEX_HTML
    assert "Transcribing voice turn" in DUME_INDEX_HTML
    assert "submitted latest partial transcript" in DUME_INDEX_HTML
    assert "async function submitTranscript(text)" in DUME_INDEX_HTML
    assert "prompt.value=value;resizePrompt();await new Promise(resolve=>requestAnimationFrame(resolve));return sendText(value)" in DUME_INDEX_HTML
    assert "await submitTranscript(result.transcript)" in DUME_INDEX_HTML
    assert "addMessage('user', result.transcript" not in DUME_INDEX_HTML
    assert "if (result.response && !transcriptSubmitted && !piTranscriptSubmitted)" in DUME_INDEX_HTML
    assert "if (latestPartial) { piPendingTranscript = latestPartial; setLiveTranscript(latestPartial); }" in DUME_INDEX_HTML
    assert "piLastVadActive" in DUME_INDEX_HTML
    assert "piPendingTranscript" in DUME_INDEX_HTML
    assert "piLastVadActive && !stateVadActive" in DUME_INDEX_HTML
    assert "await submitTranscript(fallback)" in DUME_INDEX_HTML
    assert "!piTranscriptSubmitted" in DUME_INDEX_HTML
    assert "No usable microphone signal" in DUME_INDEX_HTML
    assert "lastVoiceErrorAt" in DUME_INDEX_HTML
    assert "browserVadSilenceMs = 3000" in DUME_INDEX_HTML
    assert "browserVadMaxSpeechMs" not in DUME_INDEX_HTML
    assert "browserVoiceRequestTimeoutMs = 45000" in DUME_INDEX_HTML
    assert "files-tools-nav" in DUME_INDEX_HTML
    assert "/api/workspace" in DUME_INDEX_HTML
    assert "workspace-preview" in DUME_INDEX_HTML
    assert "Project scope enforced" in DUME_INDEX_HTML
