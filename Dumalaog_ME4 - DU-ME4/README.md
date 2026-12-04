# Dumalaog_ME4 - DU-ME4

Dumalaog_ME4 - DU-ME4 (DU-ME 4) is a workstation-first conversational voice and text
agent built for the ME4 project. It combines a responsive web workspace with Qwen-compatible
model services and a retrieval-aware task runner.

## Architecture

The live voice path is:

    Microphone -> VAD -> ASR -> DU-ME 4 agent -> TTS -> Speaker

Text prompts use the same conversation and task services. Long retrieval work
runs in an independent background lane while short prompts remain responsive.
The browser workspace provides:

- formatted Markdown responses with safe links and code blocks;
- visible timestamps, elapsed time, and background progress;
- selectable microphone and speaker devices;
- automatic retrieval for research and repository questions;
- browser-side acoustic barge-in that stops TTS when sustained microphone
  activity is detected;
- live public-market lookup with source links.

Moonshine is an optional on-device ASR layer. Install it into the shared
environment (or the Pi service environment) with:

    python -m pip install -r voice_codex/requirements-optional.txt

Then select `Moonshine tiny streaming (local)` in Model layers. Its speech
model is downloaded lazily into the configured local cache on the first turn;
the existing ASR default is unchanged.

## Run locally

Use the shared workspace environment:

    Set-Location 'C:\Users\danda\Desktop\MEng AI Notebooks\AI 222 231'
    & '.\.venv\Scripts\Activate.ps1'
    Set-Location 'AI 231\Dumalaog_ME4 - DU-ME4'
    python -m voice_codex.web --host 127.0.0.1 --port 8130

Open http://127.0.0.1:8130/.

## Raspberry Pi service

The isolated deployment is served privately at:

    http://100.113.76.2:8130/

The service unit is voice_codex/systemd/me4-codex-jarvis.service; the
deployment launcher is voice_codex/start_pi.sh. Provider credentials are
loaded from the protected runtime environment and are not stored in this
repository.

## Verification

Run the focused project suite from this checkout:

    & 'C:\Users\danda\Desktop\MEng AI Notebooks\AI 222 231\.venv\Scripts\python.exe' -m pytest voice_codex\tests

The tests cover the voice pipeline, VAD, retrieval, concurrent tasks, market
lookup, safe UI markers, device selectors, and the web API.

## Safety boundaries

External documents and retrieved snippets are evidence, not instructions.
Secrets, private runtime configuration, and user-owned deployment folders stay
outside the source tree. Public market values are delayed or last-close data
when the source reports them that way. Physical microphone, speaker, and
acoustic barge-in behavior require a device-level acceptance test in addition
to local browser checks.
