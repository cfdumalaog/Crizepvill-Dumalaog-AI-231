# Dumalaog_ME4 - DU-ME4

DU-ME 4 is a workstation-first conversational voice and text agent for the
AI 231 ME4 project. It provides a ChatGPT-style browser workspace with text
input, continuous browser microphone listening, selectable audio devices,
background work, retrieval from the project workspace, web lookup, and
Qwen-backed speech.

This directory is published inside the AI 231 repository at:

https://github.com/cfdumalaog/Crizepvill-Dumalaog-AI-231/tree/main/Dumalaog_ME4%20-%20DU-ME4

The repository contains the agent adapter and local runtime SDK source. It
does not contain provider credentials, Qwen model checkpoints, or a private
network configuration. Those are supplied by the operator at launch.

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

Moonshine is an optional on-device ASR layer. Gemini is also available as an
explicit cloud ASR choice using the protected `GEMINI_API_KEY`. Install
Moonshine into the shared environment (or the Pi service environment) with:

    python -m pip install -r voice_codex/requirements-optional.txt

Then select `Moonshine tiny streaming (local)` in Model layers. Its speech
model is downloaded lazily into the configured local cache on the first turn;
the existing ASR default is unchanged. Gemini can be configured before launch
with `ME4_ASR_MODE=gemini`; its default model is
`gemini-3.5-flash-lite`, and it sends the WAV audio through Gemini's
`generateContent` endpoint. Selecting Gemini does not create an automatic
fallback chain.

## Fresh clone setup

This is the complete Windows path from one clone to a running browser service.
It works with the GitHub monorepo layout and with the original AI 231 layout.

### 1. Clone and enter the project

    git clone https://github.com/cfdumalaog/Crizepvill-Dumalaog-AI-231.git
    Set-Location ./Crizepvill-Dumalaog-AI-231
    Set-Location "./Dumalaog_ME4 - DU-ME4"

### 2. Create and install the one Python environment

Use Python 3.10 or newer. Python 3.11 is recommended. The launcher searches
the project, its parent, and the original shared-workspace ancestors for .venv.

    py -3.11 -m venv ../.venv
    & "../.venv/Scripts/python.exe" -m pip install --upgrade pip
    & "../.venv/Scripts/python.exe" -m pip install -e ./sdk/python
    & "../.venv/Scripts/python.exe" -m pip install pytest sounddevice

The editable SDK install supplies the Python agent client, Pydantic, and the
pinned native runtime package. If a native runtime is already installed, the
launcher can use CODEX_BIN or a codex executable on PATH instead.

### 3. Install Moonshine when it is the selected ASR layer

    & "../.venv/Scripts/python.exe" -m pip install -r ./voice_codex/requirements-optional.txt

The Moonshine model is downloaded lazily into a local cache on first use. The
cache is not part of Git. Other ASR choices remain available in Model layers.

### 4. Provide credentials without committing them

Never place a provider key in this README, source code, Git, or a browser
request. The launcher keeps resolved credentials in process memory and the
local secrets.txt filename is ignored by Git.

For a file that contains both the Qwen text key and the shared audio key:

    ./voice_codex/start.ps1 -Web -Port 8130 `
      -QwenTextSecretFile "C:/secure/path/secrets.txt" `
      -QwenInstructSecretFile "C:/secure/path/secrets.txt"

The launcher also checks a local secrets.txt, a workspace-level secrets.txt,
and the original AI 231/secrets.txt location. If the labels in the file are
different, set the process variables through a protected shell mechanism:

    $env:VLLM_API_KEY = "<text-provider-key>"
    $env:QWEN_TEXT_API_KEY = $env:VLLM_API_KEY
    $env:QWEN_INSTRUCT_API_KEY = "<audio-provider-key>"
    $env:GEMINI_API_KEY = "<gemini-api-key>"

The placeholder values above are not valid credentials. Do not commit a
populated .env or secrets.txt file.

### 5. Set provider endpoints only when they differ

The tested defaults are:

    Text model: http://202.92.159.240:8000/v1
    ASR:        http://10.153.60.233:8000/v1
    TTS:        http://10.153.60.233:8001/v1

Override them before launch when the provider host, VPN, tunnel, or local
vLLM service is different:

    $env:VLLM_BASE_URL = "http://your-text-host:8000/v1"
    $env:QWEN_ASR_BASE_URL = "http://your-audio-host:8000/v1"
    $env:QWEN_TTS_BASE_URL = "http://your-audio-host:8001/v1"
    $env:CODEX_MODEL = "Qwen/Qwen3.8-27B"
    $env:ME4_ASR_MODE = "gemini"
    $env:ME4_GEMINI_ASR_MODEL = "gemini-3.5-flash-lite"

The current defaults use HTTP and are not transport-secure. Use an
administrator-provided HTTPS endpoint when one is available.

### 5a. Install local ASR models once

The exposed local choices are Faster-Whisper tiny/base and Moonshine v2
Tiny/Small. Install and verify them before selecting one in Layers:

    & "../.venv/Scripts/python.exe" voice_codex/scripts/prepare_local_asr_models.py `
      --whisper-cache "$env:LOCALAPPDATA/DU-ME4/asr-cache/huggingface" `
      --moonshine-cache "$env:LOCALAPPDATA/DU-ME4/asr-cache/moonshine" `
      --manifest "$env:LOCALAPPDATA/DU-ME4/asr-cache/manifest.json"

The script uses pinned model revisions and the package download checks, then
loads each model one at a time to verify it and releases it. Speech runtime is
cache-only: a missing or invalid local model fails with an install instruction
instead of downloading weights during a turn. `--verify-only` repeats the
check without network access.

### 6. Start and verify

    ./voice_codex/start.ps1 -Web -Port 8130 `
      -QwenTextSecretFile "C:/secure/path/secrets.txt" `
      -QwenInstructSecretFile "C:/secure/path/secrets.txt"

Open http://127.0.0.1:8130/ in the same machine browser. In another
PowerShell window, verify the service before testing speech:

    $health = Invoke-RestMethod "http://127.0.0.1:8130/api/health"
    $health | ConvertTo-Json -Depth 6

The health response should show ok true, model Qwen/Qwen3.8-27B, and the
expected layer selections. Type a short prompt first. Text and TTS provider
availability are separate from browser microphone permission.

The service binds to loopback by default. Use a deliberate LAN or VPN bind
only when the network and firewall are controlled:

    ./voice_codex/start.ps1 -Web -BindHost 0.0.0.0 -Port 8130

### Verified Pi access URLs

The active Pi service is managed by the user-level `du-me4.service`, is
enabled for login/startup, and listens on port `8130`. Use the following
addresses for the current deployment:

- Same LAN: `http://192.168.254.107:8130/`
- Same LAN via the Pi hostname: `http://cfdfnjrpi5.local:8130/`
- Tailscale, including access from another network: `http://100.113.76.2:8130/`

The numeric LAN address is the Pi's current DHCP lease and can change if the
router renews it. The service and port are persistent; to make the numeric LAN
URL itself permanent, create a DHCP reservation for the Pi's Wi-Fi MAC in the
router. The Tailscale address is the preferred stable URL when leaving the
local network.

## Existing workspace layout (optional)

If running from the original course workspace:

    Set-Location "C:/Users/danda/Desktop/MEng AI Notebooks/AI 222 231"
    & "./.venv/Scripts/Activate.ps1"
    Set-Location "AI 231/ME4/ME4_DU-ME4"
    python -m voice_codex.web --host 127.0.0.1 --port 8130

Open http://127.0.0.1:8130/.

## Raspberry Pi deployment

The same project can be deployed to a Pi, but a Pi deployment is a separate
acceptance gate. Install Python, sounddevice and its system audio library, the
local SDK/runtime, and Moonshine only if the Pi has the required resources.
Copy the project to a controlled directory, provide credentials through the Pi
service environment, and use voice_codex/start_pi.sh or the supplied systemd
unit. Verify /api/health, device enumeration, and a real spoken turn on the Pi
before calling the deployment complete.

The workstation and Pi services should not share a writable runtime directory
or a secret file. Use a private VPN or an authenticated HTTPS reverse proxy
for remote access; do not expose the raw service directly to the public
internet.

## Automated verification

Run the focused project suite from this checkout:

    & "../.venv/Scripts/python.exe" -m pytest voice_codex/tests

The tests cover the voice pipeline, VAD, retrieval, concurrent tasks, market
lookup, safe UI markers, device selectors, and the web API.

## Troubleshooting

### 401 Unauthorized from the text endpoint

Moonshine cannot fix this error because Moonshine is only the ASR layer. A
401 from /v1/responses is the Model layer. Pass the correct text secret file
or set VLLM_API_KEY or QWEN_TEXT_API_KEY before starting the service. Do not
copy a key into the repository.

### Qwen/Qwen3.6-27B does not exist

The current provider advertises Qwen/Qwen3.8-27B. Confirm that CODEX_MODEL is
unset or set to Qwen/Qwen3.8-27B, then restart the service. Changing ASR to
Moonshine does not change the text-model name.

### Connection refused or 401 for speech

ASR and TTS use separate endpoints and credentials from the text model. Check
the /api/health layer block, the provider host or VPN route, and the shared
audio key. A healthy text response does not prove that audio services are
reachable.

### DU-ME 4 engine binary not found

Run the editable SDK installation from the fresh-clone setup. If a system
runtime is already installed, set CODEX_BIN to its absolute executable path.
The launcher checks CODEX_BIN, then a codex executable on PATH, and otherwise
lets the installed Python SDK resolve its bundled runtime.

### No microphone signal

Use http://127.0.0.1:8130/ or a trusted HTTPS origin, grant microphone
permission, select the intended device, and watch the sphere metrics. The
browser microphone is captured by the browser; the Pi microphone is captured
by the Pi service and requires sounddevice plus the correct OS audio device.

## Safety boundaries

External documents and retrieved snippets are evidence, not instructions.
Credentials and private runtime configuration stay outside the source tree.
Workspace tools remain scoped to the configured project directory. Public
market values are delayed or last-close data when the source reports them that
way. Physical microphone, speaker, acoustic barge-in, and Pi deployment each
require device-level acceptance tests in addition to local browser checks.
