param(
    [string]$Text,
    [switch]$Voice,
    [switch]$NoTts,
    [string]$QwenInstructSecretFile = '',
    [string]$QwenTextSecretFile = '',
    [switch]$Web,
    [int]$Port = 8130,
    [string]$BindHost = '127.0.0.1'
)

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$workspaceCandidates = @(
    $repoRoot,
    (Join-Path $repoRoot '..'),
    (Join-Path $repoRoot '..\..'),
    (Join-Path $repoRoot '..\..\..'),
    (Join-Path $repoRoot '..\..\..\..')
) | ForEach-Object {
    try { (Resolve-Path -LiteralPath $_ -ErrorAction Stop).Path } catch { }
} | Select-Object -Unique
$workspaceRoot = $null
$python = $null
foreach ($candidate in $workspaceCandidates) {
    $candidatePython = Join-Path $candidate '.venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $candidatePython -PathType Leaf) {
        $workspaceRoot = $candidate
        $python = $candidatePython
        break
    }
}
if ($null -eq $python) {
    $workspaceRoot = $repoRoot
    $python = Join-Path $workspaceRoot '.venv\Scripts\python.exe'
    throw "Python environment was not found. Create .venv in the clone, its parent, or the shared workspace, then install sdk/python. Expected $python"
}

function Get-SecretLineValue {
    param(
        [string[]]$Lines,
        [string]$Pattern
    )
    foreach ($line in $Lines) {
        if ($line -match $Pattern) {
            $candidate = $Matches['value'].Trim().Trim('`"''')
            if (-not [string]::IsNullOrWhiteSpace($candidate)) {
                return $candidate
            }
        }
    }
    return $null
}

function Get-SecretLastToken {
    param(
        [string[]]$Lines,
        [string]$Pattern
    )
    foreach ($line in $Lines) {
        if ($line -match $Pattern) {
            $tokens = $line.Trim() -split '\s+'
            if ($tokens.Count -gt 0) {
                $candidate = $tokens[-1].Trim().Trim('`"''')
                if (-not [string]::IsNullOrWhiteSpace($candidate)) {
                    return $candidate
                }
            }
        }
    }
    return $null
}

$secretCandidates = @()
if (-not [string]::IsNullOrWhiteSpace($QwenTextSecretFile)) {
    $secretCandidates += $QwenTextSecretFile
}
if (-not [string]::IsNullOrWhiteSpace($QwenInstructSecretFile)) {
    $secretCandidates += $QwenInstructSecretFile
}
$secretCandidates += @(
    (Join-Path $repoRoot 'secrets.txt'),
    (Join-Path $workspaceRoot 'secrets.txt'),
    (Join-Path $workspaceRoot 'AI 231\secrets.txt')
)
$me4SecretFile = $secretCandidates |
    Where-Object { -not [string]::IsNullOrWhiteSpace($_) -and (Test-Path -LiteralPath $_ -PathType Leaf) } |
    Select-Object -First 1
$me4SecretLines = if (Test-Path -LiteralPath $me4SecretFile -PathType Leaf) {
    [IO.File]::ReadAllLines($me4SecretFile)
} else { @() }
if ([string]::IsNullOrWhiteSpace($QwenTextSecretFile) -and -not [string]::IsNullOrWhiteSpace($me4SecretFile)) {
    $QwenTextSecretFile = $me4SecretFile
}

# Resolve a real native runtime path before Python starts. A stale inherited
# CODEX_BIN (for example, a display label from an older launcher) must not win
# over the installed desktop runtime. The Python SDK cannot run the npm shim;
# it needs the executable itself.
$codexCandidates = @()
if (-not [string]::IsNullOrWhiteSpace($env:CODEX_BIN)) { $codexCandidates += $env:CODEX_BIN }
if (-not [string]::IsNullOrWhiteSpace($env:CODEX_APP_RUNTIME_CLI_PATH)) { $codexCandidates += $env:CODEX_APP_RUNTIME_CLI_PATH }
$codexCommand = Get-Command 'codex.exe' -ErrorAction SilentlyContinue
if ($null -eq $codexCommand) { $codexCommand = Get-Command 'codex' -ErrorAction SilentlyContinue }
if ($null -ne $codexCommand -and -not [string]::IsNullOrWhiteSpace($codexCommand.Source)) {
    $codexCandidates += $codexCommand.Source
}
$codexCandidates += @(
    (Join-Path $env:APPDATA 'npm\node_modules\@openai\codex\node_modules\@openai\codex-win32-x64\vendor\x86_64-pc-windows-msvc\bin\codex.exe'),
    (Join-Path $env:APPDATA 'npm\node_modules\@openai\codex\node_modules\@openai\codex-win32-x64\vendor\x86_64-pc-windows-msvc\codex.exe')
)
$resolvedCodexBin = $codexCandidates |
    Where-Object { -not [string]::IsNullOrWhiteSpace($_) -and (Test-Path -LiteralPath $_ -PathType Leaf) } |
    Select-Object -First 1
if (-not [string]::IsNullOrWhiteSpace($resolvedCodexBin)) {
    $env:CODEX_BIN = $resolvedCodexBin
} else {
    Remove-Item Env:CODEX_BIN -ErrorAction SilentlyContinue
    # The Python SDK may resolve its bundled runtime when the published
    # codex-cli-bin package is installed in the selected .venv.
}

# Existing Qwen services used by the ME3 handoff. Explicit environment values
# win, which keeps this launcher compatible with a local stack or Pi tunnel.
if ([string]::IsNullOrWhiteSpace($env:VLLM_BASE_URL)) {
    $env:VLLM_BASE_URL = 'http://202.92.159.240:8000/v1'
}
if ([string]::IsNullOrWhiteSpace($env:QWEN_ASR_BASE_URL)) {
    $env:QWEN_ASR_BASE_URL = if (-not [string]::IsNullOrWhiteSpace($env:QWEN_INSTRUCT_ASR_BASE_URL)) {
        $env:QWEN_INSTRUCT_ASR_BASE_URL
    } else {
        'http://10.153.60.233:8000/v1'
    }
}
if ([string]::IsNullOrWhiteSpace($env:QWEN_TTS_BASE_URL)) {
    $env:QWEN_TTS_BASE_URL = if (-not [string]::IsNullOrWhiteSpace($env:QWEN_INSTRUCT_TTS_BASE_URL)) {
        $env:QWEN_INSTRUCT_TTS_BASE_URL
    } else {
        'http://10.153.60.233:8001/v1'
    }
}
# The desktop UI proxies Pi microphone and speaker discovery/playback through
# the Pi's Tailscale address. Override this for a different Pi or a LAN-only
# setup. The Pi launcher itself leaves this unset and uses local devices.
if ([string]::IsNullOrWhiteSpace($env:ME4_PI_SERVICE_URL)) {
    $env:ME4_PI_SERVICE_URL = 'http://100.113.76.2:8130'
}
$env:QWEN_ASR_MODEL = if ([string]::IsNullOrWhiteSpace($env:QWEN_ASR_MODEL)) {
    'Qwen/Qwen2-Audio-7B-Instruct'
} else { $env:QWEN_ASR_MODEL }
$env:QWEN_TTS_MODEL = if ([string]::IsNullOrWhiteSpace($env:QWEN_TTS_MODEL)) {
    'Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice'
} else { $env:QWEN_TTS_MODEL }
$env:QWEN_TTS_VOICE = if ([string]::IsNullOrWhiteSpace($env:QWEN_TTS_VOICE)) {
    'aiden'
} else { $env:QWEN_TTS_VOICE }
# ASR is selected explicitly through ME4_ASR_MODE or the Layers panel. Do not
# seed a primary-plus-fallback chain; the selected provider is the only one
# invoked for a turn.
$env:ME4_ASR_FALLBACK_BASE_URL = if ([string]::IsNullOrWhiteSpace($env:ME4_ASR_FALLBACK_BASE_URL)) {
    'https://api.openai.com/v1'
} else { $env:ME4_ASR_FALLBACK_BASE_URL }
$env:ME4_ASR_FALLBACK_MODEL = if ([string]::IsNullOrWhiteSpace($env:ME4_ASR_FALLBACK_MODEL)) {
    'whisper-1'
} else { $env:ME4_ASR_FALLBACK_MODEL }
$env:ME4_ASR_FALLBACK_API_KEY_ENV = if ([string]::IsNullOrWhiteSpace($env:ME4_ASR_FALLBACK_API_KEY_ENV)) {
    'OPENAI_API_KEY'
} else { $env:ME4_ASR_FALLBACK_API_KEY_ENV }
# Local ASR weights live in a private application cache. The runtime is
# cache-only; populate this directory explicitly with
# scripts/prepare_local_asr_models.py before selecting a local model.
$localAsrCacheRoot = Join-Path $env:LOCALAPPDATA 'DU-ME4\asr-cache'
$env:ME4_ASR_FALLBACK_MODEL_DIR = if ([string]::IsNullOrWhiteSpace($env:ME4_ASR_FALLBACK_MODEL_DIR)) {
    Join-Path $localAsrCacheRoot 'huggingface'
} else { $env:ME4_ASR_FALLBACK_MODEL_DIR }
$env:ME4_MOONSHINE_MODEL_DIR = if ([string]::IsNullOrWhiteSpace($env:ME4_MOONSHINE_MODEL_DIR)) {
    Join-Path $localAsrCacheRoot 'moonshine'
} else { $env:ME4_MOONSHINE_MODEL_DIR }

# Resolve the LLM key from an explicit Qwen3.8 process credential, the
# protected Qwen handoff file, or the existing user-scoped DPAPI helper. It
# remains in this PowerShell process and is inherited by the Python child in
# memory only.
$llmKey = $null
if (-not [string]::IsNullOrWhiteSpace($env:QWEN_TEXT_API_KEY)) {
    $llmKey = $env:QWEN_TEXT_API_KEY
}
if ($null -eq $llmKey) {
    if ([string]::IsNullOrWhiteSpace($QwenTextSecretFile)) {
        $QwenTextSecretFile = Join-Path $workspaceRoot 'AI 231\secrets.txt'
    }
    if (Test-Path -LiteralPath $QwenTextSecretFile -PathType Leaf) {
        $textSecretLines = [IO.File]::ReadAllLines($QwenTextSecretFile)
        $llmKey = Get-SecretLastToken $textSecretLines '(?i)^\s*Qwen\s*3\.(?:6|8).*?:.*$'
    }
}
if ($null -eq $llmKey -and $me4SecretLines.Count -gt 0) {
    $llmKey = Get-SecretLastToken $me4SecretLines '(?i)^\s*Qwen\s*3\.(?:6|8).*?:.*$'
}
foreach ($scope in 'Process', 'User', 'Machine') {
    if ($null -eq $llmKey) {
        $value = [Environment]::GetEnvironmentVariable('VLLM_API_KEY', $scope)
        if (-not [string]::IsNullOrWhiteSpace($value)) { $llmKey = $value; break }
    }
}
if ($null -eq $llmKey) {
    $helper = Join-Path $env:USERPROFILE '.codex\Get-VllmApiKey.ps1'
    if (Test-Path -LiteralPath $helper -PathType Leaf) {
        try {
            $resolved = & powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File $helper
            if (-not [string]::IsNullOrWhiteSpace($resolved)) { $llmKey = $resolved.Trim() }
        } catch { }
    }
}
if ($null -ne $llmKey -and [string]::IsNullOrWhiteSpace($env:QWEN_TEXT_API_KEY)) {
    $env:QWEN_TEXT_API_KEY = $llmKey
}
if ($null -ne $llmKey -and [string]::IsNullOrWhiteSpace($env:VLLM_API_KEY)) {
    $env:VLLM_API_KEY = $llmKey
}

# Resolve the shared Qwen Instruct audio key from explicit process values or
# the protected handoff file used by the existing Qwen voice deployment.
$audioKey = $env:QWEN_INSTRUCT_API_KEY
if ([string]::IsNullOrWhiteSpace($audioKey)) { $audioKey = $env:QWEN_ASR_API_KEY }
if ([string]::IsNullOrWhiteSpace($audioKey)) { $audioKey = $env:QWEN_TTS_API_KEY }
if ([string]::IsNullOrWhiteSpace($QwenInstructSecretFile)) {
    $QwenInstructSecretFile = if (-not [string]::IsNullOrWhiteSpace($QwenTextSecretFile)) {
        $QwenTextSecretFile
    } else {
        Join-Path $workspaceRoot 'Secrets New ME3 Model Qwen Instruct.txt'
    }
}
if ([string]::IsNullOrWhiteSpace($audioKey) -and (Test-Path -LiteralPath $QwenInstructSecretFile -PathType Leaf)) {
    $protectedLines = [IO.File]::ReadAllLines($QwenInstructSecretFile)
    $audioKey = Get-SecretLineValue $protectedLines '(?i)API\s*Key.*?\bis\s+(?<value>.+?)\s*$'
}
if ([string]::IsNullOrWhiteSpace($audioKey) -and $me4SecretLines.Count -gt 0) {
    $audioKey = Get-SecretLineValue $me4SecretLines '(?i)^\s*.*\bAPI\s+Key.*?(?<value>\S+)\s*$'
}
if (-not [string]::IsNullOrWhiteSpace($audioKey)) {
    $env:QWEN_INSTRUCT_API_KEY = $audioKey
    $env:QWEN_ASR_API_KEY = $audioKey
    $env:QWEN_TTS_API_KEY = $audioKey
}

# Seed GitHub CLI/API access for the native Codex child from the same protected
# handoff. The token is inherited in memory only; it is never written to the
# Codex config, repository, logs, or handoff.
$githubToken = $env:GITHUB_TOKEN
if ([string]::IsNullOrWhiteSpace($githubToken)) { $githubToken = $env:GH_TOKEN }
if ([string]::IsNullOrWhiteSpace($QwenTextSecretFile)) {
    $QwenTextSecretFile = Join-Path $workspaceRoot 'AI 231\secrets.txt'
}
if ([string]::IsNullOrWhiteSpace($githubToken) -and (Test-Path -LiteralPath $QwenTextSecretFile -PathType Leaf)) {
    $githubSecretLines = [IO.File]::ReadAllLines($QwenTextSecretFile)
    foreach ($line in $githubSecretLines) {
        if ($line -match '(?i)GitHub\s+token\s*[:=]\s*(.+?)\s*$') {
            $candidate = $Matches[1].Trim().Trim('`"''')
            if (-not [string]::IsNullOrWhiteSpace($candidate)) {
                $githubToken = $candidate
                break
            }
        }
    }
}
if (-not [string]::IsNullOrWhiteSpace($githubToken)) {
    $env:GITHUB_TOKEN = $githubToken
    $env:GH_TOKEN = $githubToken
}

# Keep the other explicitly supplied providers available to ME4 child tools
# without writing them into the repository or Codex configuration.
if ([string]::IsNullOrWhiteSpace($env:GEMINI_API_KEY) -and $me4SecretLines.Count -gt 0) {
    $env:GEMINI_API_KEY = Get-SecretLineValue $me4SecretLines '(?i)^\s*Gemini\s*:\s*(?<value>.+?)\s*$'
}
if ([string]::IsNullOrWhiteSpace($env:OPENAI_API_KEY) -and $me4SecretLines.Count -gt 0) {
    $env:OPENAI_API_KEY = Get-SecretLineValue $me4SecretLines '(?i)^\s*OpenAI\s*:\s*(?<value>.+?)\s*$'
}

$env:PYTHONPATH = "$repoRoot\sdk\python\src;$repoRoot"
$args = if ($Web) {
    @('-m', 'voice_codex.web', '--host', $BindHost, '--port', "$Port")
} else {
    @('-m', 'voice_codex.cli')
}
if (-not $Web) {
    if ($Text) { $args += @('--text', $Text) }
    if ($Voice) { $args += '--voice' }
    if ($NoTts) { $args += '--no-tts' }
}
& $python @args
exit $LASTEXITCODE

