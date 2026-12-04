#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON_BIN:-${repo_root}/.venv/bin/python}"
bind_host="${JARVIS_BIND_HOST:-0.0.0.0}"
port="${JARVIS_PORT:-8130}"

if [[ ! -x "${python_bin}" ]]; then
  echo "Jarvis Python runtime not found: ${python_bin}" >&2
  exit 1
fi
codex_bin="${CODEX_BIN:-codex}"
if [[ "${codex_bin}" == */* ]]; then
  codex_available=true
  [[ -x "${codex_bin}" ]] || codex_available=false
else
  codex_available=false
  command -v "${codex_bin}" >/dev/null 2>&1 && codex_available=true
fi
if [[ "${codex_available}" != true ]]; then
  echo "Codex runtime not found at ${codex_bin}; install the ARM64 Codex binary first." >&2
  exit 1
fi

export PYTHONPATH="${repo_root}/vendor:${repo_root}/sdk/python/src:${repo_root}${PYTHONPATH:+:${PYTHONPATH}}"
exec "${python_bin}" -m voice_codex.web --host "${bind_host}" --port "${port}"
