#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:/opt/homebrew/bin:/home/linuxbrew/.linuxbrew/bin:/usr/local/bin:$PATH"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

if [[ -x "$HOME/.local/bin/agy-tokens-hook" ]]; then
  exec "$HOME/.local/bin/agy-tokens-hook" "$@"
elif [[ -x "$REPO_ROOT/.venv/bin/agy-tokens-hook" ]]; then
  exec "$REPO_ROOT/.venv/bin/agy-tokens-hook" "$@"
elif command -v agy-tokens-hook >/dev/null 2>&1; then
  exec agy-tokens-hook "$@"
elif command -v uv >/dev/null 2>&1; then
  exec uv run --directory "$REPO_ROOT" agy-tokens-hook "$@"
else
  # Fail open so the hook never blocks Antigravity.
  echo '{"decision": "allow"}'
fi
