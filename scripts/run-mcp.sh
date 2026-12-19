#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:/opt/homebrew/bin:/home/linuxbrew/.linuxbrew/bin:/usr/local/bin:$PATH"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

if [[ -x "$HOME/.local/bin/agy-tokens-mcp" ]]; then
  exec "$HOME/.local/bin/agy-tokens-mcp" "$@"
elif [[ -x "$REPO_ROOT/.venv/bin/agy-tokens-mcp" ]]; then
  exec "$REPO_ROOT/.venv/bin/agy-tokens-mcp" "$@"
elif command -v agy-tokens-mcp >/dev/null 2>&1; then
  exec agy-tokens-mcp "$@"
elif command -v uv >/dev/null 2>&1; then
  exec uv run --directory "$REPO_ROOT" agy-tokens-mcp "$@"
else
  echo "agy-tokens-mcp not found. Run 'uv tool install --editable $REPO_ROOT' or 'uv sync'." >&2
  exit 1
fi
