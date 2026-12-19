# agy-tokens

Long-term SQLite token usage tracker and Rich CLI reporter for Google Antigravity (App & CLI).

## Features

- **Long-term SQLite persistence** (`~/.local/share/agy-tokens/usage.db` in WAL mode) — survives deleting conversations or rewinding turns in Antigravity.
- **Exact token breakdown** per model call: `uncached input`, `cached (cache_read)`, `total input`, `cache hit %`, `output`, `total`.
- **Automatic capture via `Stop` hook** (`agy-tokens-hook` — pure stdlib entrypoint with ~30 ms startup, zero Typer/Rich overhead).
- **Rich CLI reports** by day, model, project, and conversation (with subagent roll-up into root conversations), plus JSON and CSV export.

## Usage

```bash
# Overview dashboard
agy-tokens summary
agy-tokens summary --days 7

# Breakdowns
agy-tokens days --days 14
agy-tokens days --by-model --days 7
agy-tokens models
agy-tokens projects
agy-tokens conversations --limit 25
agy-tokens conversations --project jpz --no-rollup

# Single conversation detail (full ID or prefix)
agy-tokens show 04a6eb19

# Manual incremental sync / full backfill
agy-tokens sync
agy-tokens sync --force

# Machine-readable exports and exact counts
agy-tokens days --exact
agy-tokens days --format csv > daily_tokens.csv
agy-tokens projects --format json

# Database & hook status
agy-tokens info
```

## Configuration (Environment Variables)

- `AGY_TOKENS_DB` — Override SQLite database path (default: `~/.local/share/agy-tokens/usage.db`).
- `AGY_TOKENS_TZ` — Override IANA timezone for calendar day grouping (default: system local timezone).
- `AGY_BRAIN_DIRS` — Colon-separated list of Antigravity brain directories to scan during `sync`.
- `AGY_PROJECTS_DIR` — Override Antigravity projects config directory (default: `~/.gemini/config/projects`).
- `AGY_HOOKS_FILE` — Override global hooks config path checked by `info` (default: `~/.gemini/config/hooks.json`).

## Development

```bash
uv run ruff check && uv run ruff format --check && uv run ty check && uv run pytest
```
