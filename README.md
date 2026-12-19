# agy-tokens

Long-term SQLite token usage tracker for **Google Antigravity** (Desktop App & CLI) — shipped as both a **Rich terminal CLI** and a **zero-token Antigravity MCP App plugin** in one repository.

## Features

- **Long-term SQLite persistence** (`usage.db` in WAL mode under your OS-standard user data dir — `~/Library/Application Support/agy-tokens/` on macOS, `$XDG_DATA_HOME/agy-tokens/` or `~/.local/share/agy-tokens/` on Linux, `%LOCALAPPDATA%\agy-tokens\` on Windows) — survives deleting conversations or rewinding turns in Antigravity.
- **Exact token breakdown** per model call: `uncached input`, `cached (cache_read)`, `total input`, `cache hit %`, `output`, and `total`.
- **Zero-token in-app dashboard (MCP App):** Open directly from **Plugins** in the left sidebar (`global` full-page view) or beside your chat from **Overview → Plugins** / side-panel **`+`** (`aux_pane`) without spending any LLM tokens.
- **Automatic `Stop` hook** (`agy-tokens-hook`, lightweight fast path, ~30–50 ms) records new model calls and links subagents to their root conversation & project at the end of every turn.
- **Rich CLI reports** by day, model, project, conversation (with subagent roll-up), and weekly/5h quota cycles (with burndown & unused-quota estimates), plus JSON and CSV export.

---

## Setup on a New Machine

Prerequisites: [`uv`](https://docs.astral.sh/uv/) (Python 3.13+). Node.js is only needed if you edit the frontend under `ui/` (the compiled `agy_tokens/ui/dashboard.html` is committed directly in the package).

### 1. Clone and install the CLI + hook/MCP entrypoints

```bash
git clone <your-repo-url> ~/projects/agy-tokens
uv tool install --editable ~/projects/agy-tokens
```

This installs three commands into `~/.local/bin` (`%USERPROFILE%\.local\bin` on Windows): `agy-tokens`, `agy-tokens-hook`, and `agy-tokens-mcp`.

### 2. Register the Antigravity plugin

Choose **one** of these two options:

* **Option A — Register directly from your git clone (recommended for dev/versioning):**
  Add `"agy-tokens"` to `~/.gemini/config/plugins.json`:

  ```json
  {
    "entries": [
      {
        "path": "~/projects",
        "include_only": ["agy-tokens"]
      }
    ]
  }
  ```

* **Option B — Copy-install via Antigravity CLI:**

  ```bash
  agy plugin validate --strict ~/projects/agy-tokens
  agy plugin install ~/projects/agy-tokens
  ```

> **Note:** If the newly registered plugin does not appear immediately in the Antigravity desktop UI, refresh or restart the Antigravity App once. Both the `Stop` hook and the MCP App server toggle on/off together with the plugin.

#### Windows Setup

The default `hooks.json` and `mcp_config.json` target the POSIX `.sh` launchers (`run-hook.sh` / `run-mcp.sh`). On native Windows, switch them to the bundled `.cmd` launchers:

* **`hooks.json`:**
  ```json
  {
    "agy-token-tracker": {
      "Stop": [
        {
          "type": "command",
          "command": "scripts\\run-hook.cmd",
          "timeout": 10
        }
      ]
    }
  }
  ```

* **`mcp_config.json`:**
  ```json
  {
    "mcpServers": {
      "tracker": {
        "command": "cmd",
        "args": ["/c", "${PLUGIN_ROOT}\\scripts\\run-mcp.cmd"]
      }
    }
  }
  ```

*(Alternatively, if `%USERPROFILE%\.local\bin` is on your Windows User `PATH` after `uv tool install --editable`, you can point `hooks.json` to `"agy-tokens-hook"` and `mcp_config.json` to `"command": "agy-tokens-mcp"` directly with no wrapper script.)*

### 3. Backfill existing local history

```bash
agy-tokens sync
agy-tokens info
```

*(Tip: running `agy-tokens sync` from an Antigravity agent shell once also enriches historical conversations with exact titles, project IDs, and subagent parent links via the local `ConversationService` API.)*

---

## Using the In-App Dashboard (0 LLM Tokens)

Once enabled in Antigravity App:

- **Full-page view:** Click **Plugins → Token Tracker** in the left sidebar.
- **Side panel beside chat:** Open **Overview → Plugins → Token Tracker** (or the side-panel **`+`** menu), and optionally right-click the tab → **Pin Tab**.
- Click **↻ Sync** anytime to pull live mid-turn tokens; click any conversation row to inspect its models and subagents, or click any project to filter the dashboard.

---

## CLI Usage

```bash
# Overview dashboard
agy-tokens summary
agy-tokens summary --days 7
agy-tokens summary --costs          # detailed input/cache/output API cost breakdown

# Breakdowns
agy-tokens days --days 14
agy-tokens days --all
agy-tokens days --by-model --days 7
agy-tokens models
agy-tokens models --costs
agy-tokens projects
agy-tokens conversations --limit 25
agy-tokens conversations --project jpz --no-rollup

# Single conversation detail (full UUID or prefix)
agy-tokens show 04a6eb19

# API pricing rates (bundled defaults, optional on-demand fetch + local overrides)
agy-tokens pricing show
agy-tokens pricing show --all
agy-tokens pricing update --source openrouter   # or --source litellm

# Exact comma-separated numbers & machine-readable exports
agy-tokens days --exact
agy-tokens days --format csv > daily_tokens.csv
agy-tokens projects --format json

# Live quota limits & weekly cycle history (uses zero-token `agy usage --json`)
agy-tokens quota
agy-tokens quota --refresh --costs    # poll now & show implied 100% weekly capacity
agy-tokens quota --group gemini --window weekly
agy-tokens quota --format json

# Manual incremental sync & diagnostics
agy-tokens sync
agy-tokens sync --force --no-quota
agy-tokens info
```

## Configuration (Environment Variables)

- `AGY_TOKENS_DB` — Override SQLite database path (default: OS data dir via `platformdirs` — `~/Library/Application Support/agy-tokens/usage.db` on macOS, `$XDG_DATA_HOME/agy-tokens/usage.db` or `~/.local/share/agy-tokens/usage.db` on Linux, `%LOCALAPPDATA%\agy-tokens\usage.db` on Windows).
- `AGY_TOKENS_PRICING` — Override local API pricing cache & overrides JSON path (default: `pricing.json` alongside `usage.db` in the OS data dir). User-defined entries under the `"overrides"` object in that file always take precedence over bundled and fetched rates and are preserved across `agy-tokens pricing update`.
- `AGY_TOKENS_TZ` — Override IANA timezone for calendar day grouping (default: system local timezone).
- `AGY_BRAIN_DIRS` — `os.pathsep`-separated list of Antigravity brain directories to scan during `sync` (`:` on macOS/Linux, `;` on Windows).
- `AGY_PROJECTS_DIR` — Override Antigravity projects config directory (default: `~/.gemini/config/projects`).
- `AGY_HOOKS_FILE` — Override global hooks config path checked by `info` (default: `~/.gemini/config/hooks.json`).
- `AGY_TOKENS_APP_HTML` — Override path to `dashboard.html` for fast UI iteration without reinstalling.
- `AGY_BIN` — Override path to the `agy` CLI executable used for `agy usage --json` quota polling.
- `AGY_TOKENS_QUOTA_COOLDOWN` — Minimum seconds between background quota refreshes triggered by the `Stop` hook (default: `300`).
- `AGY_TOKENS_DISABLE_QUOTA_HOOK` — Set to `1` to disable automatic background quota polling from the `Stop` hook.
- `SSL_CERT_FILE` / `REQUESTS_CA_BUNDLE` / `SSL_CERT_DIR` — Optional custom CA bundle or directory for `agy-tokens pricing update`. When unset, `pricing update` uses the native OS certificate store via `truststore` (macOS Keychain, Windows Certificate Store, Linux OpenSSL store).

## Development

```bash
# Python lint, formatting, type-check, and tests
uv run ruff check && uv run ruff format --check && uv run ty check && uv run pytest

# Rebuild single-file MCP App UI bundle (outputs agy_tokens/ui/dashboard.html)
cd ui && npm install && npm run build

# Validate the Antigravity plugin bundle
agy plugin validate --strict .
```
