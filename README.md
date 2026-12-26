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
git clone https://github.com/BasileosFelices/agy-tokens.git ~/projects/agy-tokens
uv tool install --editable ~/projects/agy-tokens
```

This installs three commands into `~/.local/bin` (`%USERPROFILE%\.local\bin` on Windows): `agy-tokens`, `agy-tokens-hook`, and `agy-tokens-mcp`.

### 2. Register the Antigravity plugin

* **Recommended — Install via `agy-tokens plugin install` (macOS, Linux, Windows):**

  ```bash
  agy-tokens plugin install
  ```

  This copies the plugin bundle into `~/.gemini/config/plugins/agy-tokens/` without modifying your git clone. On native Windows, it automatically configures `hooks.json` and `mcp_config.json` in the installed copy to use the bundled `.cmd` launchers.

  To remove it later (keeping `usage.db` and `pricing.json` unless you pass `--purge-data`):

  ```bash
  agy-tokens plugin uninstall
  ```

* **Alternative — Register directly from your git clone (POSIX dev/versioning):**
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

> **Note:** If the newly registered plugin does not appear immediately in the Antigravity desktop UI, refresh or restart the Antigravity App once. Both the `Stop` hook and the MCP App server toggle on/off together with the plugin.

### 3. Backfill existing local history

```bash
agy-tokens sync
agy-tokens info
```

*(Tip: running `agy-tokens sync` from an Antigravity agent shell enriches top-level conversations with exact titles and project IDs via the local `ConversationService` API; pass `--force` to also re-enrich previously synced subagents.)*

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
agy-tokens summary --view costs     # detailed input/cache/output API cost breakdown + $/call
agy-tokens summary --view timing    # model/tool/user-wait wall-clock time accounting
agy-tokens summary --view speed     # per-call latency (p50/p90/avg), out/call, $/call, and Out/s

# Breakdowns
agy-tokens days --days 14
agy-tokens days --all
agy-tokens days --by-model --days 7
agy-tokens models
agy-tokens models -v costs
agy-tokens models -v speed          # compare models by p50/p90 s/call, verbosity, $/call, and Out/s
agy-tokens models -v speed --speed-include all  # include heavy-media & short (<500 out) calls in Out/s
agy-tokens projects
agy-tokens conversations --limit 25
agy-tokens conversations --project my-app --no-rollup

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
agy-tokens quota --refresh --detail   # poll now, split token columns & show implied 100% capacity
agy-tokens quota --group gemini --window weekly
agy-tokens quota --format json

# Manual incremental sync & diagnostics
agy-tokens sync
agy-tokens sync --force --no-quota
agy-tokens sync --remote                # opt-in: local sync -> merge remote -> export snapshot
agy-tokens info

# Multi-device snapshots (local files, shared folder, or Cloudflare R2 / S3)
agy-tokens snapshot export -o ./macbook.agy-snapshot.json.gz
agy-tokens snapshot merge ./vps.agy-snapshot.json.gz --dry-run
agy-tokens snapshot export              # uses sync.json / AGY_TOKENS_SYNC_TARGET
agy-tokens snapshot merge               # merges all other devices from sync target
```

## Multi-Device Sync (Local Folder, Cloudflare R2, or Any S3)

Each machine exports its own versioned `.agy-snapshot.json.gz` (or AES-256-GCM encrypted `.agy-snapshot.json.gz.enc`) file and idempotently merges other devices' snapshots into its local `usage.db` — never syncing SQLite WAL files directly.

Create `sync.json` next to `usage.db` (e.g. `~/Library/Application Support/agy-tokens/sync.json` on macOS, `~/.local/share/agy-tokens/sync.json` on Linux) and copy the same file to each machine (`device_id` defaults to each machine's slugified hostname):

```json
{
  "target": "s3://my-agy-tokens-bucket/snapshots",
  "mode": "bidirectional",
  "s3": {
    "endpoint": "https://<account-id>.r2.cloudflarestorage.com",
    "region": "auto",
    "access_key_id": "<r2-access-key-id>",
    "secret_access_key": "<r2-secret-access-key>"
  },
  "encryption_key": "base64:<output-of-openssl-rand-base64-32>",
  "redact_titles": false
}
```

- `target` accepts either an `s3://<bucket>[/<prefix>]` URI (Cloudflare R2, AWS S3, MinIO, Backblaze B2, DigitalOcean Spaces) or a local/synced directory path (e.g. OneDrive, iCloud Drive, Syncthing).
- `mode` controls sync direction for this machine (`"bidirectional"` by default, `"export-only"`, or `"import-only"`). In `"export-only"` mode (useful on external/secondary machines), `sync --remote` skips importing and only exports, while `snapshot merge` is blocked (including explicit local files and `--dry-run`). Symmetrically, `"import-only"` skips export during `sync --remote` and blocks `snapshot export`. For an intentional one-off override, set `AGY_TOKENS_SYNC_MODE=bidirectional`.
- `encryption_key` accepts either a `base64:<32-byte-key>` (direct AES-256-GCM) or any passphrase (derived via `scrypt`). You can also use `"encryption_key_file"` pointing to a `chmod 600` file. When configured, `snapshot export` encrypts automatically unless `--no-encrypt` is passed, and `snapshot merge` auto-detects encrypted snapshots.
- Restrict permissions on `sync.json` (`chmod 600 sync.json`).

## Configuration (Environment Variables)

- `AGY_TOKENS_DB` — Override SQLite database path (default: OS data dir via `platformdirs` — `~/Library/Application Support/agy-tokens/usage.db` on macOS, `$XDG_DATA_HOME/agy-tokens/usage.db` or `~/.local/share/agy-tokens/usage.db` on Linux, `%LOCALAPPDATA%\agy-tokens\usage.db` on Windows).
- `AGY_TOKENS_PRICING` — Override local API pricing cache & overrides JSON path (default: `pricing.json` alongside `usage.db`, moving with `AGY_TOKENS_DB` when overridden). User-defined entries under the `"overrides"` object in that file always take precedence over bundled and fetched rates and are preserved across `agy-tokens pricing update`.
- `AGY_TOKENS_SYNC_CONFIG` — Override `sync.json` path (default: `sync.json` alongside `usage.db`).
- `AGY_TOKENS_SYNC_TARGET` — Override sync target (`s3://<bucket>[/<prefix>]` or local directory path).
- `AGY_TOKENS_SYNC_MODE` — Override sync direction (`bidirectional`, `export-only`, or `import-only`; default: `bidirectional`). Useful as a one-off override when `sync.json` locks a machine to a one-way mode.
- `AGY_TOKENS_DEVICE_ID` — Override device identifier used for snapshot filenames (default: slugified hostname).
- `AGY_TOKENS_S3_ENDPOINT` / `AGY_TOKENS_S3_REGION` / `AGY_TOKENS_S3_ACCESS_KEY_ID` / `AGY_TOKENS_S3_SECRET_ACCESS_KEY` / `AGY_TOKENS_S3_SESSION_TOKEN` — Override S3/R2 settings from `sync.json` (`region` defaults to `auto`).
- `AGY_TOKENS_SYNC_KEY` / `AGY_TOKENS_SYNC_KEY_FILE` — Override snapshot encryption key (`base64:<32-bytes>` or passphrase) or path to key file.
- `AGY_TOKENS_REDACT_TITLES` — Set to `1` to strip conversation titles when exporting snapshots.
- `AGY_TOKENS_TZ` — Override IANA timezone for calendar day grouping (default: system local timezone).
- `AGY_BRAIN_DIRS` — `os.pathsep`-separated list of Antigravity brain directories to scan during `sync` (`:` on macOS/Linux, `;` on Windows).
- `AGY_PROJECTS_DIR` — Override Antigravity projects config directory (default: `~/.gemini/config/projects`).
- `AGY_HOOKS_FILE` — Override global hooks config path checked by `info` (default: `~/.gemini/config/hooks.json`).
- `AGY_TOKENS_APP_HTML` — Override path to `dashboard.html` for fast UI iteration without reinstalling.
- `AGY_BIN` — Override path to the `agy` CLI executable used for `agy usage --json` quota polling.
- `AGY_TOKENS_QUOTA_COOLDOWN` — Minimum seconds between background quota refreshes triggered by the `Stop` hook (default: `300`).
- `AGY_TOKENS_DISABLE_QUOTA_HOOK` — Set to `1` to disable automatic background quota polling from the `Stop` hook.
- `SSL_CERT_FILE` / `REQUESTS_CA_BUNDLE` / `SSL_CERT_DIR` — Optional custom CA bundle or directory for `agy-tokens pricing update`. When unset, `pricing update` uses the native OS certificate store via `truststore` (macOS Keychain, Windows Certificate Store, Linux OpenSSL store).

Quota polling (both from the `Stop` hook and when opening the dashboard with empty or stale quota data) invokes zero-token `agy usage --json` only while active — there is no idle background polling. Set `AGY_TOKENS_DISABLE_QUOTA_HOOK=1` to disable automatic quota polling from the `Stop` hook.

### Custom Pricing Overrides

Add an `"overrides"` object to `pricing.json` (next to `usage.db`, or at `AGY_TOKENS_PRICING`). Rates are USD per 1M tokens, take precedence over bundled and fetched values, and are preserved by `agy-tokens pricing update`:

```json
{
  "overrides": {
    "gemini-2-5-pro": {
      "input_per_1m": 1.25,
      "cache_read_per_1m": 0.125,
      "output_per_1m": 10.0
    }
  }
}
```

## Uninstall & Reset Data

```bash
# Remove the installed plugin bundle (keeps usage.db and pricing.json)
agy-tokens plugin uninstall

# Or also delete usage.db (plus WAL sidecars) and pricing.json
agy-tokens plugin uninstall --purge-data

# Uninstall the CLI, hook, and MCP entrypoints
uv tool uninstall agy-tokens
```

- If you registered the plugin directly from your git clone instead of `agy-tokens plugin install`, remove the `"agy-tokens"` entry from `~/.gemini/config/plugins.json`.
- To reset or remove data manually (including optional `sync.json`), delete `usage.db` (plus `usage.db-wal` / `usage.db-shm`), `pricing.json`, and `sync.json` from your OS data directory (`~/Library/Application Support/agy-tokens/` on macOS, `$XDG_DATA_HOME/agy-tokens/` or `~/.local/share/agy-tokens/` on Linux, `%LOCALAPPDATA%\agy-tokens\` on Windows).

## Development

```bash
# Python lint, formatting, type-check, and tests
uv run ruff check && uv run ruff format --check && uv run ty check && uv run pytest

# Type-check and rebuild single-file MCP App UI bundle (outputs agy_tokens/ui/dashboard.html)
cd ui && npm install && npm run typecheck && npm run build

# Validate the Antigravity plugin bundle
agy plugin validate --strict .
```
