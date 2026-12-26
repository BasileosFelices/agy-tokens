---
name: agy-tokens
description: Query local Antigravity token usage, cache hit rates, costs, and quota history via the `agy-tokens` CLI.
---

Run `agy-tokens` in the shell for usage questions (add `--format json` when parsing):

- Overview: `agy-tokens summary [--days N] [--project P] [--model M] [--view tokens|costs|timing|speed]`
- Breakdowns: `days [--by-model]`, `models [--view tokens|costs|timing|speed]`, `projects`, `conversations [--rollup|--no-rollup]`, `show <id-prefix>`
- Quota & pricing: `agy-tokens quota [--window weekly|5h|all] [--group gemini|3p] [--detail]`, `agy-tokens pricing show`
- Sync & status: `agy-tokens sync [--remote] [--format text|json]` (use `--force` to re-enrich older subagents; `--remote` merges/exports per `sync.json` `mode`: `bidirectional`, `export-only`, `import-only`), `agy-tokens snapshot export`, `agy-tokens snapshot merge [--dry-run]`, `agy-tokens info`

For the zero-token dashboard UI, open **Plugins → Token Tracker** in the sidebar.
