---
name: agy-tokens
description: Query local Antigravity token usage, cache hit rates, costs, and quota history via the `agy-tokens` CLI.
---

Run `agy-tokens` in the shell for usage questions (add `--format json` when parsing):

- Overview: `agy-tokens summary [--days N] [--project P] [--model M] [--costs|--timing|--speed]`
- Breakdowns: `days [--by-model]`, `models [--costs|--timing|--speed]`, `projects`, `conversations [--rollup|--no-rollup]`, `show <id-prefix>`
- Quota & pricing: `agy-tokens quota [--window weekly|5h|all] [--group gemini|3p]`, `agy-tokens pricing show`
- Sync & status: `agy-tokens sync [--remote]` (use `--force` to re-enrich older subagents; `--remote` merges & uploads snapshots), `agy-tokens export`, `agy-tokens merge [--dry-run]`, `agy-tokens info`

For the zero-token dashboard UI, open **Plugins → Token Tracker** in the sidebar.
