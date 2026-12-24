"""Fast, lightweight Antigravity `Stop` / `PostInvocation` hook entrypoint.

Deliberately avoids importing Typer/Rich so hook latency stays ~30-50 ms.
Always emits `{"decision": "allow"}` on stdout and exits 0 (fail-open).
"""

import json
import sys
from datetime import datetime
from pathlib import Path, PurePosixPath

from agy_tokens.config import load_config
from agy_tokens.quota import maybe_spawn_quota_refresh, run_background_quota_refresh
from agy_tokens.sync import sync_single_transcript
from agy_tokens.time_utils import utc_now

_BRAIN_SURFACE_NAMES = frozenset({"antigravity", "antigravity-cli", "antigravity-ide"})


def _str_or_none(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _is_inside_brain_dir(raw_cwd: str) -> bool:
    parts = [part.lower() for part in PurePosixPath(raw_cwd.replace("\\", "/")).parts]
    return any(
        parts[i] == ".gemini" and parts[i + 1] in _BRAIN_SURFACE_NAMES and parts[i + 2] == "brain"
        for i in range(max(len(parts) - 2, 0))
    )


def _read_stdin_text() -> str:
    buf = getattr(sys.stdin, "buffer", None)
    if buf is not None:
        return buf.read().decode("utf-8", errors="replace")
    return sys.stdin.read()


def _extract_workspaces(payload: dict[str, object]) -> list[str]:
    raw_ws = payload.get("workspacePaths")
    if isinstance(raw_ws, list):
        workspaces = [item.strip() for item in raw_ws if isinstance(item, str) and item.strip()]
        if workspaces:
            return workspaces

    cwd = _str_or_none(payload.get("cwd"))
    if cwd is not None and not _is_inside_brain_dir(cwd):
        return [cwd]
    return []


def handle_hook_payload(raw_stdin: str, *, received_at: datetime | None = None) -> None:
    """Parse hook JSON payload and sync the referenced transcript into SQLite."""
    stop_completed_at = received_at if received_at is not None else utc_now()
    if not raw_stdin.strip():
        return
    payload = json.loads(raw_stdin)
    if not isinstance(payload, dict):
        return

    transcript_raw = _str_or_none(payload.get("transcriptPath"))
    if transcript_raw is None:
        return

    config = load_config()
    sync_single_transcript(
        config,
        transcript_path=Path(transcript_raw),
        conversation_id=_str_or_none(payload.get("conversationId")),
        root_conversation_id=_str_or_none(payload.get("rootConversationId")),
        workspace_paths=_extract_workspaces(payload),
        last_user_input=_str_or_none(payload.get("lastUserInput")),
        use_api=True,
        stop_completed_at=stop_completed_at,
    )
    try:
        maybe_spawn_quota_refresh(config)
    except Exception as exc:  # noqa: BLE001 — Quota refresh spawn must never break transcript sync.
        sys.stderr.write(f"agy-tokens-hook quota warning: {exc}\n")


def main() -> None:
    """CLI entrypoint for `agy-tokens-hook` (and `agy-tokens hook`)."""
    if sys.argv[1:2] == ["--refresh-quota"]:
        try:
            run_background_quota_refresh(load_config())
        except Exception as exc:  # noqa: BLE001 — Detached worker must exit cleanly.
            sys.stderr.write(f"agy-tokens-hook quota warning: {exc}\n")
        return

    try:
        raw = _read_stdin_text()
        handle_hook_payload(raw)
    except Exception as exc:  # noqa: BLE001 — Hook must fail open and never block the agent loop.
        sys.stderr.write(f"agy-tokens-hook warning: {exc}\n")
    finally:
        sys.stdout.write('{"decision": "allow"}\n')
        sys.stdout.flush()


if __name__ == "__main__":
    main()
