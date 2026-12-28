"""Fast, lightweight Antigravity `Stop` / `PostInvocation` hook entrypoint.

Deliberately avoids importing Typer/Rich so hook latency stays ~30-50 ms.
Always emits `{"decision": "allow"}` on stdout and exits 0 (fail-open).
"""

import json
import os
import sys
from datetime import datetime
from pathlib import Path, PurePosixPath

from agy_tokens.config import AppConfig, load_config
from agy_tokens.quota import maybe_spawn_quota_refresh, run_background_quota_refresh
from agy_tokens.sync import SyncReport, sync_single_transcript
from agy_tokens.time_utils import format_utc_iso, utc_now

_BRAIN_SURFACE_NAMES = frozenset({"antigravity", "antigravity-cli", "antigravity-ide"})
HOOK_DEBUG_FLAG_FILENAME = "hook-debug.enabled"
HOOK_DEBUG_LOG_FILENAME = "hook-debug.log"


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


def _resolve_debug_log_path(config: AppConfig) -> Path | None:
    env_path = os.environ.get("AGY_TOKENS_HOOK_DEBUG_LOG", "").strip()
    if env_path:
        return Path(env_path).expanduser()
    data_dir = config.db_path.parent
    if (data_dir / HOOK_DEBUG_FLAG_FILENAME).is_file():
        return data_dir / HOOK_DEBUG_LOG_FILENAME
    return None


def _write_debug_log(
    log_path: Path | None,
    *,
    received_at: datetime,
    outcome: str,
    payload: dict[str, object] | None = None,
    report: SyncReport | None = None,
) -> None:
    if log_path is None:
        return
    record: dict[str, object] = {
        "ts": format_utc_iso(received_at),
        "outcome": outcome,
        "has_ls_address": bool(os.environ.get("ANTIGRAVITY_LS_ADDRESS", "").strip()),
        "has_csrf_token": bool(os.environ.get("ANTIGRAVITY_CSRF_TOKEN", "").strip()),
        "has_env_project_id": bool(os.environ.get("ANTIGRAVITY_PROJECT_ID", "").strip()),
        "env_project_is_outside": os.environ.get("ANTIGRAVITY_PROJECT_ID", "").strip() == "outside-of-project",
    }
    if payload is not None:
        transcript_raw = _str_or_none(payload.get("transcriptPath"))
        raw_ws = payload.get("workspacePaths")
        cwd = _str_or_none(payload.get("cwd"))
        record.update(
            {
                "event": _str_or_none(payload.get("hookEventName")),
                "conversation_id": _str_or_none(payload.get("conversationId")),
                "root_conversation_id": _str_or_none(payload.get("rootConversationId")),
                "termination_reason": _str_or_none(payload.get("terminationReason")),
                "fully_idle": payload.get("fullyIdle"),
                "execution_num": payload.get("executionNum"),
                "transcript_exists": Path(transcript_raw).expanduser().is_file() if transcript_raw else False,
                "workspace_count": len(raw_ws) if isinstance(raw_ws, list) else 0,
                "has_cwd": cwd is not None,
                "cwd_in_brain": _is_inside_brain_dir(cwd) if cwd is not None else False,
            },
        )
    if report is not None:
        record.update(
            {
                "transcripts_parsed": report.transcripts_parsed,
                "invocations_inserted": report.invocations_inserted,
                "api_enriched": report.api_enriched,
            },
        )
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    except OSError:
        return


def handle_hook_payload(raw_stdin: str, *, received_at: datetime | None = None) -> None:
    """Parse hook JSON payload and sync the referenced transcript into SQLite."""
    stop_completed_at = received_at if received_at is not None else utc_now()
    config = load_config()
    debug_log_path = _resolve_debug_log_path(config)
    if not raw_stdin.strip():
        _write_debug_log(debug_log_path, received_at=stop_completed_at, outcome="skipped_empty_stdin")
        return
    try:
        payload = json.loads(raw_stdin)
    except ValueError:
        _write_debug_log(debug_log_path, received_at=stop_completed_at, outcome="error:JSONDecodeError")
        raise
    if not isinstance(payload, dict):
        _write_debug_log(debug_log_path, received_at=stop_completed_at, outcome="skipped_non_dict")
        return

    transcript_raw = _str_or_none(payload.get("transcriptPath"))
    if transcript_raw is None:
        _write_debug_log(
            debug_log_path,
            received_at=stop_completed_at,
            outcome="skipped_no_transcript_path",
            payload=payload,
        )
        return

    try:
        report = sync_single_transcript(
            config,
            transcript_path=Path(transcript_raw),
            conversation_id=_str_or_none(payload.get("conversationId")),
            root_conversation_id=_str_or_none(payload.get("rootConversationId")),
            workspace_paths=_extract_workspaces(payload),
            last_user_input=_str_or_none(payload.get("lastUserInput")),
            use_api=True,
            stop_completed_at=stop_completed_at,
        )
    except Exception as exc:
        _write_debug_log(
            debug_log_path,
            received_at=stop_completed_at,
            outcome=f"error:{type(exc).__name__}",
            payload=payload,
        )
        raise

    _write_debug_log(
        debug_log_path,
        received_at=stop_completed_at,
        outcome="synced",
        payload=payload,
        report=report,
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
