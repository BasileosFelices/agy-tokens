"""Stdlib-only quota collector using the official zero-token `agy usage --json` command."""

import contextlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from agy_tokens.config import AppConfig
from agy_tokens.db import (
    QuotaBucketSample,
    acquire_quota_worker_lease,
    claim_quota_refresh_spawn,
    clear_quota_refresh_cooldown,
    open_db,
    record_quota_poll_failure,
    record_quota_poll_success,
    release_quota_worker_lease,
    write_transaction,
)
from agy_tokens.exceptions import QuotaError, StorageError
from agy_tokens.time_utils import format_utc_iso, parse_utc_timestamp, utc_now_iso

QuotaGroupKey = Literal["gemini", "3p"]

_POSIX_FALLBACK_AGY_PATHS: tuple[Path, ...] = (
    Path("/opt/homebrew/bin/agy"),
    Path("/home/linuxbrew/.linuxbrew/bin/agy"),
    Path("/usr/local/bin/agy"),
)
_TP_MODEL_PREFIXES = ("claude", "gpt", "o1", "o3", "o4", "chatgpt")
_ERROR_DETAIL_MAX_LEN = 240


@dataclass(frozen=True, slots=True)
class QuotaRefreshResult:
    """Outcome of a single live quota poll and persistence attempt."""

    ok: bool
    sampled_at: str
    buckets_seen: int
    cycles_touched: int
    snapshots_inserted: int
    warning: str | None = None


def classify_model_quota_group(model_name: str) -> QuotaGroupKey | None:
    """Map an Antigravity or provider model name to its quota group (`gemini` or `3p`)."""
    raw = model_name.strip().lower()
    if not raw or raw == "unknown":
        return None

    if "/" in raw:
        provider, leaf = raw.split("/", 1)
        if provider == "google":
            return "gemini"
        if provider in {"anthropic", "openai"}:
            return "3p"
        raw = leaf

    if raw.startswith("gemini"):
        return "gemini"
    if raw.startswith(_TP_MODEL_PREFIXES):
        return "3p"
    return None


def bucket_quota_group(bucket_id: str, group_name: str = "") -> QuotaGroupKey | None:
    """Map a quota `bucket_id` / `group_name` to its canonical group key (`gemini` or `3p`)."""
    bid = bucket_id.strip().lower()
    gname = group_name.strip().lower()
    if bid.startswith("gemini-") or "gemini" in gname:
        return "gemini"
    if bid.startswith("3p-") or "claude" in gname or "gpt" in gname:
        return "3p"
    return None


def _fallback_agy_paths() -> tuple[Path, ...]:
    local_bin = Path.home() / ".local" / "bin"
    if sys.platform == "win32":
        return (local_bin / "agy.exe",)
    return (*_POSIX_FALLBACK_AGY_PATHS, local_bin / "agy")


def resolve_agy_binary(explicit: str | None = None) -> str | None:
    """Locate the `agy` CLI executable using explicit override, `PATH`, or standard install paths."""
    if explicit is not None and explicit.strip():
        candidate = explicit.strip()
        expanded = Path(candidate).expanduser()
        if expanded.is_file() and os.access(expanded, os.X_OK):
            return str(expanded)
        return shutil.which(candidate)

    found = shutil.which("agy")
    if found:
        return found

    for path in _fallback_agy_paths():
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    return None


def _clean_text(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _parse_remaining_fraction(value: object, *, bucket_id: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise QuotaError(f"Invalid remaining_fraction for bucket {bucket_id!r}.")
    return min(max(float(value), 0.0), 1.0)


def _normalize_window_type(raw_window: object, *, bucket_id: str) -> str:
    cleaned = (_clean_text(raw_window) or "").lower()
    if cleaned in {"weekly", "5h"}:
        return cleaned
    if "weekly" in bucket_id.lower():
        return "weekly"
    if "5h" in bucket_id.lower():
        return "5h"
    return cleaned or "weekly"


def parse_agy_usage_payload(payload: object) -> list[QuotaBucketSample]:
    """Parse structured JSON output from `agy usage --json` into bucket samples."""
    if not isinstance(payload, dict):
        raise QuotaError("Unexpected `agy usage --json` payload: expected top-level JSON object.")

    status = _clean_text(payload.get("status"))
    if status is not None and status.upper() != "SUCCESS":
        raise QuotaError(f"`agy usage --json` returned status {status!r}.")

    command = payload.get("command")
    data = command.get("data") if isinstance(command, dict) else None
    groups = data.get("groups") if isinstance(data, dict) else None
    if not isinstance(groups, list):
        raise QuotaError("Unexpected `agy usage --json` schema: missing `command.data.groups`.")

    samples: list[QuotaBucketSample] = []
    for group in groups:
        if not isinstance(group, dict):
            continue
        group_name = _clean_text(group.get("name")) or "Unknown"
        models_desc = _clean_text(group.get("description"))
        buckets = group.get("buckets")
        if not isinstance(buckets, list):
            continue
        for bucket in buckets:
            if not isinstance(bucket, dict):
                continue
            bucket_id = _clean_text(bucket.get("id"))
            if bucket_id is None:
                continue
            bucket_name = _clean_text(bucket.get("name")) or bucket_id
            window_type = _normalize_window_type(bucket.get("window"), bucket_id=bucket_id)
            remaining = _parse_remaining_fraction(bucket.get("remaining_fraction"), bucket_id=bucket_id)

            raw_reset = _clean_text(bucket.get("reset_time"))
            reset_time: str | None = None
            if raw_reset is not None:
                try:
                    reset_time = format_utc_iso(parse_utc_timestamp(raw_reset))
                except ValueError as exc:
                    raise QuotaError(f"Invalid reset_time {raw_reset!r} for bucket {bucket_id!r}.") from exc

            samples.append(
                QuotaBucketSample(
                    bucket_id=bucket_id,
                    group_name=group_name,
                    bucket_name=bucket_name,
                    window_type=window_type,
                    models_description=models_desc,
                    remaining_fraction=remaining,
                    reset_time=reset_time,
                ),
            )

    if not samples:
        raise QuotaError("No quota buckets returned (account may not use weekly/5h limits).")
    return samples


def _first_non_empty_line(text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped[:_ERROR_DETAIL_MAX_LEN]
    return ""


def fetch_live_quota(*, agy_bin: str | None = None, timeout_seconds: float = 10.0) -> list[QuotaBucketSample]:
    """Run `agy usage --json` and return parsed live quota buckets."""
    binary = resolve_agy_binary(agy_bin)
    if binary is None:
        raise QuotaError("agy CLI not found on PATH (set AGY_BIN to override).")

    try:
        proc = subprocess.run(  # noqa: S603
            [binary, "usage", "--json"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise QuotaError(f"`agy usage --json` timed out after {timeout_seconds:.0f}s.") from exc
    except OSError as exc:
        raise QuotaError(f"Failed to execute `{binary} usage --json`: {exc}") from exc

    if proc.returncode != 0:
        detail = _first_non_empty_line(proc.stderr) or _first_non_empty_line(proc.stdout)
        suffix = f": {detail}" if detail else ""
        raise QuotaError(f"`agy usage --json` exited with code {proc.returncode}{suffix}")

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise QuotaError(f"Invalid JSON from `agy usage --json`: {exc}") from exc

    return parse_agy_usage_payload(payload)


def _record_failure_safely(config: AppConfig, *, error_message: str, attempted_at: str) -> None:
    try:
        conn = open_db(config.db_path)
    except StorageError:
        return
    try:
        with write_transaction(conn):
            record_quota_poll_failure(conn, error_message=error_message, attempted_at=attempted_at)
    except StorageError:
        return
    finally:
        conn.close()


def refresh_quota(config: AppConfig, *, timeout_seconds: float = 10.0) -> QuotaRefreshResult:
    """Poll live quota via `agy usage --json` and persist either samples or visible failure state."""
    sampled_at = utc_now_iso()
    try:
        samples = fetch_live_quota(agy_bin=config.agy_bin, timeout_seconds=timeout_seconds)
    except QuotaError as exc:
        _record_failure_safely(config, error_message=exc.detail, attempted_at=sampled_at)
        return QuotaRefreshResult(
            ok=False,
            sampled_at=sampled_at,
            buckets_seen=0,
            cycles_touched=0,
            snapshots_inserted=0,
            warning=exc.detail,
        )

    conn = open_db(config.db_path)
    try:
        with write_transaction(conn):
            cycles_touched, snapshots_inserted = record_quota_poll_success(conn, samples, sampled_at=sampled_at)
    finally:
        conn.close()

    return QuotaRefreshResult(
        ok=True,
        sampled_at=sampled_at,
        buckets_seen=len(samples),
        cycles_touched=cycles_touched,
        snapshots_inserted=snapshots_inserted,
        warning=None,
    )


def _detached_spawn_flags() -> tuple[int, bool]:
    """Return `(creationflags, start_new_session)` for detached background workers."""
    if sys.platform == "win32":
        return (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW, False)
    return (0, True)


def _clear_cooldown_safely(config: AppConfig) -> None:
    with contextlib.suppress(StorageError):
        conn = open_db(config.db_path)
        try:
            with write_transaction(conn):
                clear_quota_refresh_cooldown(conn)
        finally:
            conn.close()


def maybe_spawn_quota_refresh(config: AppConfig) -> bool:
    """Spawn a detached, cooldown-debounced background quota refresh worker if due.

    Returns `True` if a worker process was spawned, `False` if disabled or still inside cooldown.
    """
    if config.disable_quota_hook:
        return False

    conn = open_db(config.db_path)
    try:
        with write_transaction(conn):
            claimed = claim_quota_refresh_spawn(conn, cooldown_seconds=config.quota_cooldown_seconds)
    finally:
        conn.close()

    if not claimed:
        return False

    creationflags, start_new_session = _detached_spawn_flags()
    try:
        subprocess.Popen(
            [sys.executable, "-m", "agy_tokens.hook", "--refresh-quota"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            creationflags=creationflags,
            start_new_session=start_new_session,
        )
    except OSError:
        _clear_cooldown_safely(config)
        raise
    return True


def run_background_quota_refresh(config: AppConfig) -> QuotaRefreshResult | None:
    """Run quota refresh under an atomic TTL-backed SQLite lease (used by detached hook worker)."""
    try:
        conn = open_db(config.db_path)
    except StorageError as exc:
        sys.stderr.write(f"agy-tokens-hook quota warning: {exc.detail}\n")
        return None

    try:
        with write_transaction(conn):
            acquired = acquire_quota_worker_lease(conn)
    except StorageError as exc:
        sys.stderr.write(f"agy-tokens-hook quota warning: {exc.detail}\n")
        return None
    finally:
        conn.close()

    if not acquired:
        return None

    try:
        result = refresh_quota(config)
        if not result.ok and result.warning:
            sys.stderr.write(f"agy-tokens-hook quota warning: {result.warning}\n")
    except Exception as exc:  # noqa: BLE001 — Record unexpected worker failures in schema_meta.
        msg = str(exc).strip() or exc.__class__.__name__
        _record_failure_safely(config, error_message=msg, attempted_at=utc_now_iso())
        sys.stderr.write(f"agy-tokens-hook quota warning: {msg}\n")
        return None
    else:
        return result
    finally:
        with contextlib.suppress(StorageError):
            rel_conn = open_db(config.db_path)
            try:
                with write_transaction(rel_conn):
                    release_quota_worker_lease(rel_conn, cooldown_seconds=config.quota_cooldown_seconds)
            finally:
                rel_conn.close()
