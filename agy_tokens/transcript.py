"""Parser for Antigravity `transcript.jsonl` conversation logs."""

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from agy_tokens.time_utils import format_utc_iso, parse_utc_timestamp

_USER_REQUEST_RE = re.compile(r"<USER_REQUEST>(.*?)</USER_REQUEST>", re.DOTALL)
_STRIP_BLOCK_RE = re.compile(
    r"<(?:ADDITIONAL_METADATA|USER_SETTINGS_CHANGE|EPHEMERAL_MESSAGE)>.*?"
    r"</(?:ADDITIONAL_METADATA|USER_SETTINGS_CHANGE|EPHEMERAL_MESSAGE)>",
    re.DOTALL,
)
_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_KEYS = ("input_tokens", "cache_read_tokens", "output_tokens")
_MIN_BRAIN_PATH_PARTS = 4


@dataclass(frozen=True, slots=True)
class InvocationRecord:
    """Single model invocation extracted from `transcript.jsonl`."""

    conversation_id: str
    step_index: int
    created_at: str
    step_type: str
    model: str
    uncached_input_tokens: int
    cache_read_tokens: int
    output_tokens: int


@dataclass(frozen=True, slots=True)
class ParsedTranscript:
    """Parsed token invocations and fallback metadata from one transcript file."""

    conversation_id: str
    invocations: tuple[InvocationRecord, ...]
    first_user_prompt: str | None
    first_seen_at: str | None
    last_seen_at: str | None
    bad_lines: int


def clean_prompt_preview(raw_text: str, *, max_len: int = 120) -> str | None:
    """Extract a concise single-line preview from a `USER_INPUT` content payload."""
    if not raw_text:
        return None

    match = _USER_REQUEST_RE.search(raw_text)
    extracted = match.group(1) if match else _STRIP_BLOCK_RE.sub(" ", raw_text)
    collapsed = _WHITESPACE_RE.sub(" ", extracted).strip()
    if not collapsed:
        return None
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max_len - 1].rstrip() + "…"


def _to_non_negative_int(value: object) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(value, 0)
    if isinstance(value, float):
        return max(int(value), 0)
    return 0


def _normalize_timestamp(raw_ts: object, fallback_iso: str) -> str:
    if isinstance(raw_ts, str) and raw_ts.strip():
        try:
            return format_utc_iso(parse_utc_timestamp(raw_ts))
        except ValueError:
            pass
    return fallback_iso


def infer_conversation_id(transcript_path: Path) -> str:
    """Infer conversation UUID from `<brain>/<conversation-id>/.system_generated/logs/transcript.jsonl`."""
    # Typical layout: .../<conv_id>/.system_generated/logs/transcript.jsonl
    parts = transcript_path.parts
    if len(parts) >= _MIN_BRAIN_PATH_PARTS and parts[-2] == "logs" and parts[-3] == ".system_generated":
        return parts[-4]
    return transcript_path.parent.name


def infer_source_app(transcript_path: Path) -> str:
    """Infer product surface (`antigravity`, `antigravity-cli`, `antigravity-ide`) from transcript path."""
    parts = transcript_path.parts
    for idx, part in enumerate(parts):
        if part == "brain" and idx > 0:
            return parts[idx - 1]
    return "antigravity"


def parse_transcript_file(transcript_path: Path, *, conversation_id: str | None = None) -> ParsedTranscript:
    """Parse token-bearing steps and first-prompt preview from a `transcript.jsonl` file."""
    conv_id = conversation_id or infer_conversation_id(transcript_path)
    stat = transcript_path.stat()
    fallback_iso = format_utc_iso(datetime.fromtimestamp(stat.st_mtime, tz=UTC))

    invocations: list[InvocationRecord] = []
    first_prompt: str | None = None
    first_seen: str | None = None
    last_seen: str | None = None
    bad_lines = 0

    with transcript_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_no, raw_line in enumerate(handle):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                bad_lines += 1
                continue
            if not isinstance(obj, dict):
                continue

            ts_raw = obj.get("created_at")
            if isinstance(ts_raw, str) and ts_raw.strip():
                ts_norm = _normalize_timestamp(ts_raw, fallback_iso)
                if first_seen is None or ts_norm < first_seen:
                    first_seen = ts_norm
                if last_seen is None or ts_norm > last_seen:
                    last_seen = ts_norm

            if first_prompt is None and obj.get("type") == "USER_INPUT":
                content = obj.get("content")
                if isinstance(content, str):
                    first_prompt = clean_prompt_preview(content)

            if not any(key in obj and obj[key] is not None for key in _TOKEN_KEYS):
                continue

            raw_step = obj.get("step_index")
            step_index = raw_step if isinstance(raw_step, int) and not isinstance(raw_step, bool) else line_no
            created_at = _normalize_timestamp(ts_raw, fallback_iso)

            raw_type = obj.get("type")
            step_type = raw_type.strip() if isinstance(raw_type, str) and raw_type.strip() else "UNKNOWN"

            raw_model = obj.get("model")
            model = raw_model.strip() if isinstance(raw_model, str) and raw_model.strip() else "unknown"

            invocations.append(
                InvocationRecord(
                    conversation_id=conv_id,
                    step_index=step_index,
                    created_at=created_at,
                    step_type=step_type,
                    model=model,
                    uncached_input_tokens=_to_non_negative_int(obj.get("input_tokens")),
                    cache_read_tokens=_to_non_negative_int(obj.get("cache_read_tokens")),
                    output_tokens=_to_non_negative_int(obj.get("output_tokens")),
                ),
            )

    return ParsedTranscript(
        conversation_id=conv_id,
        invocations=tuple(invocations),
        first_user_prompt=first_prompt,
        first_seen_at=first_seen,
        last_seen_at=last_seen,
        bad_lines=bad_lines,
    )
