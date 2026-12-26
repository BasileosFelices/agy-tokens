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
_COMPLETED_AT_RE = re.compile(r"Completed At:\s*(\S+)")
_TOKEN_KEYS = ("input_tokens", "cache_read_tokens", "output_tokens")
_CONTINUATION_STEP_TYPES = frozenset({"PLANNER_RESPONSE", "SYSTEM_MESSAGE", "ERROR_MESSAGE", "CHECKPOINT"})
_USER_WAIT_TOOL_NAMES = frozenset({"ask_question"})
_HEAVY_MEDIA_MIME_PREFIXES = ("video/", "audio/")
_MIN_BRAIN_PATH_PARTS = 4

MAX_SANE_MODEL_SECONDS = 1200
MAX_SANE_TOOL_SECONDS = 7200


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
    model_seconds: int | None = None
    tool_seconds: int | None = None
    user_wait_seconds: int | None = None
    has_heavy_media: bool = False


@dataclass(frozen=True, slots=True)
class ParsedTranscript:
    """Parsed token invocations and fallback metadata from one transcript file."""

    conversation_id: str
    invocations: tuple[InvocationRecord, ...]
    first_user_prompt: str | None
    first_seen_at: str | None
    last_seen_at: str | None
    bad_lines: int
    last_step_is_open_planner: bool = False


@dataclass(frozen=True, slots=True)
class _RawStep:
    step_index: int
    step_type: str
    created_at: str
    created_at_dt: datetime | None
    has_tokens: bool
    model: str
    uncached_input_tokens: int
    cache_read_tokens: int
    output_tokens: int
    tool_names: tuple[str, ...]
    completed_at_dt: datetime | None
    is_user_denied: bool
    has_heavy_media: bool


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


def _parse_timestamp_dt(raw_ts: object) -> datetime | None:
    if isinstance(raw_ts, str) and raw_ts.strip():
        try:
            return parse_utc_timestamp(raw_ts)
        except ValueError:
            return None
    return None


def _parse_completed_at(content: object) -> datetime | None:
    if not isinstance(content, str) or "Completed At:" not in content[:1024]:
        return None
    latest: datetime | None = None
    for match in _COMPLETED_AT_RE.finditer(content[:1024]):
        dt = _parse_timestamp_dt(match.group(1))
        if dt is not None and (latest is None or dt > latest):
            latest = dt
    return latest


def _extract_tool_names(raw_tool_calls: object) -> tuple[str, ...]:
    if not isinstance(raw_tool_calls, list):
        return ()
    names: list[str] = []
    for item in raw_tool_calls:
        if isinstance(item, dict):
            name = item.get("name")
            names.append(name.strip() if isinstance(name, str) and name.strip() else "")
        else:
            names.append("")
    return tuple(names)


def _is_user_denied_step(obj: dict[str, object]) -> bool:
    status = obj.get("status")
    if not isinstance(status, str) or status.strip().upper() != "ERROR":
        return False
    err = obj.get("error")
    return isinstance(err, str) and "user denied permission" in err.lower()


def _step_has_heavy_media(raw_media: object) -> bool:
    items = raw_media if isinstance(raw_media, list) else ([raw_media] if isinstance(raw_media, dict) else [])
    for item in items:
        if not isinstance(item, dict):
            continue
        mime = item.get("mime_type") or item.get("mimeType")
        if isinstance(mime, str) and mime.strip().lower().startswith(_HEAVY_MEDIA_MIME_PREFIXES):
            return True
    return False


def _merge_interval_seconds(intervals: list[tuple[datetime, datetime]]) -> int:
    valid = sorted((s, e) for s, e in intervals if e > s)
    if not valid:
        return 0
    total = 0.0
    cur_start, cur_end = valid[0]
    for start, end in valid[1:]:
        if start <= cur_end:
            cur_end = max(cur_end, end)
        else:
            total += (cur_end - cur_start).total_seconds()
            cur_start, cur_end = start, end
    total += (cur_end - cur_start).total_seconds()
    return max(0, round(total))


def _clamp_duration(raw_seconds: int, *, max_sane: int | None) -> int | None:
    if raw_seconds < 0:
        return 0
    if max_sane is not None and raw_seconds > max_sane:
        return None
    return raw_seconds


def _compute_batch_timings(
    planner: _RawStep,
    batch: list[_RawStep],
    next_step: _RawStep | None,
) -> tuple[int | None, int | None, int | None]:
    if planner.step_type != "PLANNER_RESPONSE" or not batch or planner.created_at_dt is None:
        return (None, None, None)

    batch_created = [g.created_at_dt for g in batch if g.created_at_dt is not None]
    if not batch_created:
        return (None, None, None)

    last_gen_created = max(batch_created)
    raw_model = round((last_gen_created - planner.created_at_dt).total_seconds())
    model_seconds = _clamp_duration(raw_model, max_sane=MAX_SANE_MODEL_SECONDS)

    fallback_end: datetime | None = None
    if (
        next_step is not None
        and next_step.step_type in _CONTINUATION_STEP_TYPES
        and next_step.created_at_dt is not None
    ):
        fallback_end = next_step.created_at_dt

    completed_candidates = [g.completed_at_dt for g in batch if g.completed_at_dt is not None]
    batch_end = max(completed_candidates) if completed_candidates else fallback_end

    wait_intervals: list[tuple[datetime, datetime]] = []
    has_wait_step = False
    for offset, g in enumerate(batch):
        tool_name = planner.tool_names[offset] if offset < len(planner.tool_names) else ""
        if tool_name in _USER_WAIT_TOOL_NAMES or g.is_user_denied:
            has_wait_step = True
            step_end = g.completed_at_dt or fallback_end
            if g.created_at_dt is not None and step_end is not None:
                wait_intervals.append((g.created_at_dt, step_end))

    tool_seconds: int | None = None
    user_wait_seconds: int | None = None
    if not has_wait_step:
        if batch_end is not None:
            raw_tool = round((batch_end - last_gen_created).total_seconds())
            tool_seconds = _clamp_duration(raw_tool, max_sane=MAX_SANE_TOOL_SECONDS)
            if tool_seconds is not None:
                user_wait_seconds = 0
    elif wait_intervals:
        user_wait_seconds = _merge_interval_seconds(wait_intervals)
        if batch_end is None:
            tool_seconds = 0
        else:
            raw_tail = max(0, round((batch_end - last_gen_created).total_seconds()))
            tool_seconds = _clamp_duration(max(0, raw_tail - user_wait_seconds), max_sane=MAX_SANE_TOOL_SECONDS)

    return (model_seconds, tool_seconds, user_wait_seconds)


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


def _read_raw_steps(
    transcript_path: Path,
    fallback_iso: str,
) -> tuple[list[_RawStep], str | None, str | None, str | None, int]:
    raw_steps: list[_RawStep] = []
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
            ts_dt = _parse_timestamp_dt(ts_raw)
            created_at = format_utc_iso(ts_dt) if ts_dt is not None else fallback_iso
            if isinstance(ts_raw, str) and ts_raw.strip():
                first_seen = created_at if first_seen is None else min(first_seen, created_at)
                last_seen = created_at if last_seen is None else max(last_seen, created_at)

            raw_type = obj.get("type")
            step_type = raw_type.strip() if isinstance(raw_type, str) and raw_type.strip() else "UNKNOWN"
            if first_prompt is None and step_type == "USER_INPUT" and isinstance(obj.get("content"), str):
                first_prompt = clean_prompt_preview(str(obj["content"]))

            has_tokens = any(key in obj and obj[key] is not None for key in _TOKEN_KEYS)
            raw_step = obj.get("step_index")
            step_index = raw_step if isinstance(raw_step, int) and not isinstance(raw_step, bool) else line_no
            raw_model = obj.get("model")
            model = raw_model.strip() if isinstance(raw_model, str) and raw_model.strip() else "unknown"

            raw_steps.append(
                _RawStep(
                    step_index=step_index,
                    step_type=step_type,
                    created_at=created_at,
                    created_at_dt=ts_dt,
                    has_tokens=has_tokens,
                    model=model,
                    uncached_input_tokens=_to_non_negative_int(obj.get("input_tokens")) if has_tokens else 0,
                    cache_read_tokens=_to_non_negative_int(obj.get("cache_read_tokens")) if has_tokens else 0,
                    output_tokens=_to_non_negative_int(obj.get("output_tokens")) if has_tokens else 0,
                    tool_names=_extract_tool_names(obj.get("tool_calls")) if step_type == "PLANNER_RESPONSE" else (),
                    completed_at_dt=_parse_completed_at(obj.get("content")) if step_type == "GENERIC" else None,
                    is_user_denied=_is_user_denied_step(obj) if step_type == "GENERIC" else False,
                    has_heavy_media=_step_has_heavy_media(obj.get("media")),
                ),
            )
    return raw_steps, first_prompt, first_seen, last_seen, bad_lines


def parse_transcript_file(transcript_path: Path, *, conversation_id: str | None = None) -> ParsedTranscript:
    """Parse token-bearing steps, timings, and first-prompt preview from a `transcript.jsonl` file."""
    conv_id = conversation_id or infer_conversation_id(transcript_path)
    stat = transcript_path.stat()
    fallback_iso = format_utc_iso(datetime.fromtimestamp(stat.st_mtime, tz=UTC))
    raw_steps, first_prompt, first_seen, last_seen, bad_lines = _read_raw_steps(transcript_path, fallback_iso)

    invocations: list[InvocationRecord] = []
    last_step_is_open_planner = False
    seen_heavy_media = False
    num_steps = len(raw_steps)

    for idx, step in enumerate(raw_steps):
        if step.has_heavy_media:
            seen_heavy_media = True
        if not step.has_tokens:
            continue

        batch: list[_RawStep] = []
        cursor = idx + 1
        while cursor < num_steps and raw_steps[cursor].step_type == "GENERIC":
            batch.append(raw_steps[cursor])
            cursor += 1
        next_step = raw_steps[cursor] if cursor < num_steps else None

        model_sec, tool_sec, user_wait_sec = _compute_batch_timings(step, batch, next_step)
        if idx == num_steps - 1 and step.step_type == "PLANNER_RESPONSE" and not batch:
            last_step_is_open_planner = True

        invocations.append(
            InvocationRecord(
                conversation_id=conv_id,
                step_index=step.step_index,
                created_at=step.created_at,
                step_type=step.step_type,
                model=step.model,
                uncached_input_tokens=step.uncached_input_tokens,
                cache_read_tokens=step.cache_read_tokens,
                output_tokens=step.output_tokens,
                model_seconds=model_sec,
                tool_seconds=tool_sec,
                user_wait_seconds=user_wait_sec,
                has_heavy_media=seen_heavy_media,
            ),
        )

    return ParsedTranscript(
        conversation_id=conv_id,
        invocations=tuple(invocations),
        first_user_prompt=first_prompt,
        first_seen_at=first_seen,
        last_seen_at=last_seen,
        bad_lines=bad_lines,
        last_step_is_open_planner=last_step_is_open_planner,
    )
