"""Tests for transcript.jsonl parsing and prompt title cleanup."""

import json
from pathlib import Path

from agy_tokens.transcript import (
    clean_prompt_preview,
    infer_conversation_id,
    infer_source_app,
    parse_transcript_file,
)


def test_clean_prompt_preview_extracts_user_request() -> None:
    raw = (
        "<USER_REQUEST>\n  Track my   tokens\nplease!\n</USER_REQUEST>\n"
        "<ADDITIONAL_METADATA>\nThe current local time is: 2026-12-19\n</ADDITIONAL_METADATA>"
    )
    assert clean_prompt_preview(raw) == "Track my tokens please!"


def test_clean_prompt_preview_truncates_long_text() -> None:
    preview = clean_prompt_preview("word " * 50, max_len=20)
    assert preview is not None
    assert len(preview) <= 20
    assert preview.endswith("…")


def test_parse_transcript_handles_planner_checkpoint_null_model_and_bad_lines(tmp_path: Path) -> None:
    conv_id = "11111111-2222-3333-4444-555555555555"
    tpath = tmp_path / "antigravity" / "brain" / conv_id / ".system_generated" / "logs" / "transcript.jsonl"
    tpath.parent.mkdir(parents=True)

    lines = [
        json.dumps(
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "created_at": "2026-11-10T10:00:00Z",
                "content": "<USER_REQUEST>\nHello world\n</USER_REQUEST>",
            },
        ),
        json.dumps(
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-11-10T10:00:05Z",
                "model": None,
                "input_tokens": 1200,
                "cache_read_tokens": 0,
                "output_tokens": 300,
            },
        ),
        "{broken-json-fragment",
        json.dumps(
            {
                "step_index": 2,
                "type": "GENERIC",
                "created_at": "2026-11-10T10:00:06Z",
                "content": "tool output without tokens",
            },
        ),
        json.dumps(
            {
                "step_index": 3,
                "type": "CHECKPOINT",
                "created_at": "2026-11-10T10:00:10Z",
                "model": "gemini-4-neon-high",
                "input_tokens": 400,
                "cache_read_tokens": 1100,
                "output_tokens": 90,
            },
        ),
    ]
    tpath.write_text("\n".join(lines) + "\n", encoding="utf-8")

    assert infer_conversation_id(tpath) == conv_id
    assert infer_source_app(tpath) == "antigravity"

    parsed = parse_transcript_file(tpath)
    assert parsed.conversation_id == conv_id
    assert parsed.first_user_prompt == "Hello world"
    assert parsed.bad_lines == 1
    assert parsed.first_seen_at == "2026-11-10T10:00:00Z"
    assert parsed.last_seen_at == "2026-11-10T10:00:10Z"
    assert len(parsed.invocations) == 2

    first, second = parsed.invocations
    assert first.model == "unknown"
    assert first.step_type == "PLANNER_RESPONSE"
    assert (first.uncached_input_tokens, first.cache_read_tokens, first.output_tokens) == (1200, 0, 300)

    assert second.model == "gemini-4-neon-high"
    assert second.step_type == "CHECKPOINT"
    assert (second.uncached_input_tokens, second.cache_read_tokens, second.output_tokens) == (400, 1100, 90)
