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
    assert first.model_seconds == 1
    assert first.tool_seconds == 4
    assert first.user_wait_seconds == 0
    assert (second.model_seconds, second.tool_seconds, second.user_wait_seconds) == (None, None, None)
    assert parsed.last_step_is_open_planner is False


def test_parse_transcript_timings_streaming_wait_denied_and_sleep_cap(tmp_path: Path) -> None:
    conv_id = "22222222-2222-3333-4444-555555555555"
    tpath = tmp_path / "antigravity" / "brain" / conv_id / ".system_generated" / "logs" / "transcript.jsonl"
    tpath.parent.mkdir(parents=True)

    lines = [
        # 1) Streaming multi-tool batch: update_focus emitted at +20s, write_file at +110s, batch completes at +112s
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-12-18T10:00:00Z",
            "model": "gemini-4-neon-high",
            "input_tokens": 1000,
            "cache_read_tokens": 5000,
            "output_tokens": 4400,
            "tool_calls": [{"name": "update_focus"}, {"name": "write_file"}],
        },
        {
            "step_index": 2,
            "type": "GENERIC",
            "status": "DONE",
            "created_at": "2026-12-18T10:00:20Z",
            "content": "Created At: 2026-12-18T11:00:20+01:00\nCompleted At: 2026-12-18T11:01:52+01:00\nOK",
        },
        {
            "step_index": 3,
            "type": "GENERIC",
            "status": "DONE",
            "created_at": "2026-12-18T10:01:50Z",
            "content": "Created At: 2026-12-18T11:01:50+01:00\nCompleted At: 2026-12-18T11:01:52+01:00\nCreated file.",
        },
        {"step_index": 4, "type": "SYSTEM_MESSAGE", "created_at": "2026-12-18T10:01:52Z", "content": "note"},
        # 2) ask_question paired with update_focus -> user_wait_seconds=108, tool_seconds=0
        {
            "step_index": 5,
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-12-18T10:01:52Z",
            "model": "gemini-4-neon-high",
            "input_tokens": 500,
            "cache_read_tokens": 6000,
            "output_tokens": 300,
            "tool_calls": [{"name": "update_focus"}, {"name": "ask_question"}],
        },
        {
            "step_index": 6,
            "type": "GENERIC",
            "status": "DONE",
            "created_at": "2026-12-18T10:02:00Z",
            "content": "Created At: 2026-12-18T11:02:00+01:00\nCompleted At: 2026-12-18T11:03:48+01:00\nOK",
        },
        {
            "step_index": 7,
            "type": "GENERIC",
            "status": "DONE",
            "created_at": "2026-12-18T10:02:00Z",
            "content": "Created At: 2026-12-18T11:02:00+01:00\nCompleted At: 2026-12-18T11:03:48+01:00\nA1: Yes",
        },
        # 3) User-denied permission error -> user_wait_seconds=96, tool_seconds=0
        {
            "step_index": 8,
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-12-18T10:03:48Z",
            "model": "gemini-4-neon-high",
            "input_tokens": 200,
            "cache_read_tokens": 6500,
            "output_tokens": 120,
            "tool_calls": [{"name": "read_file"}],
        },
        {
            "step_index": 9,
            "type": "GENERIC",
            "status": "ERROR",
            "error": 'permission check failed for read_file "/tmp/x": user denied permission for read_file',
            "created_at": "2026-12-18T10:03:54Z",
            "content": "Created At: 2026-12-18T11:03:54+01:00\nCompleted At: 2026-12-18T11:05:30+01:00\nError",
        },
        # 4) Approved slow read_file stays strictly factual in tool_seconds (no heuristic)
        {
            "step_index": 10,
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-12-18T10:05:30Z",
            "model": "gemini-4-neon-high",
            "input_tokens": 200,
            "cache_read_tokens": 6700,
            "output_tokens": 100,
            "tool_calls": [{"name": "read_file"}],
        },
        {
            "step_index": 11,
            "type": "GENERIC",
            "status": "DONE",
            "created_at": "2026-12-18T10:05:35Z",
            "content": "Created At: 2026-12-18T11:05:35+01:00\nCompleted At: 2026-12-18T11:06:20+01:00\nShowing binary",
        },
        # 5) Sleep-gap > 1200s (e.g. 30-min sleep) on model_seconds -> capped to None
        {
            "step_index": 12,
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-12-18T10:06:20Z",
            "model": "gemini-4-neon-high",
            "input_tokens": 100,
            "cache_read_tokens": 7000,
            "output_tokens": 50,
            "tool_calls": [{"name": "read_file"}],
        },
        {
            "step_index": 13,
            "type": "GENERIC",
            "status": "DONE",
            "created_at": "2026-12-18T10:36:20Z",
            "content": "Created At: 2026-12-18T11:36:20+01:00\nCompleted At: 2026-12-18T11:36:22+01:00\nOK",
        },
        # 6) End of turn before USER_INPUT (no idle leak), followed by open final planner at EOF
        {
            "step_index": 14,
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-12-18T12:00:02Z",
            "model": "gemini-4-neon-high",
            "input_tokens": 100,
            "cache_read_tokens": 7100,
            "output_tokens": 80,
        },
        {
            "step_index": 15,
            "type": "USER_INPUT",
            "created_at": "2026-12-18T12:30:00Z",
            "content": "<USER_REQUEST>Next turn</USER_REQUEST>",
        },
        {
            "step_index": 16,
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-12-18T12:30:01Z",
            "model": "gemini-4-neon-high",
            "input_tokens": 100,
            "cache_read_tokens": 7200,
            "output_tokens": 60,
        },
    ]
    tpath.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

    parsed = parse_transcript_file(tpath)
    assert len(parsed.invocations) == 7
    assert parsed.last_step_is_open_planner is True

    i1, i2, i3, i4, i5, i6, i7 = parsed.invocations
    assert (i1.model_seconds, i1.tool_seconds, i1.user_wait_seconds) == (110, 2, 0)
    assert (i2.model_seconds, i2.tool_seconds, i2.user_wait_seconds) == (8, 0, 108)
    assert (i3.model_seconds, i3.tool_seconds, i3.user_wait_seconds) == (6, 0, 96)
    assert (i4.model_seconds, i4.tool_seconds, i4.user_wait_seconds) == (5, 45, 0)
    assert (i5.model_seconds, i5.tool_seconds, i5.user_wait_seconds) == (None, 2, 0)
    assert (i6.model_seconds, i6.tool_seconds, i6.user_wait_seconds) == (None, None, None)
    assert (i7.model_seconds, i7.tool_seconds, i7.user_wait_seconds) == (None, None, None)


def test_parse_transcript_flags_only_video_and_audio_as_heavy_media(tmp_path: Path) -> None:
    conv_id = "33333333-2222-3333-4444-555555555555"
    tpath = tmp_path / "antigravity" / "brain" / conv_id / ".system_generated" / "logs" / "transcript.jsonl"
    tpath.parent.mkdir(parents=True)

    lines = [
        # Step 1: PDF & image stay normal (has_heavy_media=False)
        {
            "step_index": 0,
            "type": "USER_INPUT",
            "created_at": "2026-12-20T10:00:00Z",
            "content": "<USER_REQUEST>Review PDF</USER_REQUEST>",
            "media": [
                {"mime_type": "application/pdf", "uri": "file:///tmp/a.pdf"},
                {"mime_type": "image/png", "uri": "file:///tmp/b.png"},
            ],
        },
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-12-20T10:00:01Z",
            "model": "gemini-4-neon-high",
            "input_tokens": 500,
            "cache_read_tokens": 0,
            "output_tokens": 600,
            "tool_calls": [{"name": "read_file"}],
        },
        # Step 2: tool returns a video/mp4 attachment -> subsequent planner steps have heavy media
        {
            "step_index": 2,
            "type": "GENERIC",
            "status": "DONE",
            "created_at": "2026-12-20T10:00:06Z",
            "content": "Created At: 2026-12-20T11:00:06+01:00\nCompleted At: 2026-12-20T11:00:07+01:00\nOK",
            "media": [{"mime_type": "video/mp4", "uri": "file:///tmp/clip.mp4"}],
        },
        {
            "step_index": 3,
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-12-20T10:00:07Z",
            "model": "gemini-4-neon-high",
            "input_tokens": 1000,
            "cache_read_tokens": 500,
            "output_tokens": 700,
            "tool_calls": [{"name": "read_file"}],
        },
        {
            "step_index": 4,
            "type": "GENERIC",
            "status": "DONE",
            "created_at": "2026-12-20T10:02:07Z",
            "content": "Created At: 2026-12-20T11:02:07+01:00\nCompleted At: 2026-12-20T11:02:08+01:00\nOK",
        },
    ]
    tpath.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

    parsed = parse_transcript_file(tpath)
    assert len(parsed.invocations) == 2
    assert parsed.invocations[0].has_heavy_media is False
    assert parsed.invocations[1].has_heavy_media is True


def test_parse_transcript_extracts_spawned_children_and_ignores_other_tools(tmp_path: Path) -> None:
    parent_id = "00000000-0000-0000-0000-000000000001"
    swarm_id = "11111111-1111-1111-1111-111111111111"
    truncated_swarm_id = "22222222-2222-2222-2222-222222222222"
    sub_id = "33333333-3333-3333-3333-333333333333"
    decoy_id = "44444444-4444-4444-4444-444444444444"

    tpath = tmp_path / parent_id / ".system_generated" / "logs" / "transcript.jsonl"
    tpath.parent.mkdir(parents=True)
    lines = [
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-12-26T20:00:00Z",
            "model": "gemini-4-neon-xhigh",
            "input_tokens": 100,
            "cache_read_tokens": 0,
            "output_tokens": 50,
            "tool_calls": [
                {"name": "run_command", "args": {"CommandLine": '"cat log"'}},
                {"name": "swarm", "args": {"action": '"add"', "name": '"arg-fallback"'}},
                {"name": "swarm", "args": {"action": '"add"', "name": '"trunc-worker"'}},
                {"name": "invoke_subagent", "args": {"Role": '"Frontend Reviewer"'}},
                {"name": "swarm", "args": {"action": '"add"', "name": '"self"'}},
            ],
        },
        # offset 0: run_command echoing swarm & invoke_subagent snippets must be ignored.
        {
            "step_index": 2,
            "type": "GENERIC",
            "created_at": "2026-12-26T20:00:01Z",
            "content": (
                json.dumps({"status": "added", "name": "decoy", "conversation_id": decoy_id})
                + "\nCreated the following subagent:\n"
                + json.dumps({"conversationId": decoy_id})
            ),
        },
        # offset 1: valid swarm JSON (prefers response name over arg).
        {
            "step_index": 3,
            "type": "GENERIC",
            "created_at": "2026-12-26T20:00:02Z",
            "content": (
                "Created At: 2026-12-26T21:00:02+01:00\nCompleted At: 2026-12-26T21:00:03+01:00\n"
                + json.dumps({"status": "added", "name": "auditor", "conversation_id": swarm_id, "open_board": "..."})
            ),
        },
        # offset 2: truncated swarm JSON falls back to regex extraction.
        {
            "step_index": 4,
            "type": "GENERIC",
            "created_at": "2026-12-26T20:00:02Z",
            "content": (
                '{"status":"added","name":"writer-1","conversation_id":"' + truncated_swarm_id + '","note":"cut off...'
            ),
        },
        # offset 3: invoke_subagent JSON extracts conversationId, Role, and workspaceUris.
        {
            "step_index": 5,
            "type": "GENERIC",
            "created_at": "2026-12-26T20:00:02Z",
            "content": (
                "Created the following subagent:\n"
                + json.dumps(
                    {
                        "conversationId": sub_id,
                        "logAbsoluteUri": f"file:///tmp/{sub_id}/transcript.jsonl",
                        "workspaceUris": ["file:///tmp/my-repo"],
                    },
                )
                + "\nThe subagent will send you a message."
            ),
        },
        # offset 4: self-reference is ignored.
        {
            "step_index": 6,
            "type": "GENERIC",
            "created_at": "2026-12-26T20:00:02Z",
            "content": json.dumps({"status": "added", "name": "self", "conversation_id": parent_id}),
        },
    ]
    tpath.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

    parsed = parse_transcript_file(tpath, conversation_id=parent_id)
    assert [(c.conversation_id, c.agent_name, c.workspace_paths) for c in parsed.spawned_children] == [
        (swarm_id, "auditor", ()),
        (truncated_swarm_id, "writer-1", ()),
        (sub_id, "Frontend Reviewer", ("file:///tmp/my-repo",)),
    ]
