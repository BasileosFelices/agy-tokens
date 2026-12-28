"""Tests for the stdlib-only Stop hook entrypoint."""

import io
import json
from pathlib import Path

import pytest

from agy_tokens import hook
from agy_tokens.config import load_config
from agy_tokens.db import open_db
from agy_tokens.hook import _is_inside_brain_dir, _read_stdin_text
from agy_tokens.quota import QuotaRefreshResult, maybe_spawn_quota_refresh


def test_hook_main_syncs_and_returns_allow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "usage.db"
    proj_dir = tmp_path / "projects"
    proj_dir.mkdir()
    demo_dir = tmp_path / "code" / "demo"
    demo_dir.mkdir(parents=True)
    (proj_dir / "p1.json").write_text(
        json.dumps(
            {
                "id": "p1",
                "name": "demo-proj",
                "projectResources": {"resources": [{"folderUri": demo_dir.as_uri()}]},
            },
        ),
        encoding="utf-8",
    )

    conv_id = "cccc0000-0000-0000-0000-000000000001"
    tpath = tmp_path / "antigravity" / "brain" / conv_id / ".system_generated" / "logs" / "transcript.jsonl"
    tpath.parent.mkdir(parents=True)
    tpath.write_text(
        json.dumps(
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-19T15:00:00Z",
                "model": "gemini-4-neon-xhigh",
                "input_tokens": 900,
                "cache_read_tokens": 4100,
                "output_tokens": 250,
            },
        )
        + "\n",
        encoding="utf-8",
    )

    payload = {
        "hookEventName": "Stop",
        "conversationId": conv_id,
        "rootConversationId": conv_id,
        "workspacePaths": [str(demo_dir)],
        "transcriptPath": str(tpath),
        "lastUserInput": "Test hook sync",
        "fullyIdle": True,
    }

    monkeypatch.setenv("AGY_TOKENS_DB", str(db_path))
    monkeypatch.setenv("AGY_PROJECTS_DIR", str(proj_dir))
    monkeypatch.setenv("AGY_TOKENS_DISABLE_QUOTA_HOOK", "1")
    monkeypatch.setenv("ANTIGRAVITY_PROJECT_ID", "outside-of-project")
    monkeypatch.delenv("ANTIGRAVITY_LS_ADDRESS", raising=False)
    monkeypatch.delenv("ANTIGRAVITY_CSRF_TOKEN", raising=False)

    stdout_buf = io.StringIO()
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    monkeypatch.setattr("sys.stdout", stdout_buf)

    hook.main()

    assert json.loads(stdout_buf.getvalue()) == {"decision": "allow"}
    conn = open_db(db_path, readonly=True)
    try:
        row = conn.execute(
            "SELECT project_name, title FROM conversations WHERE conversation_id = ?", (conv_id,)
        ).fetchone()
        assert row["project_name"] == "demo-proj"
        assert row["title"] == "Test hook sync"
        cnt = conn.execute("SELECT COUNT(*) FROM invocations").fetchone()[0]
        assert cnt == 1
    finally:
        conn.close()


def test_hook_main_fails_open_on_malformed_stdin(monkeypatch: pytest.MonkeyPatch) -> None:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    monkeypatch.setattr("sys.stdin", io.StringIO("{not valid json"))
    monkeypatch.setattr("sys.stdout", stdout_buf)
    monkeypatch.setattr("sys.stderr", stderr_buf)

    hook.main()

    assert json.loads(stdout_buf.getvalue()) == {"decision": "allow"}
    assert "warning" in stderr_buf.getvalue()


def test_maybe_spawn_quota_refresh_respects_disable_and_cooldown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spawned: list[list[str]] = []

    def _fake_popen(cmd: list[str], **_kwargs: object) -> object:
        spawned.append(cmd)
        return object()

    monkeypatch.setattr("agy_tokens.quota.subprocess.Popen", _fake_popen)

    db_path = tmp_path / "usage.db"
    monkeypatch.setenv("AGY_TOKENS_DB", str(db_path))
    monkeypatch.setenv("AGY_TOKENS_DISABLE_QUOTA_HOOK", "1")
    assert maybe_spawn_quota_refresh(load_config()) is False
    assert spawned == []

    monkeypatch.setenv("AGY_TOKENS_DISABLE_QUOTA_HOOK", "0")
    monkeypatch.setenv("AGY_TOKENS_QUOTA_COOLDOWN", "300")
    assert maybe_spawn_quota_refresh(load_config()) is True
    assert len(spawned) == 1
    assert "--refresh-quota" in spawned[0]
    assert not (tmp_path / ".quota-refresh.stamp").exists()
    assert not (tmp_path / ".quota-refresh.lock").exists()
    # Second call immediately hits SQLite cooldown.
    assert maybe_spawn_quota_refresh(load_config()) is False
    assert len(spawned) == 1


def test_is_inside_brain_dir_handles_posix_windows_and_all_surfaces() -> None:
    assert _is_inside_brain_dir("/Users/dev/.gemini/antigravity/brain/123") is True
    assert _is_inside_brain_dir("/home/dev/.gemini/antigravity-cli/brain/123") is True
    assert _is_inside_brain_dir(r"C:\Users\dev\.gemini\antigravity-ide\brain\123") is True
    assert _is_inside_brain_dir(r"C:\Users\dev\.GEMINI\ANTIGRAVITY\BRAIN\123") is True
    assert _is_inside_brain_dir(r"C:\Users\dev\projects\my-app") is False


def test_read_stdin_text_prefers_utf8_binary_buffer(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeStdin:
        buffer = io.BytesIO('{"lastUserInput": "Příliš žluťoučký kůň"}'.encode())

        def read(self) -> str:
            raise AssertionError("should read from binary buffer as UTF-8")

    monkeypatch.setattr("sys.stdin", _FakeStdin())
    assert "Příliš žluťoučký kůň" in _read_stdin_text()


def test_hook_refresh_quota_worker_logs_failure_without_allow_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "usage.db"
    monkeypatch.setenv("AGY_TOKENS_DB", str(db_path))
    monkeypatch.setattr("sys.argv", ["agy-tokens-hook", "--refresh-quota"])
    monkeypatch.setattr(
        "agy_tokens.quota.refresh_quota",
        lambda _cfg: QuotaRefreshResult(
            ok=False,
            sampled_at="2026-12-19T12:00:00Z",
            buckets_seen=0,
            cycles_touched=0,
            snapshots_inserted=0,
            warning="agy missing",
        ),
    )

    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    monkeypatch.setattr("sys.stdout", stdout_buf)
    monkeypatch.setattr("sys.stderr", stderr_buf)

    hook.main()

    assert stdout_buf.getvalue() == ""
    assert "quota warning" in stderr_buf.getvalue()
    assert "agy missing" in stderr_buf.getvalue()


def test_hook_captures_final_planner_model_seconds_and_caps_sleep_gap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import UTC, datetime  # noqa: PLC0415

    db_path = tmp_path / "usage.db"
    proj_dir = tmp_path / "projects"
    proj_dir.mkdir()
    conv_id = "cccc0000-0000-0000-0000-000000000099"
    tpath = tmp_path / "antigravity" / "brain" / conv_id / ".system_generated" / "logs" / "transcript.jsonl"
    tpath.parent.mkdir(parents=True)
    tpath.write_text(
        json.dumps(
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-19T15:00:00Z",
                "model": "gemini-4-neon-xhigh",
                "input_tokens": 900,
                "cache_read_tokens": 4100,
                "output_tokens": 250,
            },
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("AGY_TOKENS_DB", str(db_path))
    monkeypatch.setenv("AGY_PROJECTS_DIR", str(proj_dir))
    monkeypatch.setenv("AGY_TOKENS_DISABLE_QUOTA_HOOK", "1")
    monkeypatch.delenv("ANTIGRAVITY_LS_ADDRESS", raising=False)
    monkeypatch.delenv("ANTIGRAVITY_CSRF_TOKEN", raising=False)

    payload = json.dumps(
        {
            "hookEventName": "Stop",
            "conversationId": conv_id,
            "rootConversationId": conv_id,
            "transcriptPath": str(tpath),
        },
    )

    # Sleep-gap (> 1200s, e.g. 30-min sleep) is ignored rather than recorded.
    hook.handle_hook_payload(payload, received_at=datetime(2026, 12, 19, 15, 30, 0, tzinfo=UTC))
    conn = open_db(db_path, readonly=True)
    try:
        row = conn.execute("SELECT model_seconds FROM invocations WHERE conversation_id = ?", (conv_id,)).fetchone()
        assert row["model_seconds"] is None
    finally:
        conn.close()

    # Normal 14s completion populates model_seconds.
    hook.handle_hook_payload(payload, received_at=datetime(2026, 12, 19, 15, 0, 14, tzinfo=UTC))
    conn = open_db(db_path, readonly=True)
    try:
        row = conn.execute("SELECT model_seconds FROM invocations WHERE conversation_id = ?", (conv_id,)).fetchone()
        assert row["model_seconds"] == 14
    finally:
        conn.close()


def test_hook_debug_log_is_opt_in_and_redacts_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "usage.db"
    proj_dir = tmp_path / "projects"
    proj_dir.mkdir()
    conv_id = "cccc0000-0000-0000-0000-000000000123"
    monkeypatch.setenv("AGY_TOKENS_DB", str(db_path))
    monkeypatch.setenv("AGY_PROJECTS_DIR", str(proj_dir))
    monkeypatch.setenv("AGY_TOKENS_DISABLE_QUOTA_HOOK", "1")
    monkeypatch.delenv("AGY_TOKENS_HOOK_DEBUG_LOG", raising=False)
    monkeypatch.setenv("ANTIGRAVITY_CSRF_TOKEN", "super-secret-csrf")
    monkeypatch.delenv("ANTIGRAVITY_LS_ADDRESS", raising=False)

    payload = json.dumps(
        {
            "hookEventName": "Stop",
            "conversationId": conv_id,
            "rootConversationId": "cccc0000-0000-0000-0000-000000000000",
            "lastUserInput": "secret prompt text",
            "terminationReason": "NO_TOOL_CALL",
            "fullyIdle": True,
        },
    )

    log_path = tmp_path / hook.HOOK_DEBUG_LOG_FILENAME
    flag_path = tmp_path / hook.HOOK_DEBUG_FLAG_FILENAME

    # Off by default: no flag file -> no log created.
    hook.handle_hook_payload(payload)
    assert not log_path.exists()

    # Enabled via local flag file next to usage.db.
    flag_path.write_text("", encoding="utf-8")
    hook.handle_hook_payload(payload)
    assert log_path.is_file()
    raw_log = log_path.read_text(encoding="utf-8")
    assert "super-secret-csrf" not in raw_log
    assert "secret prompt text" not in raw_log

    entry = json.loads(raw_log.strip())
    assert entry["outcome"] == "skipped_no_transcript_path"
    assert entry["event"] == "Stop"
    assert entry["conversation_id"] == conv_id
    assert entry["root_conversation_id"] == "cccc0000-0000-0000-0000-000000000000"
    assert entry["termination_reason"] == "NO_TOOL_CALL"
    assert entry["has_csrf_token"] is True
    assert entry["has_ls_address"] is False

    # Removing the flag file disables logging again.
    flag_path.unlink()
    hook.handle_hook_payload(payload)
    assert len(log_path.read_text(encoding="utf-8").splitlines()) == 1
