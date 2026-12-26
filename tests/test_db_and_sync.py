"""Tests for SQLite storage, idempotency, rewinds, subagent roll-up, and sync."""

import json
from datetime import UTC
from pathlib import Path

import pytest

from agy_tokens.config import AppConfig
from agy_tokens.db import ConversationUpsert, open_db, upsert_conversation, write_transaction
from agy_tokens.queries import (
    QueryFilter,
    query_by_conversation,
    query_by_day,
    query_by_model,
    query_by_project,
    query_conversation_detail,
)
from agy_tokens.sync import sync_all, sync_single_transcript


def _make_config(tmp_path: Path) -> AppConfig:
    return AppConfig(
        db_path=tmp_path / "usage.db",
        projects_dir=tmp_path / "projects",
        hooks_file=tmp_path / "hooks.json",
        brain_dirs=(("antigravity", tmp_path / "brain"),),
        timezone_name="UTC",
    )


def _write_transcript(brain_dir: Path, conv_id: str, lines: list[dict[str, object]]) -> Path:
    tpath = brain_dir / conv_id / ".system_generated" / "logs" / "transcript.jsonl"
    tpath.parent.mkdir(parents=True, exist_ok=True)
    tpath.write_text("\n".join(json.dumps(item) for item in lines) + "\n", encoding="utf-8")
    return tpath


def test_sync_is_idempotent_and_preserves_rewinds(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    conv_id = "aaaa1111-1111-1111-1111-111111111111"
    tpath = _write_transcript(
        tmp_path / "brain",
        conv_id,
        [
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "created_at": "2026-12-18T10:00:00Z",
                "content": "<USER_REQUEST>Build feature</USER_REQUEST>",
            },
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-18T10:00:05Z",
                "model": "gemini-4-neon-high",
                "input_tokens": 5000,
                "cache_read_tokens": 15000,
                "output_tokens": 600,
            },
        ],
    )

    first = sync_all(cfg, use_api=False)
    assert first.invocations_inserted == 1
    assert first.invocations_updated == 0

    # Re-syncing unchanged file skips parsing and inserts nothing.
    second = sync_all(cfg, use_api=False)
    assert second.transcripts_skipped == 1
    assert second.invocations_inserted == 0

    # Simulate a rewind: step_index 1 now has a NEW timestamp and tokens.
    _write_transcript(
        tmp_path / "brain",
        conv_id,
        [
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "created_at": "2026-12-18T10:00:00Z",
                "content": "<USER_REQUEST>Build feature</USER_REQUEST>",
            },
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-18T10:05:00Z",
                "model": "gemini-4-neon-high",
                "input_tokens": 4000,
                "cache_read_tokens": 10000,
                "output_tokens": 500,
            },
        ],
    )
    # Delete the transcript later — database must still keep BOTH calls!
    third = sync_all(cfg, force=True, use_api=False)
    assert third.invocations_inserted == 1
    tpath.unlink()

    conn = open_db(cfg.db_path, readonly=True)
    try:
        models = query_by_model(conn, QueryFilter(tz=UTC))
        assert len(models) == 1
        assert models[0].totals.calls == 2
        assert models[0].totals.uncached_input == 9000
        assert models[0].totals.cache_read == 25000
        assert models[0].totals.output == 1100
    finally:
        conn.close()


def test_subagent_rollup_and_project_inheritance(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    cfg.projects_dir.mkdir(parents=True)
    app_dir = tmp_path / "work" / "my-app"
    app_dir.mkdir(parents=True)
    (cfg.projects_dir / "proj-1.json").write_text(
        json.dumps(
            {
                "id": "proj-1",
                "name": "my-app",
                "projectResources": {"resources": [{"gitFolder": {"folderUri": app_dir.as_uri()}}]},
            },
        ),
        encoding="utf-8",
    )

    root_id = "bbbb0000-0000-0000-0000-000000000001"
    sub_id = "bbbb0000-0000-0000-0000-000000000002"

    sub_path = _write_transcript(
        tmp_path / "brain",
        sub_id,
        [
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-19T12:01:00Z",
                "model": "gemini-4-hydrogen-high",
                "input_tokens": 1000,
                "cache_read_tokens": 3000,
                "output_tokens": 200,
            },
        ],
    )
    root_path = _write_transcript(
        tmp_path / "brain",
        root_id,
        [
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "created_at": "2026-12-19T12:00:00Z",
                "content": "<USER_REQUEST>Refactor auth</USER_REQUEST>",
            },
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-19T12:00:10Z",
                "model": "gemini-4-neon-xhigh",
                "input_tokens": 2000,
                "cache_read_tokens": 8000,
                "output_tokens": 500,
            },
        ],
    )

    # Subagent stops BEFORE root (without workspace paths) — project gets inherited once root stops!
    sync_single_transcript(
        cfg,
        transcript_path=sub_path,
        conversation_id=sub_id,
        root_conversation_id=root_id,
        workspace_paths=[],
        use_api=False,
    )
    sync_single_transcript(
        cfg,
        transcript_path=root_path,
        conversation_id=root_id,
        root_conversation_id=root_id,
        workspace_paths=[str(app_dir)],
        use_api=False,
    )

    conn = open_db(cfg.db_path, readonly=True)
    try:
        projs = query_by_project(conn, QueryFilter(tz=UTC))
        assert len(projs) == 1
        assert projs[0].project_name == "my-app"
        assert projs[0].root_conversations == 1
        assert projs[0].subagents == 1
        assert projs[0].totals.total_tokens == 14700

        rolled = query_by_conversation(conn, QueryFilter(tz=UTC), rollup_subagents=True)
        assert len(rolled) == 1
        assert rolled[0].conversation_id == root_id
        assert rolled[0].subagent_count == 1
        assert rolled[0].totals.calls == 2
        assert rolled[0].totals.total_tokens == 14700

        raw = query_by_conversation(conn, QueryFilter(tz=UTC), rollup_subagents=False)
        assert len(raw) == 2

        detail = query_conversation_detail(conn, "bbbb0000-0000-0000-0000-000000000001", tz=UTC)
        assert len(detail.subagents) == 1
        assert detail.subagents[0].conversation_id == sub_id
        assert len(detail.by_model) == 2
        assert len(query_by_day(conn, QueryFilter(tz=UTC), by_model=True)) == 2
    finally:
        conn.close()


def test_title_priority_never_downgrades_api_title(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    conn = open_db(cfg.db_path)
    try:
        with write_transaction(conn):
            upsert_conversation(
                conn,
                ConversationUpsert(
                    conversation_id="conv-1",
                    title="Nice API Title",
                    title_source="api_title",
                ),
            )
            upsert_conversation(
                conn,
                ConversationUpsert(
                    conversation_id="conv-1",
                    title="Long raw transcript fallback",
                    title_source="transcript",
                ),
            )
        row = conn.execute("SELECT title, title_source FROM conversations WHERE conversation_id = 'conv-1'").fetchone()
        assert row["title"] == "Nice API Title"
        assert row["title_source"] == "api_title"
    finally:
        conn.close()


def test_open_db_readonly_handles_spaces_hash_and_relative_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    special_dir = tmp_path / "dir with space #1"
    db_path = special_dir / "usage.db"
    writer = open_db(db_path)
    writer.close()

    monkeypatch.chdir(special_dir)
    reader = open_db(Path("usage.db"), readonly=True)
    try:
        assert reader.execute("SELECT COUNT(*) FROM conversations").fetchone()[0] == 0
    finally:
        reader.close()


def test_inherit_subagent_projects_upgrades_workspace_fallback(tmp_path: Path) -> None:
    from agy_tokens.db import inherit_subagent_projects  # noqa: PLC0415

    conn = open_db(tmp_path / "usage.db")
    try:
        with write_transaction(conn):
            upsert_conversation(
                conn,
                ConversationUpsert(
                    conversation_id="root-1",
                    root_conversation_id="root-1",
                    project_id="proj-real",
                    project_name="Real Project",
                    project_is_authoritative=True,
                ),
            )
            upsert_conversation(
                conn,
                ConversationUpsert(
                    conversation_id="sub-ws",
                    root_conversation_id="root-1",
                    parent_conversation_id="root-1",
                    project_id="workspace:/tmp/demo",
                    project_name="demo",
                ),
            )
            inherit_subagent_projects(conn)
        row = conn.execute(
            "SELECT project_id, project_name FROM conversations WHERE conversation_id = 'sub-ws'",
        ).fetchone()
        assert (row["project_id"], row["project_name"]) == ("proj-real", "Real Project")
    finally:
        conn.close()


def test_upsert_conversation_does_not_keep_stale_project_name_on_id_change(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "usage.db")
    try:
        with write_transaction(conn):
            upsert_conversation(
                conn,
                ConversationUpsert(conversation_id="conv-x", project_id="proj-a", project_name="Alpha"),
            )
            upsert_conversation(
                conn,
                ConversationUpsert(
                    conversation_id="conv-x",
                    project_id="proj-b",
                    project_name=None,
                    project_is_authoritative=True,
                ),
            )
        row = conn.execute(
            "SELECT project_id, project_name FROM conversations WHERE conversation_id = 'conv-x'",
        ).fetchone()
        assert (row["project_id"], row["project_name"]) == ("proj-b", None)
    finally:
        conn.close()


def test_schema_v2_migration_adds_timing_columns_and_clears_sync_state(tmp_path: Path) -> None:
    import sqlite3  # noqa: PLC0415

    db_path = tmp_path / "legacy-v2.db"
    raw = sqlite3.connect(db_path)
    raw.executescript(
        """
        CREATE TABLE schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        INSERT INTO schema_meta VALUES ('schema_version', '2');
        CREATE TABLE projects (
            project_id TEXT PRIMARY KEY, name TEXT NOT NULL,
            workspace_paths_json TEXT NOT NULL DEFAULT '[]', updated_at TEXT NOT NULL
        );
        CREATE TABLE conversations (
            conversation_id TEXT PRIMARY KEY, root_conversation_id TEXT NOT NULL,
            parent_conversation_id TEXT, is_subagent INTEGER NOT NULL DEFAULT 0,
            project_id TEXT, project_name TEXT, title TEXT, title_source TEXT,
            workspace_paths_json TEXT NOT NULL DEFAULT '[]', source_app TEXT NOT NULL DEFAULT 'antigravity',
            transcript_path TEXT, first_seen_at TEXT, last_seen_at TEXT, synced_at TEXT NOT NULL
        );
        CREATE TABLE invocations (
            conversation_id TEXT NOT NULL, step_index INTEGER NOT NULL, created_at TEXT NOT NULL,
            step_type TEXT NOT NULL, model TEXT NOT NULL, uncached_input_tokens INTEGER NOT NULL,
            cache_read_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL,
            PRIMARY KEY (conversation_id, step_index, created_at)
        );
        CREATE TABLE sync_state (
            transcript_path TEXT PRIMARY KEY, conversation_id TEXT NOT NULL,
            file_size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL, synced_at TEXT NOT NULL
        );
        INSERT INTO conversations VALUES (
            'c1', 'c1', NULL, 0, NULL, NULL, 'Old', 'transcript', '[]', 'antigravity', NULL,
            '2026-12-18T10:00:00Z', '2026-12-18T10:00:00Z', '2026-12-18T10:00:00Z'
        );
        INSERT INTO invocations VALUES (
            'c1', 1, '2026-12-18T10:00:00Z', 'PLANNER_RESPONSE', 'gemini-4-neon-high', 100, 200, 50
        );
        INSERT INTO sync_state VALUES ('/tmp/t.jsonl', 'c1', 10, 10, '2026-12-18T10:00:00Z');
        """,
    )
    raw.commit()
    raw.close()

    # Readonly query against unmigrated v2 DB degrades gracefully without crashing.
    ro = open_db(db_path, readonly=True)
    try:
        rows = query_by_model(ro, QueryFilter(tz=UTC))
        assert len(rows) == 1
        assert rows[0].timing.timed_calls == 0
    finally:
        ro.close()

    # Writable open migrates to v4, preserves existing rows, and invalidates sync_state for backfill.
    rw = open_db(db_path)
    try:
        ver = rw.execute("SELECT value FROM schema_meta WHERE key = 'schema_version'").fetchone()["value"]
        assert ver == "4"
        assert rw.execute("SELECT COUNT(*) FROM invocations").fetchone()[0] == 1
        assert rw.execute("SELECT COUNT(*) FROM sync_state").fetchone()[0] == 0
        cols = {row["name"] for row in rw.execute("PRAGMA table_info(invocations)")}
        assert {"model_seconds", "tool_seconds", "user_wait_seconds", "has_heavy_media"} <= cols
    finally:
        rw.close()


def test_stop_hook_timing_survives_forced_resync(tmp_path: Path) -> None:
    from datetime import datetime  # noqa: PLC0415

    cfg = _make_config(tmp_path)
    conv_id = "cccc1111-1111-1111-1111-111111111111"
    tpath = _write_transcript(
        tmp_path / "brain",
        conv_id,
        [
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-19T12:00:00Z",
                "model": "gemini-4-neon-high",
                "input_tokens": 1000,
                "cache_read_tokens": 4000,
                "output_tokens": 500,
            },
        ],
    )

    sync_single_transcript(
        cfg,
        transcript_path=tpath,
        conversation_id=conv_id,
        use_api=False,
        stop_completed_at=datetime(2026, 12, 19, 12, 0, 10, tzinfo=UTC),
    )

    # Re-syncing from disk (where final open step has model_seconds=None) must preserve 10s.
    res = sync_all(cfg, force=True, use_api=False)
    assert res.invocations_updated == 0

    conn = open_db(cfg.db_path, readonly=True)
    try:
        models = query_by_model(conn, QueryFilter(tz=UTC))
        assert models[0].timing.model_seconds == 10
        assert models[0].timing.timed_calls == 1
        assert models[0].timing.output_tokens_per_sec == pytest.approx(50.0)
    finally:
        conn.close()
