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
        assert rows[0].timing.avg_model_seconds is None
        assert rows[0].timing.p50_model_seconds is None
        assert rows[0].timing.p90_model_seconds is None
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


def test_percentile_math_and_sum_timings() -> None:
    from agy_tokens.queries import TimingTotals, compute_percentile, sum_timings  # noqa: PLC0415

    assert compute_percentile([], 0.5) is None
    assert compute_percentile([7], 0.5) == pytest.approx(7.0)
    assert compute_percentile([7], 0.9) == pytest.approx(7.0)
    assert compute_percentile([0, 2, 4, 6], 0.5) == pytest.approx(3.0)
    assert compute_percentile([2, 4, 6, 8, 100], 0.5) == pytest.approx(6.0)
    assert compute_percentile([2, 4, 6, 8, 100], 0.9) == pytest.approx(63.2)

    t1 = TimingTotals(model_seconds=10, timed_calls=2, p50_model_seconds=4.0, p90_model_seconds=9.0)
    t2 = TimingTotals(model_seconds=50, timed_calls=2, p50_model_seconds=20.0, p90_model_seconds=30.0)
    combined = sum_timings([t1, t2])
    assert combined.avg_model_seconds == pytest.approx(15.0)
    assert combined.p50_model_seconds is None
    assert combined.p90_model_seconds is None


def test_per_call_latency_percentiles_and_verbosity_across_queries(tmp_path: Path) -> None:
    from agy_tokens.db import ConversationUpsert, upsert_conversation, upsert_invocations, write_transaction  # noqa: PLC0415
    from agy_tokens.queries import (  # noqa: PLC0415
        query_by_conversation,
        query_by_day,
        query_by_project,
        query_conversation_detail,
        query_overall_timing_percentiles,
        query_summary,
    )
    from agy_tokens.transcript import InvocationRecord  # noqa: PLC0415

    db_path = tmp_path / "usage.db"
    conn = open_db(db_path)
    try:
        with write_transaction(conn):
            upsert_conversation(
                conn,
                ConversationUpsert(
                    conversation_id="conv-root",
                    project_id="proj-1",
                    project_name="Demo",
                    title="Root",
                ),
            )
            upsert_conversation(
                conn,
                ConversationUpsert(
                    conversation_id="conv-sub",
                    root_conversation_id="conv-root",
                    parent_conversation_id="conv-root",
                    project_id="proj-1",
                    project_name="Demo",
                    title="Sub",
                ),
            )
            # neon: timed durations [0, 4, 8, 12, 100] (incl. 0s fast call & heavy media 100s) + 1 untimed call
            # p50 = 8.0, p90 = 64.8, avg = 24.8, out/call = 4200 / 6 = 700.0
            upsert_invocations(
                conn,
                [
                    InvocationRecord(
                        "conv-root",
                        1,
                        "2026-12-19T10:00:00Z",
                        "PLANNER_RESPONSE",
                        "gemini-4-neon-high",
                        1000,
                        0,
                        100,
                        model_seconds=0,
                        tool_seconds=1,
                        user_wait_seconds=0,
                    ),
                    InvocationRecord(
                        "conv-root",
                        2,
                        "2026-12-19T10:01:00Z",
                        "PLANNER_RESPONSE",
                        "gemini-4-neon-high",
                        1000,
                        0,
                        600,
                        model_seconds=4,
                        tool_seconds=1,
                        user_wait_seconds=0,
                    ),
                    InvocationRecord(
                        "conv-root",
                        3,
                        "2026-12-19T10:02:00Z",
                        "PLANNER_RESPONSE",
                        "gemini-4-neon-high",
                        1000,
                        0,
                        800,
                        model_seconds=8,
                        tool_seconds=1,
                        user_wait_seconds=0,
                    ),
                    InvocationRecord(
                        "conv-root",
                        4,
                        "2026-12-19T10:03:00Z",
                        "PLANNER_RESPONSE",
                        "gemini-4-neon-high",
                        1000,
                        0,
                        1000,
                        model_seconds=12,
                        tool_seconds=1,
                        user_wait_seconds=0,
                    ),
                    InvocationRecord(
                        "conv-root",
                        5,
                        "2026-12-19T10:04:00Z",
                        "PLANNER_RESPONSE",
                        "gemini-4-neon-high",
                        1000,
                        0,
                        1200,
                        model_seconds=100,
                        tool_seconds=1,
                        user_wait_seconds=0,
                        has_heavy_media=True,
                    ),
                    InvocationRecord(
                        "conv-root",
                        6,
                        "2026-12-19T10:05:00Z",
                        "PLANNER_RESPONSE",
                        "gemini-4-neon-high",
                        1000,
                        0,
                        500,
                        model_seconds=None,
                        tool_seconds=None,
                        user_wait_seconds=None,
                    ),
                    # subagent with helium: durations [2, 6] -> p50=4.0, p90=5.6, avg=4.0
                    InvocationRecord(
                        "conv-sub",
                        1,
                        "2026-12-19T11:00:00Z",
                        "PLANNER_RESPONSE",
                        "gemini-helium-high",
                        500,
                        0,
                        300,
                        model_seconds=2,
                        tool_seconds=0,
                        user_wait_seconds=0,
                    ),
                    InvocationRecord(
                        "conv-sub",
                        2,
                        "2026-12-19T11:01:00Z",
                        "PLANNER_RESPONSE",
                        "gemini-helium-high",
                        500,
                        0,
                        700,
                        model_seconds=6,
                        tool_seconds=0,
                        user_wait_seconds=0,
                    ),
                ],
            )
    finally:
        conn.close()

    ro = open_db(db_path, readonly=True)
    try:
        flt = QueryFilter(tz=UTC)
        models = {m.model: m for m in query_by_model(ro, flt)}
        neon = models["gemini-4-neon-high"]
        assert (neon.timing.timed_calls, neon.timing.avg_model_seconds) == (5, pytest.approx(24.8))
        assert (neon.timing.p50_model_seconds, neon.timing.p90_model_seconds) == (
            pytest.approx(8.0),
            pytest.approx(64.8),
        )
        assert neon.totals.avg_output_per_call == pytest.approx(700.0)
        assert neon.cost.cost_per_call_usd is not None
        assert neon.timing.output_tokens_per_sec == pytest.approx(100.0)

        helium = models["gemini-helium-high"]
        assert (helium.timing.p50_model_seconds, helium.timing.p90_model_seconds) == (
            pytest.approx(4.0),
            pytest.approx(5.6),
        )
        assert helium.totals.avg_output_per_call == pytest.approx(500.0)

        # Pooled across all 7 timed calls: [0, 2, 4, 6, 8, 12, 100] -> p50=6.0, p90=47.2
        expected_pooled = (pytest.approx(6.0), pytest.approx(47.2))
        assert query_overall_timing_percentiles(ro, flt) == expected_pooled
        for timing in (
            query_summary(ro, flt).timing,
            query_by_day(ro, flt)[0].timing,
            query_by_project(ro, flt)[0].timing,
            query_by_conversation(ro, flt, rollup_subagents=True)[0].timing,
        ):
            assert (timing.p50_model_seconds, timing.p90_model_seconds) == expected_pooled

        detail = query_conversation_detail(ro, "conv-root", tz=UTC, rollup_subagents=True)
        assert (detail.timing.p50_model_seconds, detail.timing.p90_model_seconds) == expected_pooled
        assert (detail.subagents[0].timing.p50_model_seconds, detail.subagents[0].timing.p90_model_seconds) == (
            pytest.approx(4.0),
            pytest.approx(5.6),
        )
    finally:
        ro.close()


def test_sync_links_swarm_children_multihop_without_api(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    root_id = "11111111-1111-1111-1111-111111111111"
    # Give worker1 a UUID sorting AFTER helper2 to prove order-independence.
    helper_id = "22222222-2222-2222-2222-222222222222"
    worker_id = "99999999-9999-9999-9999-999999999999"

    _write_transcript(
        tmp_path / "brain",
        helper_id,
        [
            {
                "step_index": 0,
                "type": "SYSTEM_MESSAGE",
                "created_at": "2026-12-26T20:02:00Z",
                "content": f"[Message] sender={worker_id} task",
            },
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-26T20:02:05Z",
                "model": "gemini-helium-xhigh",
                "input_tokens": 500,
                "cache_read_tokens": 1000,
                "output_tokens": 100,
            },
        ],
    )
    _write_transcript(
        tmp_path / "brain",
        worker_id,
        [
            {
                "step_index": 0,
                "type": "SYSTEM_MESSAGE",
                "created_at": "2026-12-26T20:01:00Z",
                "content": f"[Message] sender={root_id} task",
            },
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-26T20:01:05Z",
                "model": "gemini-4-neon-xhigh",
                "input_tokens": 800,
                "cache_read_tokens": 2000,
                "output_tokens": 200,
                "tool_calls": [{"name": "swarm", "args": {"action": '"add"', "name": '"helper-1"'}}],
            },
            {
                "step_index": 2,
                "type": "GENERIC",
                "created_at": "2026-12-26T20:01:06Z",
                "content": (
                    "Created At: 2026-12-26T21:01:06+01:00\n"
                    "Completed At: 2026-12-26T21:01:07+01:00\n"
                    + json.dumps({"status": "added", "name": "helper-1", "conversation_id": helper_id})
                ),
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
                "created_at": "2026-12-26T20:00:00Z",
                "content": "<USER_REQUEST>Run swarm</USER_REQUEST>",
            },
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-26T20:00:05Z",
                "model": "gemini-4-neon-xhigh",
                "input_tokens": 1200,
                "cache_read_tokens": 3000,
                "output_tokens": 300,
                "tool_calls": [{"name": "swarm", "args": {"action": '"add"', "name": '"auditor"'}}],
            },
            {
                "step_index": 2,
                "type": "GENERIC",
                "created_at": "2026-12-26T20:00:06Z",
                "content": (
                    "Created At: 2026-12-26T21:00:06+01:00\n"
                    "Completed At: 2026-12-26T21:00:07+01:00\n"
                    + json.dumps({"status": "added", "name": "auditor", "conversation_id": worker_id})
                ),
            },
        ],
    )

    # Seed root's project via hook-style single sync (no API).
    sync_single_transcript(
        cfg,
        transcript_path=root_path,
        conversation_id=root_id,
        workspace_paths=[str(tmp_path / "proj-arc")],
        use_api=False,
    )
    sync_all(cfg, use_api=False)

    conn = open_db(cfg.db_path, readonly=True)
    try:
        rows = {
            r["conversation_id"]: dict(r)
            for r in conn.execute(
                "SELECT conversation_id, root_conversation_id, parent_conversation_id, is_subagent, "
                "project_name, title, title_source FROM conversations",
            )
        }
        assert rows[worker_id]["root_conversation_id"] == root_id
        assert rows[worker_id]["parent_conversation_id"] == root_id
        assert rows[worker_id]["is_subagent"] == 1
        assert rows[worker_id]["project_name"] == "proj-arc"
        assert (rows[worker_id]["title"], rows[worker_id]["title_source"]) == ("auditor", "agent_name")

        assert rows[helper_id]["root_conversation_id"] == root_id
        assert rows[helper_id]["parent_conversation_id"] == worker_id
        assert rows[helper_id]["is_subagent"] == 1
        assert rows[helper_id]["project_name"] == "proj-arc"
        assert (rows[helper_id]["title"], rows[helper_id]["title_source"]) == ("helper-1", "agent_name")

        rolled = query_by_conversation(conn, QueryFilter(tz=UTC), rollup_subagents=True)
        assert len(rolled) == 1
        assert rolled[0].conversation_id == root_id
        assert rolled[0].subagent_count == 2
        assert rolled[0].totals.calls == 3
    finally:
        conn.close()


def test_agent_name_never_downgrades_higher_priority_titles(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "usage.db")
    try:
        with write_transaction(conn):
            upsert_conversation(
                conn,
                ConversationUpsert(conversation_id="c1", title="worker-a", title_source="agent_name"),
            )
            upsert_conversation(
                conn,
                ConversationUpsert(conversation_id="c1", title="Prompt title", title_source="transcript"),
            )
            upsert_conversation(
                conn,
                ConversationUpsert(conversation_id="c1", title="worker-a", title_source="agent_name"),
            )
        row = conn.execute("SELECT title, title_source FROM conversations WHERE conversation_id = 'c1'").fetchone()
        assert (row["title"], row["title_source"]) == ("Prompt title", "transcript")
    finally:
        conn.close()


def test_sync_retries_get_conversation_only_for_unenriched_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agy_tokens.api import ApiConversationMeta  # noqa: PLC0415

    cfg = _make_config(tmp_path)
    root_id = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    missing_sub_id = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
    done_sub_id = "cccccccc-cccc-cccc-cccc-cccccccccccc"

    for cid in (root_id, missing_sub_id, done_sub_id):
        _write_transcript(
            tmp_path / "brain",
            cid,
            [
                {
                    "step_index": 1,
                    "type": "PLANNER_RESPONSE",
                    "created_at": "2026-12-26T20:00:00Z",
                    "model": "gemini-4-neon-xhigh",
                    "input_tokens": 100,
                    "cache_read_tokens": 0,
                    "output_tokens": 50,
                },
            ],
        )

    # First sync without API leaves all rows with project_id=NULL.
    sync_all(cfg, use_api=False)
    conn = open_db(cfg.db_path)
    try:
        with write_transaction(conn):
            upsert_conversation(
                conn,
                ConversationUpsert(
                    conversation_id=done_sub_id,
                    root_conversation_id=root_id,
                    parent_conversation_id=root_id,
                    project_id="proj-1",
                    project_name="Proj One",
                    project_is_authoritative=True,
                ),
            )
    finally:
        conn.close()

    requested_ids: list[str] = []

    class _FakeClient:
        def list_conversations(self, *, include_archived: bool = True) -> dict[str, ApiConversationMeta]:
            assert include_archived is True
            return {
                root_id: ApiConversationMeta(
                    conversation_id=root_id,
                    root_conversation_id=root_id,
                    parent_conversation_id=None,
                    project_id="proj-1",
                    title="Root Conv",
                    title_source="api_title",
                    create_time=None,
                    update_time=None,
                ),
            }

        def get_conversation(self, conversation_id: str) -> ApiConversationMeta | None:
            requested_ids.append(conversation_id)
            if conversation_id == missing_sub_id:
                return ApiConversationMeta(
                    conversation_id=missing_sub_id,
                    root_conversation_id=root_id,
                    parent_conversation_id=root_id,
                    project_id="proj-1",
                    title=None,
                    title_source=None,
                    create_time=None,
                    update_time=None,
                )
            return None

    monkeypatch.setattr(
        "agy_tokens.sync.ConversationApiClient.from_env",
        classmethod(lambda _cls, **_kw: _FakeClient()),
    )

    # Incremental sync (force=False) retries missing_sub_id, NOT done_sub_id.
    sync_all(cfg, force=False, use_api=True)
    assert requested_ids == [missing_sub_id]

    conn = open_db(cfg.db_path, readonly=True)
    try:
        row = conn.execute(
            "SELECT root_conversation_id, parent_conversation_id, is_subagent, project_id "
            "FROM conversations WHERE conversation_id = ?",
            (missing_sub_id,),
        ).fetchone()
        assert (row["root_conversation_id"], row["parent_conversation_id"], row["is_subagent"], row["project_id"]) == (
            root_id,
            root_id,
            1,
            "proj-1",
        )
    finally:
        conn.close()

    # Subsequent incremental sync no longer retries missing_sub_id either.
    requested_ids.clear()
    sync_all(cfg, force=False, use_api=True)
    assert requested_ids == []
