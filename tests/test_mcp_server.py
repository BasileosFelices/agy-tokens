"""Tests for the MCP App server, UI resource metadata, and dashboard/conversation tools."""

import asyncio
import json
from pathlib import Path

import pytest

from agy_tokens import pricing as pricing_mod
from agy_tokens import quota as quota_mod
from agy_tokens.db import QuotaBucketSample
from agy_tokens.mcp_server import APP_URI, mcp, open_token_tracker, query_usage


def _seed_mcp_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    db_path = tmp_path / "usage.db"
    brain_dir = tmp_path / "antigravity" / "brain"
    proj_dir = tmp_path / "projects"
    proj_dir.mkdir(parents=True)

    conv_id = "eeee1111-1111-1111-1111-111111111111"
    tpath = brain_dir / conv_id / ".system_generated" / "logs" / "transcript.jsonl"
    tpath.parent.mkdir(parents=True)
    tpath.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "created_at": "2026-12-19T14:00:00Z",
                        "content": "<USER_REQUEST>Inspect MCP tokens</USER_REQUEST>",
                    },
                ),
                json.dumps(
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-12-19T14:00:05Z",
                        "model": "gemini-4-neon-high",
                        "input_tokens": 2000,
                        "cache_read_tokens": 8000,
                        "output_tokens": 500,
                    },
                ),
            ],
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("AGY_TOKENS_DB", str(db_path))
    monkeypatch.setenv("AGY_BRAIN_DIRS", str(brain_dir))
    monkeypatch.setenv("AGY_PROJECTS_DIR", str(proj_dir))
    monkeypatch.setenv("AGY_TOKENS_TZ", "UTC")
    monkeypatch.delenv("ANTIGRAVITY_LS_ADDRESS", raising=False)
    monkeypatch.delenv("ANTIGRAVITY_CSRF_TOKEN", raising=False)
    monkeypatch.delenv("ANTIGRAVITY_PROJECT_ID", raising=False)
    return conv_id


def test_mcp_tool_and_resource_metadata_contract() -> None:
    async def _inspect() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        tools = [t.model_dump(by_alias=True, exclude_none=True) for t in await mcp.list_tools()]
        resources = [r.model_dump(by_alias=True, exclude_none=True) for r in await mcp.list_resources()]
        return tools, resources

    tools, resources = asyncio.run(_inspect())

    tools_by_name = {t["name"]: t for t in tools}
    assert set(tools_by_name) == {"open_token_tracker", "query_usage"}

    launcher_meta = tools_by_name["open_token_tracker"]["_meta"]
    assert isinstance(launcher_meta, dict)
    assert launcher_meta["ui"] == {"resourceUri": APP_URI, "visibility": ["app"]}
    entrypoints = launcher_meta["com.google.antigravity/ui"]["entrypoints"]
    assert {e["type"] for e in entrypoints} == {"aux_pane", "global"}

    query_meta = tools_by_name["query_usage"]["_meta"]
    assert isinstance(query_meta, dict)
    assert query_meta["ui"] == {"visibility": ["app"]}

    assert len(resources) == 1
    assert resources[0]["uri"] == APP_URI
    assert resources[0]["mimeType"] == "text/html;profile=mcp-app"


def test_open_token_tracker_and_query_usage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    conv_id = _seed_mcp_env(tmp_path, monkeypatch)

    # Host entrypoint launches call open_token_tracker with {} (all defaults)
    res = open_token_tracker()
    assert not res.is_error
    assert res.structured_content is not None
    sc = res.structured_content
    assert sc["view"] == "dashboard"
    assert sc["summary"]["totals"]["total_tokens"] == 10500
    assert sc["summary"]["totals"]["cache_hit_pct"] == 80.0
    # 2000 * $3 + 8000 * $0.15 + 500 * $15 per 1M = 0.006 + 0.0012 + 0.0075 = 0.0147
    assert sc["summary"]["totals"]["est_cost_usd"] == pytest.approx(0.0147)
    assert sc["pricing"]["source"] == "bundled"
    assert sc["models"][0]["rate"]["model_key"] == "gemini-4-neon"
    assert "spotlight" not in sc
    assert len(sc["conversations"]) == 1

    # App-only drill-down query for conversation detail
    detail_res = query_usage(view="conversation", conversation_id=conv_id[:8])
    assert not detail_res.is_error
    assert detail_res.structured_content is not None
    detail = detail_res.structured_content
    assert detail["view"] == "conversation"
    assert detail["title"] == "Inspect MCP tokens"
    assert detail["totals"]["output"] == 500
    assert detail["totals"]["est_cost_usd"] == pytest.approx(0.0147)

    # On-demand pricing refresh via query_usage (monkeypatched, zero network)
    pricing_file = tmp_path / "pricing.json"
    monkeypatch.setenv("AGY_TOKENS_PRICING", str(pricing_file))

    monkeypatch.setattr(
        pricing_mod,
        "fetch_pricing_rates",
        lambda **_kwargs: {
            "gemini-4-neon": pricing_mod.ModelRate("gemini-4-neon", 3.0, 0.15, 15.0, origin="fetched"),
        },
    )
    refresh_res = query_usage(refresh_pricing=True)
    assert not refresh_res.is_error
    assert refresh_res.structured_content is not None
    assert refresh_res.structured_content["pricing"]["source"] == "openrouter"
    assert refresh_res.structured_content["pricing_updated"]["rates_fetched"] == 1

    # Fetch errors surface cleanly via is_error
    def _boom(**_kwargs: object) -> dict[str, object]:
        raise pricing_mod.PricingError("network offline")

    monkeypatch.setattr(pricing_mod, "fetch_pricing_rates", _boom)
    err_res = query_usage(refresh_pricing=True)
    assert err_res.is_error is True

    # Missing conversation returns clean is_error without crashing
    missing = query_usage(view="conversation", conversation_id="deadbeef")
    assert missing.is_error is True


def test_mcp_quota_payload_burndown_and_nonfatal_warning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _seed_mcp_env(tmp_path, monkeypatch)
    monkeypatch.setattr(
        quota_mod,
        "fetch_live_quota",
        lambda **_kw: [
            QuotaBucketSample(
                "gemini-weekly",
                "Gemini Models",
                "Weekly Limit Remaining",
                "weekly",
                "Gemini Neon",
                0.5,
                "2026-12-22T14:00:00Z",
            ),
        ],
    )

    res = query_usage(sync_first=True, refresh_quota=True)
    assert not res.is_error
    assert res.structured_content is not None
    q = res.structured_content["quota"]
    assert len(q["live_buckets"]) == 1
    assert len(q["cycles"]) == 1
    assert q["active_burndown"]["bucket_id"] == "gemini-weekly"
    assert q["refresh_warning"] is None

    bd_res = query_usage(view="quota_burndown", bucket_id="gemini-weekly", reset_time="2026-12-22T14:00:00Z")
    assert not bd_res.is_error
    assert bd_res.structured_content is not None
    assert bd_res.structured_content["view"] == "quota_burndown"
    assert len(bd_res.structured_content["points"]) >= 2

    # Quota refresh error must stay visible in warning/poll_status without failing dashboard.
    def _fail(**_kw: object) -> list[QuotaBucketSample]:
        raise quota_mod.QuotaError("cli offline")

    monkeypatch.setattr(quota_mod, "fetch_live_quota", _fail)
    warn_res = query_usage(refresh_quota=True)
    assert not warn_res.is_error
    assert warn_res.structured_content is not None
    wq = warn_res.structured_content["quota"]
    assert wq["refresh_warning"] == "cli offline"
    assert wq["poll_status"]["last_error"] == "cli offline"
    assert wq["poll_status"]["consecutive_failures"] == 1


def test_mcp_exact_filters_and_no_project_choice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agy_tokens.db import ConversationUpsert, open_db, upsert_conversation, upsert_invocations, write_transaction  # noqa: PLC0415
    from agy_tokens.transcript import InvocationRecord  # noqa: PLC0415

    _seed_mcp_env(tmp_path, monkeypatch)
    db_path = tmp_path / "usage.db"
    conn = open_db(db_path)
    try:
        with write_transaction(conn):
            for cid, pid, pname, model in (
                ("c-app", "p-app", "app", "gemini-3-5-flash"),
                ("c-app-web", "p-app-web", "app-web", "gemini-3-5-flash-lite"),
                ("c-dup-1", "p-dup-1", "same", "gemini-4-neon-high"),
                ("c-dup-2", "p-dup-2", "same", "gemini-4-neon-high"),
                ("c-none", "outside-of-project", None, "gemini-4-neon-high"),
            ):
                upsert_conversation(conn, ConversationUpsert(conversation_id=cid, project_id=pid, project_name=pname))
                upsert_invocations(
                    conn,
                    [InvocationRecord(cid, 1, "2026-12-19T14:00:00Z", "PLANNER_RESPONSE", model, 100, 0, 10)],
                )
    finally:
        conn.close()

    proj_res = query_usage(days=0, project="app", sync_first=False)
    assert not proj_res.is_error
    assert proj_res.structured_content is not None
    assert [p["project_name"] for p in proj_res.structured_content["projects"]] == ["app"]
    assert {"project_id": "outside-of-project", "project_name": "(no project)"} in proj_res.structured_content[
        "available_projects"
    ]

    dup_res = query_usage(days=0, project_id="p-dup-1", sync_first=False)
    assert not dup_res.is_error
    assert dup_res.structured_content is not None
    assert [p["project_id"] for p in dup_res.structured_content["projects"]] == ["p-dup-1"]
    assert dup_res.structured_content["summary"]["totals"]["calls"] == 1

    model_res = query_usage(days=0, model="gemini-3-5-flash", sync_first=False)
    assert not model_res.is_error
    assert model_res.structured_content is not None
    assert [m["model"] for m in model_res.structured_content["models"]] == ["gemini-3-5-flash"]


def test_mcp_exposes_timing_fields_and_time_sort(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agy_tokens.db import ConversationUpsert, open_db, upsert_conversation, upsert_invocations, write_transaction  # noqa: PLC0415
    from agy_tokens.transcript import InvocationRecord  # noqa: PLC0415

    _seed_mcp_env(tmp_path, monkeypatch)
    db_path = tmp_path / "usage.db"
    conn = open_db(db_path)
    try:
        with write_transaction(conn):
            for cid, title, msec, tsec, wsec, out_toks, heavy in (
                ("c-fast", "Fast", 10, 2, 0, 100, False),
                ("c-slow", "Slow", 40, 10, 30, 800, False),
                ("c-video", "Video", 100, 1, 0, 1000, True),
            ):
                upsert_conversation(conn, ConversationUpsert(conversation_id=cid, title=title))
                upsert_invocations(
                    conn,
                    [
                        InvocationRecord(
                            cid,
                            1,
                            "2026-12-19T14:00:00Z",
                            "PLANNER_RESPONSE",
                            "gemini-4-neon-high",
                            100,
                            0,
                            out_toks,
                            model_seconds=msec,
                            tool_seconds=tsec,
                            user_wait_seconds=wsec,
                            has_heavy_media=heavy,
                        ),
                    ],
                )
    finally:
        conn.close()

    res = query_usage(days=0, sort_by="time", sync_first=False)
    assert not res.is_error
    assert res.structured_content is not None
    sc = res.structured_content
    assert sc["summary"]["totals"]["model_seconds"] == 150
    assert sc["summary"]["totals"]["tool_seconds"] == 13
    assert sc["summary"]["totals"]["user_wait_seconds"] == 30
    assert sc["summary"]["totals"]["timed_calls"] == 3
    # Durations [10, 40, 100] -> avg=50.0, p50=40.0, p90=88.0; outputs [100, 800, 1000] -> avg=633.3
    assert sc["summary"]["totals"]["avg_model_seconds"] == pytest.approx(50.0)
    assert sc["summary"]["totals"]["p50_model_seconds"] == pytest.approx(40.0)
    assert sc["summary"]["totals"]["p90_model_seconds"] == pytest.approx(88.0)
    assert sc["summary"]["totals"]["avg_output_per_call"] == pytest.approx(633.3)
    assert sc["summary"]["totals"]["est_cost_per_call_usd"] is not None
    assert sc["models"][0]["p50_model_seconds"] == pytest.approx(40.0)
    assert sc["models"][0]["p90_model_seconds"] == pytest.approx(88.0)
    # Cleaned speed excludes c-fast (<500 out) and c-video (heavy media) -> 800 / 40 = 20.0
    assert sc["summary"]["totals"]["output_tokens_per_sec"] == pytest.approx(20.0)
    assert sc["summary"]["totals"]["speed_excluded_heavy_media_calls"] == 1
    assert sc["summary"]["totals"]["speed_excluded_short_calls"] == 1
    assert [c["conversation_id"] for c in sc["conversations"]] == ["c-video", "c-slow", "c-fast"]

    detail = query_usage(view="conversation", conversation_id="c-slow")
    assert not detail.is_error
    assert detail.structured_content is not None
    assert detail.structured_content["totals"]["model_seconds"] == 40
    assert detail.structured_content["totals"]["p50_model_seconds"] == pytest.approx(40.0)
    assert detail.structured_content["totals"]["p90_model_seconds"] == pytest.approx(40.0)
    assert detail.structured_content["totals"]["avg_output_per_call"] == pytest.approx(800.0)
    assert detail.structured_content["totals"]["est_cost_per_call_usd"] is not None
    assert detail.structured_content["totals"]["user_wait_seconds"] == 30
