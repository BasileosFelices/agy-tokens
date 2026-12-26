"""CLI integration tests using Typer's CliRunner."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agy_tokens import pricing as pricing_mod
from agy_tokens import quota as quota_mod
from agy_tokens.cli import app
from agy_tokens.db import QuotaBucketSample

runner = CliRunner()


def _seed_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    db_path = tmp_path / "usage.db"
    brain_dir = tmp_path / "antigravity" / "brain"
    proj_dir = tmp_path / "projects"
    proj_dir.mkdir(parents=True)

    conv_id = "dddd1111-1111-1111-1111-111111111111"
    tpath = brain_dir / conv_id / ".system_generated" / "logs" / "transcript.jsonl"
    tpath.parent.mkdir(parents=True)
    tpath.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "created_at": "2026-12-18T23:30:00Z",
                        "content": "<USER_REQUEST>Night coding</USER_REQUEST>",
                    },
                ),
                json.dumps(
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-12-18T23:30:10Z",
                        "model": "gemini-4-neon-xhigh",
                        "input_tokens": 1500,
                        "cache_read_tokens": 8500,
                        "output_tokens": 400,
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
    monkeypatch.setenv("AGY_HOOKS_FILE", str(tmp_path / "hooks.json"))
    monkeypatch.delenv("ANTIGRAVITY_LS_ADDRESS", raising=False)
    monkeypatch.delenv("ANTIGRAVITY_CSRF_TOKEN", raising=False)
    return db_path


def test_cli_sync_and_reports_respect_timezone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _seed_env(tmp_path, monkeypatch)

    res_sync = runner.invoke(app, ["sync", "--no-api", "--no-quota"])
    assert res_sync.exit_code == 0

    # 2026-12-18T23:30:10Z is 2026-12-19 in Europe/Prague (UTC+1)!
    res_prague = runner.invoke(app, ["days", "--all", "--tz", "Europe/Prague", "--format", "json"])
    assert res_prague.exit_code == 0
    prague_rows = json.loads(res_prague.stdout)
    assert len(prague_rows) == 1
    assert prague_rows[0]["date"] == "2026-12-19"
    assert prague_rows[0]["uncached_input"] == 1500
    assert prague_rows[0]["cache_read"] == 8500
    assert prague_rows[0]["cache_hit_pct"] == 85.0
    assert prague_rows[0]["output"] == 400

    res_utc = runner.invoke(app, ["days", "--all", "--tz", "UTC", "--format", "json"])
    assert res_utc.exit_code == 0
    assert json.loads(res_utc.stdout)[0]["date"] == "2026-12-18"

    res_csv = runner.invoke(app, ["models", "--format", "csv"])
    assert res_csv.exit_code == 0
    assert "gemini-4-neon-xhigh,1,1500,8500,10000,85.0,400,10400,0.011775" in res_csv.stdout

    res_csv_costs = runner.invoke(app, ["models", "--view", "costs", "--format", "csv"])
    assert res_csv_costs.exit_code == 0
    expected_cost_hdr = (
        "est_input_cost_usd,est_cache_cost_usd,est_output_cost_usd,est_cost_usd,unpriced_calls,est_cost_per_call_usd"
    )
    assert expected_cost_hdr in res_csv_costs.stdout

    res_costs_tbl = runner.invoke(app, ["models", "-v", "costs"], env={"COLUMNS": "120"})
    assert res_costs_tbl.exit_code == 0
    assert "In $" in res_costs_tbl.stdout
    assert "Est. $" in res_costs_tbl.stdout

    res_show = runner.invoke(app, ["show", "dddd1111", "--format", "json"])
    assert res_show.exit_code == 0
    detail = json.loads(res_show.stdout)
    assert detail["title"] == "Night coding"
    assert detail["totals"]["total_tokens"] == 10400
    assert detail["totals"]["est_cost_usd"] == pytest.approx(0.011775)

    res_info = runner.invoke(app, ["info", "--format", "json"])
    assert res_info.exit_code == 0
    info_data = json.loads(res_info.stdout)
    assert info_data["invocations"] == 1
    assert info_data["hook_configured"] is False
    assert info_data["pricing"]["source"] == "bundled"

    res_info_tbl = runner.invoke(app, ["info"])
    assert res_info_tbl.exit_code == 0
    assert "Version" in res_info_tbl.stdout
    assert info_data["version"] in res_info_tbl.stdout


def test_cli_version_help_and_days_conflict_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agy_tokens import __version__  # noqa: PLC0415

    _seed_env(tmp_path, monkeypatch)
    assert runner.invoke(app, ["sync", "--no-api", "--no-quota"]).exit_code == 0

    # --days / --since conflict with --all
    assert runner.invoke(app, ["days", "--all", "--days", "7"]).exit_code == 1
    assert runner.invoke(app, ["days", "--all", "--since", "2026-12-01"]).exit_code == 1

    # Root --version / -V works and `hook` is hidden from top-level --help
    res_ver = runner.invoke(app, ["-V"])
    assert res_ver.exit_code == 0
    assert f"agy-tokens {__version__}" in res_ver.stdout

    res_help = runner.invoke(app, ["--help"])
    assert res_help.exit_code == 0
    assert "snapshot" in res_help.stdout
    assert "Reports" in res_help.stdout
    assert "Process an Antigravity Stop hook" not in res_help.stdout


def test_cli_pricing_show_and_update(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _seed_env(tmp_path, monkeypatch)
    pricing_file = tmp_path / "pricing.json"
    monkeypatch.setenv("AGY_TOKENS_PRICING", str(pricing_file))
    runner.invoke(app, ["sync", "--no-api", "--no-quota"])

    res_show = runner.invoke(app, ["pricing", "show", "--format", "json"])
    assert res_show.exit_code == 0
    data = json.loads(res_show.stdout)
    assert data["metadata"]["source"] == "bundled"
    assert data["db_models"][0]["model"] == "gemini-4-neon-xhigh"
    assert data["db_models"][0]["matched_rate"]["model_key"] == "gemini-4-neon"

    monkeypatch.setattr(
        pricing_mod,
        "fetch_pricing_rates",
        lambda **_kwargs: {
            "gemini-4-neon": pricing_mod.ModelRate("gemini-4-neon", 3.0, 0.15, 15.0, origin="fetched"),
        },
    )
    res_upd = runner.invoke(app, ["pricing", "update", "--source", "openrouter", "--format", "json"])
    assert res_upd.exit_code == 0
    upd_payload = json.loads(res_upd.stdout)
    assert upd_payload["source"] == "openrouter"
    assert upd_payload["rates_fetched"] == 1
    assert pricing_file.is_file()

    custom_pricing = tmp_path / "alt" / "custom-pricing.json"
    res_upd_custom = runner.invoke(
        app,
        ["pricing", "update", "--source", "openrouter", "--pricing", str(custom_pricing)],
    )
    assert res_upd_custom.exit_code == 0
    assert custom_pricing.is_file()

    res_after = runner.invoke(app, ["pricing", "show", "--format", "json"])
    assert res_after.exit_code == 0
    assert json.loads(res_after.stdout)["metadata"]["source"] == "openrouter"


def test_cli_quota_formats_and_failure_warning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _seed_env(tmp_path, monkeypatch)
    runner.invoke(app, ["sync", "--no-api", "--no-quota"])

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
                "2026-12-22T00:00:00Z",
            ),
            QuotaBucketSample(
                "3p-5h",
                "Claude and GPT models",
                "Five Hour Limit Remaining",
                "5h",
                "Claude Opus",
                1.0,
                None,
            ),
        ],
    )
    res_json = runner.invoke(app, ["quota", "--refresh", "--format", "json"])
    assert res_json.exit_code == 0
    payload = json.loads(res_json.stdout)
    assert len(payload["live_buckets"]) == 2
    assert len(payload["cycles"]) == 1
    assert payload["cycles"][0]["total_tokens"] == 10400
    assert payload["cycles"][0]["est_unused_tokens"] == 10400
    assert payload["burndown"] is not None

    res_csv = runner.invoke(app, ["quota", "--no-refresh", "--format", "csv"])
    assert res_csv.exit_code == 0
    assert "bucket_id,group_name,window_type,window_start,reset_time,status,reset_early" in res_csv.stdout
    assert "gemini-weekly,Gemini Models,weekly" in res_csv.stdout
    assert "uncached_input,cache_read,output" not in res_csv.stdout

    res_csv_detail = runner.invoke(app, ["quota", "--no-refresh", "--detail", "--format", "csv"])
    assert res_csv_detail.exit_code == 0
    assert "calls,uncached_input,cache_read,output,total_tokens" in res_csv_detail.stdout
    assert ",1,1500,8500,400,10400," in res_csv_detail.stdout

    res_tbl_detail = runner.invoke(app, ["quota", "--no-refresh", "--detail"], env={"COLUMNS": "180"})
    assert res_tbl_detail.exit_code == 0
    for col in ("Uncached", "Cached", "Output", "Total", "Implied 100%", "1.5K", "8.5K", "400", "10.4K"):
        assert col in res_tbl_detail.stdout

    # Simulated failure surfaces warning on stderr and in table without dropping cached cycles.
    def _boom(**_kw: object) -> list[QuotaBucketSample]:
        raise quota_mod.QuotaError("auth expired")

    monkeypatch.setattr(quota_mod, "fetch_live_quota", _boom)
    res_warn = runner.invoke(app, ["quota", "--refresh"], env={"COLUMNS": "140"})
    assert res_warn.exit_code == 0
    assert "auth expired" in res_warn.stdout
    assert "Gemini Models" in res_warn.stdout


def test_cli_escapes_rich_markup_in_titles_and_filters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agy_tokens.db import ConversationUpsert, open_db, upsert_conversation, upsert_invocations, write_transaction  # noqa: PLC0415
    from agy_tokens.transcript import InvocationRecord  # noqa: PLC0415

    db_path = _seed_env(tmp_path, monkeypatch)
    conn = open_db(db_path)
    try:
        with write_transaction(conn):
            upsert_conversation(
                conn,
                ConversationUpsert(
                    conversation_id="ffff1111-1111-1111-1111-111111111111",
                    project_id="p-markup",
                    project_name="app[0]",
                    title="Fix dict[str, int] [/dim]",
                ),
            )
            upsert_invocations(
                conn,
                [
                    InvocationRecord(
                        "ffff1111-1111-1111-1111-111111111111",
                        1,
                        "2026-12-19T10:00:00Z",
                        "PLANNER_RESPONSE",
                        "gemini-4-neon-high",
                        100,
                        0,
                        10,
                    ),
                ],
            )
    finally:
        conn.close()

    res_convs = runner.invoke(app, ["conversations", "--project", "app[0]"], env={"COLUMNS": "160"})
    assert res_convs.exit_code == 0
    assert "dict[str, int]" in res_convs.stdout
    assert "app[0]" in res_convs.stdout

    res_show = runner.invoke(app, ["show", "ffff1111"], env={"COLUMNS": "160"})
    assert res_show.exit_code == 0
    assert "Fix dict[str, int] [/dim]" in res_show.stdout

    # SQL wildcard characters in --project must not match unrelated rows.
    res_wild = runner.invoke(app, ["conversations", "--project", "%", "--format", "json"])
    assert res_wild.exit_code == 0
    assert json.loads(res_wild.stdout) == []


def test_cli_hook_help_does_not_hit_fast_path(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from agy_tokens import cli as cli_mod  # noqa: PLC0415

    monkeypatch.setattr("sys.argv", ["agy-tokens", "hook", "--help"])
    with pytest.raises(SystemExit) as exc_info:
        cli_mod.main()
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert "Stop hook JSON payload" in captured.out


def test_cli_timing_flag_sort_and_csv_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "usage.db"
    brain_dir = tmp_path / "antigravity" / "brain"
    proj_dir = tmp_path / "projects"
    proj_dir.mkdir(parents=True)

    for conv_id, title, start_ts, gen_ts, comp_ts, out_toks in (
        (
            "aaaa0000-0000-0000-0000-000000000001",
            "Fast conv",
            "2026-12-19T10:00:00Z",
            "2026-12-19T10:00:05Z",
            "2026-12-19T10:00:07Z",
            250,
        ),
        (
            "bbbb0000-0000-0000-0000-000000000002",
            "Slow thinking conv",
            "2026-12-19T11:00:00Z",
            "2026-12-19T11:01:00Z",
            "2026-12-19T11:01:05Z",
            1200,
        ),
    ):
        tpath = brain_dir / conv_id / ".system_generated" / "logs" / "transcript.jsonl"
        tpath.parent.mkdir(parents=True)
        tpath.write_text(
            "\n".join(
                [
                    json.dumps(
                        {
                            "step_index": 0,
                            "type": "USER_INPUT",
                            "created_at": start_ts,
                            "content": f"<USER_REQUEST>{title}</USER_REQUEST>",
                        },
                    ),
                    json.dumps(
                        {
                            "step_index": 1,
                            "type": "PLANNER_RESPONSE",
                            "created_at": start_ts,
                            "model": "gemini-4-neon-high",
                            "input_tokens": 1000,
                            "cache_read_tokens": 4000,
                            "output_tokens": out_toks,
                            "tool_calls": [{"name": "read_file"}],
                        },
                    ),
                    json.dumps(
                        {
                            "step_index": 2,
                            "type": "GENERIC",
                            "status": "DONE",
                            "created_at": gen_ts,
                            "content": f"Created At: {gen_ts}\nCompleted At: {comp_ts}\nOK",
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
    monkeypatch.setenv("AGY_HOOKS_FILE", str(tmp_path / "hooks.json"))
    monkeypatch.delenv("ANTIGRAVITY_LS_ADDRESS", raising=False)
    monkeypatch.delenv("ANTIGRAVITY_CSRF_TOKEN", raising=False)

    assert runner.invoke(app, ["sync", "--no-api", "--no-quota"]).exit_code == 0

    # Default models table stays unchanged (no Model/Tools/Wait timing columns)
    res_default = runner.invoke(app, ["models"], env={"COLUMNS": "140"})
    assert res_default.exit_code == 0
    assert "Uncached" in res_default.stdout
    assert "Out/s" not in res_default.stdout

    # -v timing / --view timing switches to timing breakdown
    res_timing = runner.invoke(app, ["models", "-v", "timing"], env={"COLUMNS": "140"})
    assert res_timing.exit_code == 0
    for col in ("Model", "Tools", "Wait", "Active", "Out/s", "Timed", "1m 5s"):
        assert col in res_timing.stdout

    # Invalid --view value is rejected cleanly
    assert runner.invoke(app, ["models", "--view", "bogus"]).exit_code != 0

    # Default CSV unchanged; --view timing appends timing columns
    res_csv_default = runner.invoke(app, ["models", "--format", "csv"])
    assert "model_seconds" not in res_csv_default.stdout
    res_csv_timing = runner.invoke(app, ["models", "--view", "timing", "--format", "csv"])
    expected_timing_hdr = (
        "model_seconds,tool_seconds,user_wait_seconds,active_seconds,timed_calls,output_tokens_per_sec"
    )
    assert expected_timing_hdr in res_csv_timing.stdout

    # conversations --sort time ranks longest model time first
    res_sort_time = runner.invoke(app, ["conversations", "--sort", "time", "--format", "json"])
    assert res_sort_time.exit_code == 0
    convs = json.loads(res_sort_time.stdout)
    assert [c["title"] for c in convs] == ["Slow thinking conv", "Fast conv"]
    assert convs[0]["model_seconds"] == 60
    assert convs[0]["tool_seconds"] == 5
    assert convs[0]["output_tokens_per_sec"] == pytest.approx(20.0)

    # summary panel shows Model time row
    res_sum = runner.invoke(app, ["summary"], env={"COLUMNS": "140"})
    assert res_sum.exit_code == 0
    assert "Model time" in res_sum.stdout
    assert "1m 5s" in res_sum.stdout


def test_cli_speed_excludes_heavy_media_and_short_calls_by_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "usage.db"
    brain_dir = tmp_path / "antigravity" / "brain"
    proj_dir = tmp_path / "projects"
    proj_dir.mkdir(parents=True)

    # 3 calls in one transcript:
    # 1) Normal call (out=1000, model=10s -> 100 tok/s) — INCLUDED
    # 2) Short call  (out=100,  model=10s -> 10 tok/s)  — EXCLUDED by default (<500 out)
    # 3) Heavy media (video/mp4, out=1000, model=100s -> 10 tok/s) — EXCLUDED by default
    conv_id = "cccc0000-0000-0000-0000-000000000003"
    tpath = brain_dir / conv_id / ".system_generated" / "logs" / "transcript.jsonl"
    tpath.parent.mkdir(parents=True)
    lines = [
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-12-20T10:00:00Z",
            "model": "gemini-4-neon-high",
            "input_tokens": 1000,
            "cache_read_tokens": 0,
            "output_tokens": 1000,
            "tool_calls": [{"name": "read_file"}],
        },
        {
            "step_index": 2,
            "type": "GENERIC",
            "status": "DONE",
            "created_at": "2026-12-20T10:00:10Z",
            "content": "Created At: 2026-12-20T10:00:10Z\nCompleted At: 2026-12-20T10:00:11Z\nOK",
        },
        {
            "step_index": 3,
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-12-20T10:00:11Z",
            "model": "gemini-4-neon-high",
            "input_tokens": 500,
            "cache_read_tokens": 1000,
            "output_tokens": 100,
            "tool_calls": [{"name": "read_file"}],
        },
        {
            "step_index": 4,
            "type": "GENERIC",
            "status": "DONE",
            "created_at": "2026-12-20T10:00:21Z",
            "content": "Created At: 2026-12-20T10:00:21Z\nCompleted At: 2026-12-20T10:00:22Z\nOK",
            "media": [{"mime_type": "video/mp4", "uri": "file:///tmp/demo.mp4"}],
        },
        {
            "step_index": 5,
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-12-20T10:00:22Z",
            "model": "gemini-4-neon-high",
            "input_tokens": 500,
            "cache_read_tokens": 2000,
            "output_tokens": 1000,
            "tool_calls": [{"name": "read_file"}],
        },
        {
            "step_index": 6,
            "type": "GENERIC",
            "status": "DONE",
            "created_at": "2026-12-20T10:02:02Z",
            "content": "Created At: 2026-12-20T10:02:02Z\nCompleted At: 2026-12-20T10:02:03Z\nOK",
        },
    ]
    tpath.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

    monkeypatch.setenv("AGY_TOKENS_DB", str(db_path))
    monkeypatch.setenv("AGY_BRAIN_DIRS", str(brain_dir))
    monkeypatch.setenv("AGY_PROJECTS_DIR", str(proj_dir))
    monkeypatch.setenv("AGY_HOOKS_FILE", str(tmp_path / "hooks.json"))
    monkeypatch.delenv("ANTIGRAVITY_LS_ADDRESS", raising=False)
    monkeypatch.delenv("ANTIGRAVITY_CSRF_TOKEN", raising=False)

    assert runner.invoke(app, ["sync", "--no-api", "--no-quota"]).exit_code == 0

    # Default: totals include all 120s & 2100 out, while Out/s uses only call #1 (1000 / 10 = 100.0)
    res_clean = runner.invoke(app, ["models", "--format", "json"])
    assert res_clean.exit_code == 0
    m = json.loads(res_clean.stdout)[0]
    assert m["model_seconds"] == 120
    assert m["output"] == 2100
    assert m["output_tokens_per_sec"] == pytest.approx(100.0)
    assert m["speed_excluded_heavy_media_calls"] == 1
    assert m["speed_excluded_short_calls"] == 1

    # Timing table footnote mentions both exclusions
    res_tbl = runner.invoke(app, ["models", "-v", "timing"], env={"COLUMNS": "140"})
    assert res_tbl.exit_code == 0
    assert "Out/s excludes 1 heavy-media (video/audio) and 1 short (<500 out) call(s)." in res_tbl.stdout

    # --speed-include short includes call #2: (1000 + 100) / (10 + 10) = 55.0
    res_short = runner.invoke(app, ["models", "--speed-include", "short", "--format", "json"])
    assert res_short.exit_code == 0
    m_short = json.loads(res_short.stdout)[0]
    assert m_short["output_tokens_per_sec"] == pytest.approx(55.0)
    assert m_short["speed_excluded_heavy_media_calls"] == 1
    assert m_short["speed_excluded_short_calls"] == 0

    # --speed-include media includes call #3: (1000 + 1000) / (10 + 100) = 18.2
    res_heavy = runner.invoke(app, ["models", "--speed-include", "media", "--format", "json"])
    assert res_heavy.exit_code == 0
    m_heavy = json.loads(res_heavy.stdout)[0]
    assert m_heavy["output_tokens_per_sec"] == pytest.approx(18.2)
    assert m_heavy["speed_excluded_heavy_media_calls"] == 0
    assert m_heavy["speed_excluded_short_calls"] == 1

    # Repeated `--speed-include` flags and `--speed-include all` both include all 3 calls (2100 / 120 = 17.5)
    for extra_args in (
        ["--speed-include", "media", "--speed-include", "short"],
        ["--speed-include", "all"],
    ):
        res_all = runner.invoke(app, ["models", *extra_args, "--format", "json"])
        assert res_all.exit_code == 0
        m_all = json.loads(res_all.stdout)[0]
        assert m_all["output_tokens_per_sec"] == pytest.approx(17.5)
        assert (m_all["speed_excluded_heavy_media_calls"], m_all["speed_excluded_short_calls"]) == (0, 0)


def test_cli_speed_view_and_cost_per_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "usage.db"
    brain_dir = tmp_path / "antigravity" / "brain"
    proj_dir = tmp_path / "projects"
    proj_dir.mkdir(parents=True)

    conv_id = "cccc0000-0000-0000-0000-000000000004"
    tpath = brain_dir / conv_id / ".system_generated" / "logs" / "transcript.jsonl"
    tpath.parent.mkdir(parents=True)
    lines = [
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-12-20T10:00:00Z",
            "model": "gemini-4-neon-high",
            "input_tokens": 1000,
            "cache_read_tokens": 0,
            "output_tokens": 1000,
            "tool_calls": [{"name": "read_file"}],
        },
        {
            "step_index": 2,
            "type": "GENERIC",
            "status": "DONE",
            "created_at": "2026-12-20T10:00:10Z",
            "content": "Created At: 2026-12-20T10:00:10Z\nCompleted At: 2026-12-20T10:00:11Z\nOK",
        },
        {
            "step_index": 3,
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-12-20T10:00:11Z",
            "model": "gemini-4-neon-high",
            "input_tokens": 500,
            "cache_read_tokens": 1000,
            "output_tokens": 100,
            "tool_calls": [{"name": "read_file"}],
        },
        {
            "step_index": 4,
            "type": "GENERIC",
            "status": "DONE",
            "created_at": "2026-12-20T10:00:21Z",
            "content": "Created At: 2026-12-20T10:00:21Z\nCompleted At: 2026-12-20T10:00:22Z\nOK",
            "media": [{"mime_type": "video/mp4", "uri": "file:///tmp/demo.mp4"}],
        },
        {
            "step_index": 5,
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-12-20T10:00:22Z",
            "model": "gemini-4-neon-high",
            "input_tokens": 500,
            "cache_read_tokens": 2000,
            "output_tokens": 1000,
            "tool_calls": [{"name": "read_file"}],
        },
        {
            "step_index": 6,
            "type": "GENERIC",
            "status": "DONE",
            "created_at": "2026-12-20T10:02:02Z",
            "content": "Created At: 2026-12-20T10:02:02Z\nCompleted At: 2026-12-20T10:02:03Z\nOK",
        },
    ]
    tpath.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

    monkeypatch.setenv("AGY_TOKENS_DB", str(db_path))
    monkeypatch.setenv("AGY_BRAIN_DIRS", str(brain_dir))
    monkeypatch.setenv("AGY_PROJECTS_DIR", str(proj_dir))
    monkeypatch.setenv("AGY_HOOKS_FILE", str(tmp_path / "hooks.json"))
    monkeypatch.delenv("ANTIGRAVITY_LS_ADDRESS", raising=False)
    monkeypatch.delenv("ANTIGRAVITY_CSRF_TOKEN", raising=False)

    assert runner.invoke(app, ["sync", "--no-api", "--no-quota"]).exit_code == 0

    # New per-call metrics present in JSON (durations [10, 10, 100] -> p50=10.0, p90=82.0, avg=40.0)
    res_json = runner.invoke(app, ["models", "--format", "json"])
    assert res_json.exit_code == 0
    m = json.loads(res_json.stdout)[0]
    assert m["avg_model_seconds"] == pytest.approx(40.0)
    assert m["p50_model_seconds"] == pytest.approx(10.0)
    assert m["p90_model_seconds"] == pytest.approx(82.0)
    assert m["avg_output_per_call"] == pytest.approx(700.0)
    assert m["est_cost_per_call_usd"] is not None

    # --view speed renders per-call comparison table with p50/p90/Avg, Out/call, $/call, Out/s, and footnotes
    res_speed = runner.invoke(app, ["models", "--view", "speed"], env={"COLUMNS": "140"})
    assert res_speed.exit_code == 0
    for token in (
        "Avg",
        "p50",
        "p90",
        "Out/c",
        "$/call",
        "Out/s",
        "Timed",
        "40.0s",
        "10.0s",
        "1m 22s",
        "Avg/p50/p90 (per call) include all timed calls.",
        "Out/s excludes 1 heavy-media (video/audio) and 1 short (<500 out) call(s).",
    ):
        assert token in res_speed.stdout

    # --view costs includes $/call column and est_cost_per_call_usd in CSV
    res_costs = runner.invoke(app, ["models", "--view", "costs"], env={"COLUMNS": "140"})
    assert res_costs.exit_code == 0
    assert "$/call" in res_costs.stdout
    res_costs_csv = runner.invoke(app, ["models", "--view", "costs", "--format", "csv"])
    assert res_costs_csv.exit_code == 0
    assert "est_cost_per_call_usd" in res_costs_csv.stdout

    # --view speed CSV emits all per-call columns; --view timing CSV appends avg/p50/p90
    res_speed_csv = runner.invoke(app, ["models", "--view", "speed", "--format", "csv"])
    assert res_speed_csv.exit_code == 0
    assert (
        "timed_calls,avg_model_seconds,p50_model_seconds,p90_model_seconds,"
        "avg_output_per_call,est_cost_per_call_usd,output_tokens_per_sec"
    ) in res_speed_csv.stdout
    res_timing_csv = runner.invoke(app, ["models", "--view", "timing", "--format", "csv"])
    assert res_timing_csv.exit_code == 0
    assert "output_tokens_per_sec,avg_model_seconds,p50_model_seconds,p90_model_seconds" in res_timing_csv.stdout

    # summary --view speed includes p50/p90 in overview panel and renders Top Models in speed layout
    res_sum_speed = runner.invoke(app, ["summary", "--view", "speed"], env={"COLUMNS": "140"})
    assert res_sum_speed.exit_code == 0
    for token in ("p50 10.0s", "p90 1m 22s", "Out/c"):
        assert token in res_sum_speed.stdout
