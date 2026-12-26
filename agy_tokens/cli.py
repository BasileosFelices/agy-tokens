"""Typer CLI for querying and syncing Antigravity token usage."""

import sqlite3
import sys
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape

from agy_tokens import __version__
from agy_tokens.config import AppConfig, load_config, load_sync_config, resolve_pricing_path
from agy_tokens.db import open_db
from agy_tokens.exceptions import DomainError, ValidationError
from agy_tokens.plugin import install_plugin, uninstall_plugin
from agy_tokens.pricing import (
    BUNDLED_RATES,
    CostBreakdown,
    ModelRate,
    PricingSource,
    load_pricing_catalog,
    update_pricing_cache,
)
from agy_tokens.queries import (
    QueryFilter,
    QuotaGroupFilter,
    QuotaWindowFilter,
    SortOrder,
    TimingTotals,
    TokenTotals,
    query_by_conversation,
    query_by_day,
    query_by_model,
    query_by_project,
    query_conversation_detail,
    query_db_info,
    query_overall_timing_percentiles,
    query_quota_overview,
    query_summary,
)
from agy_tokens.quota import refresh_quota
from agy_tokens.render import (
    OutputFormat,
    fmt_bytes,
    render_conversation_detail,
    render_conversations,
    render_days,
    render_info,
    render_models,
    render_pricing_table,
    render_projects,
    render_quota,
    render_summary,
    write_csv,
    write_json,
)
from agy_tokens.snapshot import ExportReport, MergeReport, export_snapshot, merge_snapshots
from agy_tokens.storage import is_s3_target, open_snapshot_store
from agy_tokens.sync import sync_all
from agy_tokens.time_utils import local_today, parse_date_arg, resolve_timezone

app = typer.Typer(
    name="agy-tokens",
    help="Long-term SQLite token usage tracker and reporter for Google Antigravity.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)
pricing_app = typer.Typer(
    name="pricing",
    help="Inspect or refresh API pricing rates used for cost estimates.",
    rich_markup_mode="rich",
)
plugin_app = typer.Typer(
    name="plugin",
    help="Install or uninstall the Antigravity plugin bundle.",
    rich_markup_mode="rich",
)
app.add_typer(pricing_app, name="pricing")
app.add_typer(plugin_app, name="plugin")

_stdout_console = Console()
_stderr_console = Console(stderr=True)


def _csv_cost_headers(*, cost_detail: bool) -> list[str]:
    if cost_detail:
        return [
            "est_input_cost_usd",
            "est_cache_cost_usd",
            "est_output_cost_usd",
            "est_cost_usd",
            "unpriced_calls",
            "est_cost_per_call_usd",
        ]
    return ["est_cost_usd"]


def _csv_cost_cells(cost: CostBreakdown, *, cost_detail: bool) -> list[object]:
    info = cost.to_dict()
    if cost_detail:
        return [
            info["est_input_cost_usd"] if info["est_input_cost_usd"] is not None else "",
            info["est_cache_cost_usd"] if info["est_cache_cost_usd"] is not None else "",
            info["est_output_cost_usd"] if info["est_output_cost_usd"] is not None else "",
            info["est_cost_usd"] if info["est_cost_usd"] is not None else "",
            cost.unpriced_calls,
            info["est_cost_per_call_usd"] if info["est_cost_per_call_usd"] is not None else "",
        ]
    return [info["est_cost_usd"] if info["est_cost_usd"] is not None else ""]


def _csv_timing_headers(*, timing_detail: bool) -> list[str]:
    if timing_detail:
        return [
            "model_seconds",
            "tool_seconds",
            "user_wait_seconds",
            "active_seconds",
            "timed_calls",
            "output_tokens_per_sec",
            "avg_model_seconds",
            "p50_model_seconds",
            "p90_model_seconds",
        ]
    return []


def _csv_timing_cells(timing: TimingTotals, *, timing_detail: bool) -> list[object]:
    if not timing_detail:
        return []
    info = timing.to_dict()
    return [
        info["model_seconds"],
        info["tool_seconds"],
        info["user_wait_seconds"],
        info["active_seconds"],
        info["timed_calls"],
        info["output_tokens_per_sec"] if info["output_tokens_per_sec"] is not None else "",
        info["avg_model_seconds"] if info["avg_model_seconds"] is not None else "",
        info["p50_model_seconds"] if info["p50_model_seconds"] is not None else "",
        info["p90_model_seconds"] if info["p90_model_seconds"] is not None else "",
    ]


def _csv_speed_headers(*, speed_detail: bool) -> list[str]:
    if speed_detail:
        return [
            "timed_calls",
            "avg_model_seconds",
            "p50_model_seconds",
            "p90_model_seconds",
            "avg_output_per_call",
            "est_cost_per_call_usd",
            "output_tokens_per_sec",
        ]
    return []


def _csv_speed_cells(
    totals: TokenTotals,
    cost: CostBreakdown,
    timing: TimingTotals,
    *,
    speed_detail: bool,
) -> list[object]:
    if not speed_detail:
        return []
    t_info = timing.to_dict()
    tok_info = totals.to_dict()
    c_info = cost.to_dict()
    return [
        t_info["timed_calls"],
        t_info["avg_model_seconds"] if t_info["avg_model_seconds"] is not None else "",
        t_info["p50_model_seconds"] if t_info["p50_model_seconds"] is not None else "",
        t_info["p90_model_seconds"] if t_info["p90_model_seconds"] is not None else "",
        tok_info["avg_output_per_call"] if tok_info["avg_output_per_call"] is not None else "",
        c_info["est_cost_per_call_usd"] if c_info["est_cost_per_call_usd"] is not None else "",
        t_info["output_tokens_per_sec"] if t_info["output_tokens_per_sec"] is not None else "",
    ]


def _validate_detail_flags(*, costs: bool, timing: bool, speed: bool = False) -> None:
    if sum(bool(flag) for flag in (costs, timing, speed)) > 1:
        raise ValidationError("Use at most one of --costs, --timing, or --speed.")


def _resolve_filter(
    config: AppConfig,
    *,
    days: int | None,
    since: str | None,
    until: str | None,
    project: str | None,
    model: str | None,
    tz_name: str | None,
    include_heavy_media_speed: bool = False,
    include_short_calls_speed: bool = False,
) -> QueryFilter:
    tz = resolve_timezone(tz_name or config.timezone_name)
    if days is not None and since is not None:
        raise ValidationError("Use either --days or --since, not both.")
    if days is not None and days <= 0:
        raise ValidationError("--days must be a positive integer.")

    until_date = parse_date_arg(until) if until else None
    if days is not None:
        anchor = until_date if until_date is not None else local_today(tz)
        since_date = anchor - timedelta(days=days - 1)
    elif since is not None:
        since_date = parse_date_arg(since)
    else:
        since_date = None

    return QueryFilter(
        tz=tz,
        since=since_date,
        until=until_date,
        project=project,
        model=model,
        include_heavy_media_speed=include_heavy_media_speed,
        include_short_calls_speed=include_short_calls_speed,
    )


def _open_for_query(config: AppConfig, *, do_sync: bool) -> sqlite3.Connection:
    if do_sync:
        sync_all(config, force=False, use_api=True)
    if not config.db_path.is_file():
        raise ValidationError(
            f"Database not found at {config.db_path}. Run `agy-tokens sync` first to import transcripts.",
        )
    return open_db(config.db_path, readonly=True)


def _run_guarded(fn: Callable[[], None]) -> None:
    try:
        fn()
    except DomainError as exc:
        _stderr_console.print(f"[red]Error:[/red] {escape(exc.detail)}")
        raise typer.Exit(code=1) from None
    except sqlite3.Error as exc:
        _stderr_console.print(f"[red]Database error:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from None


def _filter_subtitle(flt: QueryFilter) -> str:
    parts: list[str] = []
    if flt.since and flt.until:
        parts.append(f"{flt.since}..{flt.until}")
    elif flt.since:
        parts.append(f"since {flt.since}")
    elif flt.until:
        parts.append(f"until {flt.until}")
    if flt.project:
        parts.append(f"project~{escape(flt.project)}")
    if flt.model:
        parts.append(f"model~{escape(flt.model)}")
    return f" ({', '.join(parts)})" if parts else ""


@app.command()
def summary(
    *,
    days: Annotated[int | None, typer.Option("--days", "-d", help="Limit to the last N local calendar days.")] = None,
    since: Annotated[str | None, typer.Option("--since", help="Start local date (YYYY-MM-DD, inclusive).")] = None,
    until: Annotated[str | None, typer.Option("--until", help="End local date (YYYY-MM-DD, inclusive).")] = None,
    project: Annotated[
        str | None, typer.Option("--project", "-p", help="Filter by project ID or name substring.")
    ] = None,
    model: Annotated[str | None, typer.Option("--model", "-m", help="Filter by model name substring.")] = None,
    tz: Annotated[str | None, typer.Option("--tz", help="IANA timezone for calendar day filters.")] = None,
    db: Annotated[Path | None, typer.Option("--db", help="Override SQLite database path.")] = None,
    do_sync: Annotated[bool, typer.Option("--sync", help="Run incremental transcript sync before querying.")] = False,
    exact: Annotated[
        bool,
        typer.Option("--exact", "-e", help="Show exact comma-separated integers instead of K/M/B."),
    ] = False,
    costs: Annotated[
        bool,
        typer.Option("--costs", "-c", help="Show detailed input/cache/output API cost breakdown."),
    ] = False,
    timing: Annotated[
        bool,
        typer.Option("--timing", "-t", help="Show model/tool/user-wait timing and throughput breakdown."),
    ] = False,
    speed: Annotated[
        bool,
        typer.Option("--speed", help="Show per-call latency (p50/p90/avg), verbosity, $/call, and Out/s."),
    ] = False,
    include_heavy_media_speed: Annotated[
        bool,
        typer.Option(
            "--include-heavy-media-speed",
            help="Include video/audio heavy-media calls when computing Out/s speed.",
        ),
    ] = False,
    include_short_calls_speed: Annotated[
        bool,
        typer.Option(
            "--include-short-calls-speed",
            help="Include short (<500 output token) calls when computing Out/s speed.",
        ),
    ] = False,
    fmt: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format: table or json.")] = "table",
) -> None:
    """Show overall token usage totals with top models and projects."""

    def _exec() -> None:
        if fmt == "csv":
            raise ValidationError("`summary` supports `--format table` or `--format json`.")
        _validate_detail_flags(costs=costs, timing=timing, speed=speed)
        cfg = load_config(db_override=db, tz_override=tz)
        pricing = load_pricing_catalog(cfg.pricing_path)
        flt = _resolve_filter(
            cfg,
            days=days,
            since=since,
            until=until,
            project=project,
            model=model,
            tz_name=tz,
            include_heavy_media_speed=include_heavy_media_speed,
            include_short_calls_speed=include_short_calls_speed,
        )
        conn = _open_for_query(cfg, do_sync=do_sync)
        try:
            data = query_summary(conn, flt, pricing=pricing)
        finally:
            conn.close()

        if fmt == "json":
            write_json(
                {
                    "totals": {**data.totals.to_dict(), **data.cost.to_dict(), **data.timing.to_dict()},
                    "root_conversations": data.root_conversations,
                    "subagents": data.subagents,
                    "distinct_models": data.distinct_models,
                    "distinct_projects": data.distinct_projects,
                    "earliest_at": data.earliest_at,
                    "latest_at": data.latest_at,
                    "top_models": [
                        {"model": m.model, **m.totals.to_dict(), **m.cost.to_dict(), **m.timing.to_dict()}
                        for m in data.top_models
                    ],
                    "top_projects": [
                        {
                            "project_id": p.project_id,
                            "project_name": p.project_name,
                            "root_conversations": p.root_conversations,
                            "subagents": p.subagents,
                            **p.totals.to_dict(),
                            **p.cost.to_dict(),
                            **p.timing.to_dict(),
                        }
                        for p in data.top_projects
                    ],
                    "pricing": pricing.metadata_dict(),
                },
            )
        else:
            render_summary(
                _stdout_console,
                data,
                tz=flt.tz,
                title=f"Antigravity Token Summary{_filter_subtitle(flt)}",
                exact=exact,
                cost_detail=costs,
                timing_detail=timing,
                speed_detail=speed,
            )

    _run_guarded(_exec)


@app.command()
def days(
    *,
    last_days: Annotated[
        int | None,
        typer.Option("--days", "-d", help="Show the last N local calendar days (default: 14 unless --all/--since)."),
    ] = None,
    show_all: Annotated[bool, typer.Option("--all", "-a", help="Show all recorded days.")] = False,
    since: Annotated[str | None, typer.Option("--since", help="Start local date (YYYY-MM-DD, inclusive).")] = None,
    until: Annotated[str | None, typer.Option("--until", help="End local date (YYYY-MM-DD, inclusive).")] = None,
    project: Annotated[
        str | None, typer.Option("--project", "-p", help="Filter by project ID or name substring.")
    ] = None,
    model: Annotated[str | None, typer.Option("--model", "-m", help="Filter by model name substring.")] = None,
    by_model: Annotated[bool, typer.Option("--by-model", help="Break down each day by model.")] = False,
    tz: Annotated[str | None, typer.Option("--tz", help="IANA timezone for calendar day grouping.")] = None,
    db: Annotated[Path | None, typer.Option("--db", help="Override SQLite database path.")] = None,
    do_sync: Annotated[bool, typer.Option("--sync", help="Run incremental transcript sync before querying.")] = False,
    exact: Annotated[
        bool,
        typer.Option("--exact", "-e", help="Show exact comma-separated integers instead of K/M/B."),
    ] = False,
    costs: Annotated[
        bool,
        typer.Option("--costs", "-c", help="Show detailed input/cache/output API cost breakdown."),
    ] = False,
    timing: Annotated[
        bool,
        typer.Option("--timing", "-t", help="Show model/tool/user-wait timing and throughput breakdown."),
    ] = False,
    speed: Annotated[
        bool,
        typer.Option("--speed", help="Show per-call latency (p50/p90/avg), verbosity, $/call, and Out/s."),
    ] = False,
    include_heavy_media_speed: Annotated[
        bool,
        typer.Option(
            "--include-heavy-media-speed",
            help="Include video/audio heavy-media calls when computing Out/s speed.",
        ),
    ] = False,
    include_short_calls_speed: Annotated[
        bool,
        typer.Option(
            "--include-short-calls-speed",
            help="Include short (<500 output token) calls when computing Out/s speed.",
        ),
    ] = False,
    fmt: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format: table, json, or csv.")] = "table",
) -> None:
    """Show token usage grouped by local calendar day."""

    def _exec() -> None:
        _validate_detail_flags(costs=costs, timing=timing, speed=speed)
        effective_days = last_days
        if not show_all and effective_days is None and since is None:
            effective_days = 14
        cfg = load_config(db_override=db, tz_override=tz)
        pricing = load_pricing_catalog(cfg.pricing_path)
        flt = _resolve_filter(
            cfg,
            days=effective_days,
            since=since,
            until=until,
            project=project,
            model=model,
            tz_name=tz,
            include_heavy_media_speed=include_heavy_media_speed,
            include_short_calls_speed=include_short_calls_speed,
        )
        conn = _open_for_query(cfg, do_sync=do_sync)
        try:
            rows = query_by_day(conn, flt, by_model=by_model, pricing=pricing)
            pooled_pct = query_overall_timing_percentiles(conn, flt) if (fmt == "table" and speed and rows) else None
        finally:
            conn.close()

        if fmt == "json":
            write_json(
                [
                    {
                        "date": r.day,
                        "weekday": r.weekday,
                        **({"model": r.model} if by_model else {}),
                        **r.totals.to_dict(),
                        **r.cost.to_dict(),
                        **r.timing.to_dict(),
                    }
                    for r in rows
                ],
            )
        elif fmt == "csv":
            headers = ["date", "weekday"]
            if by_model:
                headers.append("model")
            headers.extend(
                ["calls", "uncached_input", "cache_read", "total_input", "cache_hit_pct", "output", "total_tokens"],
            )
            headers.extend(_csv_cost_headers(cost_detail=costs))
            headers.extend(_csv_timing_headers(timing_detail=timing))
            headers.extend(_csv_speed_headers(speed_detail=speed))
            csv_rows = [
                [
                    r.day,
                    r.weekday,
                    *([r.model or "unknown"] if by_model else []),
                    r.totals.calls,
                    r.totals.uncached_input,
                    r.totals.cache_read,
                    r.totals.total_input,
                    round(r.totals.cache_hit_pct, 2),
                    r.totals.output,
                    r.totals.total_tokens,
                    *_csv_cost_cells(r.cost, cost_detail=costs),
                    *_csv_timing_cells(r.timing, timing_detail=timing),
                    *_csv_speed_cells(r.totals, r.cost, r.timing, speed_detail=speed),
                ]
                for r in rows
            ]
            write_csv(headers, csv_rows)
        else:
            render_days(
                _stdout_console,
                rows,
                by_model=by_model,
                title=f"Token Usage by Day{_filter_subtitle(flt)}",
                exact=exact,
                cost_detail=costs,
                timing_detail=timing,
                speed_detail=speed,
                pooled_percentiles=pooled_pct,
            )

    _run_guarded(_exec)


@app.command()
def models(
    *,
    last_days: Annotated[
        int | None, typer.Option("--days", "-d", help="Limit to the last N local calendar days.")
    ] = None,
    since: Annotated[str | None, typer.Option("--since", help="Start local date (YYYY-MM-DD, inclusive).")] = None,
    until: Annotated[str | None, typer.Option("--until", help="End local date (YYYY-MM-DD, inclusive).")] = None,
    project: Annotated[
        str | None, typer.Option("--project", "-p", help="Filter by project ID or name substring.")
    ] = None,
    model: Annotated[str | None, typer.Option("--model", "-m", help="Filter by model name substring.")] = None,
    tz: Annotated[str | None, typer.Option("--tz", help="IANA timezone for calendar day filters.")] = None,
    db: Annotated[Path | None, typer.Option("--db", help="Override SQLite database path.")] = None,
    do_sync: Annotated[bool, typer.Option("--sync", help="Run incremental transcript sync before querying.")] = False,
    exact: Annotated[
        bool,
        typer.Option("--exact", "-e", help="Show exact comma-separated integers instead of K/M/B."),
    ] = False,
    costs: Annotated[
        bool,
        typer.Option("--costs", "-c", help="Show detailed input/cache/output API cost breakdown."),
    ] = False,
    timing: Annotated[
        bool,
        typer.Option("--timing", "-t", help="Show model/tool/user-wait timing and throughput breakdown."),
    ] = False,
    speed: Annotated[
        bool,
        typer.Option("--speed", help="Show per-call latency (p50/p90/avg), verbosity, $/call, and Out/s."),
    ] = False,
    include_heavy_media_speed: Annotated[
        bool,
        typer.Option(
            "--include-heavy-media-speed",
            help="Include video/audio heavy-media calls when computing Out/s speed.",
        ),
    ] = False,
    include_short_calls_speed: Annotated[
        bool,
        typer.Option(
            "--include-short-calls-speed",
            help="Include short (<500 output token) calls when computing Out/s speed.",
        ),
    ] = False,
    fmt: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format: table, json, or csv.")] = "table",
) -> None:
    """Show token usage grouped by model."""

    def _exec() -> None:
        _validate_detail_flags(costs=costs, timing=timing, speed=speed)
        cfg = load_config(db_override=db, tz_override=tz)
        pricing = load_pricing_catalog(cfg.pricing_path)
        flt = _resolve_filter(
            cfg,
            days=last_days,
            since=since,
            until=until,
            project=project,
            model=model,
            tz_name=tz,
            include_heavy_media_speed=include_heavy_media_speed,
            include_short_calls_speed=include_short_calls_speed,
        )
        conn = _open_for_query(cfg, do_sync=do_sync)
        try:
            rows = query_by_model(conn, flt, pricing=pricing)
            pooled_pct = query_overall_timing_percentiles(conn, flt) if (fmt == "table" and speed and rows) else None
        finally:
            conn.close()

        if fmt == "json":
            write_json(
                [
                    {
                        "model": r.model,
                        **r.totals.to_dict(),
                        **r.cost.to_dict(),
                        **r.timing.to_dict(),
                        "rate": r.matched_rate.to_dict() if r.matched_rate is not None else None,
                    }
                    for r in rows
                ],
            )
        elif fmt == "csv":
            write_csv(
                [
                    "model",
                    "calls",
                    "uncached_input",
                    "cache_read",
                    "total_input",
                    "cache_hit_pct",
                    "output",
                    "total_tokens",
                    *_csv_cost_headers(cost_detail=costs),
                    *_csv_timing_headers(timing_detail=timing),
                    *_csv_speed_headers(speed_detail=speed),
                ],
                [
                    [
                        r.model,
                        r.totals.calls,
                        r.totals.uncached_input,
                        r.totals.cache_read,
                        r.totals.total_input,
                        round(r.totals.cache_hit_pct, 2),
                        r.totals.output,
                        r.totals.total_tokens,
                        *_csv_cost_cells(r.cost, cost_detail=costs),
                        *_csv_timing_cells(r.timing, timing_detail=timing),
                        *_csv_speed_cells(r.totals, r.cost, r.timing, speed_detail=speed),
                    ]
                    for r in rows
                ],
            )
        else:
            render_models(
                _stdout_console,
                rows,
                title=f"Token Usage by Model{_filter_subtitle(flt)}",
                exact=exact,
                cost_detail=costs,
                timing_detail=timing,
                speed_detail=speed,
                pooled_percentiles=pooled_pct,
            )

    _run_guarded(_exec)


@app.command()
def projects(
    *,
    last_days: Annotated[
        int | None, typer.Option("--days", "-d", help="Limit to the last N local calendar days.")
    ] = None,
    since: Annotated[str | None, typer.Option("--since", help="Start local date (YYYY-MM-DD, inclusive).")] = None,
    until: Annotated[str | None, typer.Option("--until", help="End local date (YYYY-MM-DD, inclusive).")] = None,
    project: Annotated[
        str | None, typer.Option("--project", "-p", help="Filter by project ID or name substring.")
    ] = None,
    model: Annotated[str | None, typer.Option("--model", "-m", help="Filter by model name substring.")] = None,
    tz: Annotated[str | None, typer.Option("--tz", help="IANA timezone for calendar day filters.")] = None,
    db: Annotated[Path | None, typer.Option("--db", help="Override SQLite database path.")] = None,
    do_sync: Annotated[bool, typer.Option("--sync", help="Run incremental transcript sync before querying.")] = False,
    exact: Annotated[
        bool,
        typer.Option("--exact", "-e", help="Show exact comma-separated integers instead of K/M/B."),
    ] = False,
    costs: Annotated[
        bool,
        typer.Option("--costs", "-c", help="Show detailed input/cache/output API cost breakdown."),
    ] = False,
    timing: Annotated[
        bool,
        typer.Option("--timing", "-t", help="Show model/tool/user-wait timing and throughput breakdown."),
    ] = False,
    speed: Annotated[
        bool,
        typer.Option("--speed", help="Show per-call latency (p50/p90/avg), verbosity, $/call, and Out/s."),
    ] = False,
    include_heavy_media_speed: Annotated[
        bool,
        typer.Option(
            "--include-heavy-media-speed",
            help="Include video/audio heavy-media calls when computing Out/s speed.",
        ),
    ] = False,
    include_short_calls_speed: Annotated[
        bool,
        typer.Option(
            "--include-short-calls-speed",
            help="Include short (<500 output token) calls when computing Out/s speed.",
        ),
    ] = False,
    fmt: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format: table, json, or csv.")] = "table",
) -> None:
    """Show token usage grouped by Antigravity project."""

    def _exec() -> None:
        _validate_detail_flags(costs=costs, timing=timing, speed=speed)
        cfg = load_config(db_override=db, tz_override=tz)
        pricing = load_pricing_catalog(cfg.pricing_path)
        flt = _resolve_filter(
            cfg,
            days=last_days,
            since=since,
            until=until,
            project=project,
            model=model,
            tz_name=tz,
            include_heavy_media_speed=include_heavy_media_speed,
            include_short_calls_speed=include_short_calls_speed,
        )
        conn = _open_for_query(cfg, do_sync=do_sync)
        try:
            rows = query_by_project(conn, flt, pricing=pricing)
            pooled_pct = query_overall_timing_percentiles(conn, flt) if (fmt == "table" and speed and rows) else None
        finally:
            conn.close()

        if fmt == "json":
            write_json(
                [
                    {
                        "project_id": r.project_id,
                        "project_name": r.project_name,
                        "root_conversations": r.root_conversations,
                        "subagents": r.subagents,
                        **r.totals.to_dict(),
                        **r.cost.to_dict(),
                        **r.timing.to_dict(),
                    }
                    for r in rows
                ],
            )
        elif fmt == "csv":
            write_csv(
                [
                    "project_id",
                    "project_name",
                    "root_conversations",
                    "subagents",
                    "calls",
                    "uncached_input",
                    "cache_read",
                    "total_input",
                    "cache_hit_pct",
                    "output",
                    "total_tokens",
                    *_csv_cost_headers(cost_detail=costs),
                    *_csv_timing_headers(timing_detail=timing),
                    *_csv_speed_headers(speed_detail=speed),
                ],
                [
                    [
                        r.project_id,
                        r.project_name,
                        r.root_conversations,
                        r.subagents,
                        r.totals.calls,
                        r.totals.uncached_input,
                        r.totals.cache_read,
                        r.totals.total_input,
                        round(r.totals.cache_hit_pct, 2),
                        r.totals.output,
                        r.totals.total_tokens,
                        *_csv_cost_cells(r.cost, cost_detail=costs),
                        *_csv_timing_cells(r.timing, timing_detail=timing),
                        *_csv_speed_cells(r.totals, r.cost, r.timing, speed_detail=speed),
                    ]
                    for r in rows
                ],
            )
        else:
            render_projects(
                _stdout_console,
                rows,
                title=f"Token Usage by Project{_filter_subtitle(flt)}",
                exact=exact,
                cost_detail=costs,
                timing_detail=timing,
                speed_detail=speed,
                pooled_percentiles=pooled_pct,
            )

    _run_guarded(_exec)


@app.command()
def conversations(
    *,
    last_days: Annotated[
        int | None, typer.Option("--days", "-d", help="Limit to the last N local calendar days.")
    ] = None,
    since: Annotated[str | None, typer.Option("--since", help="Start local date (YYYY-MM-DD, inclusive).")] = None,
    until: Annotated[str | None, typer.Option("--until", help="End local date (YYYY-MM-DD, inclusive).")] = None,
    project: Annotated[
        str | None, typer.Option("--project", "-p", help="Filter by project ID or name substring.")
    ] = None,
    model: Annotated[str | None, typer.Option("--model", "-m", help="Filter by model name substring.")] = None,
    limit: Annotated[int, typer.Option("--limit", "-n", help="Max conversations to show (0 for all).")] = 25,
    sort_by: Annotated[
        SortOrder,
        typer.Option("--sort", "-s", help="Sort order: total, recent, output, uncached, or time."),
    ] = "total",
    rollup: Annotated[
        bool,
        typer.Option("--rollup/--no-rollup", help="Roll subagent tokens into their parent root conversation."),
    ] = True,
    tz: Annotated[str | None, typer.Option("--tz", help="IANA timezone for timestamps and day filters.")] = None,
    db: Annotated[Path | None, typer.Option("--db", help="Override SQLite database path.")] = None,
    do_sync: Annotated[bool, typer.Option("--sync", help="Run incremental transcript sync before querying.")] = False,
    exact: Annotated[
        bool,
        typer.Option("--exact", "-e", help="Show exact comma-separated integers instead of K/M/B."),
    ] = False,
    costs: Annotated[
        bool,
        typer.Option("--costs", "-c", help="Show detailed input/cache/output API cost breakdown."),
    ] = False,
    timing: Annotated[
        bool,
        typer.Option("--timing", "-t", help="Show model/tool/user-wait timing and throughput breakdown."),
    ] = False,
    speed: Annotated[
        bool,
        typer.Option("--speed", help="Show per-call latency (p50/p90/avg), verbosity, $/call, and Out/s."),
    ] = False,
    include_heavy_media_speed: Annotated[
        bool,
        typer.Option(
            "--include-heavy-media-speed",
            help="Include video/audio heavy-media calls when computing Out/s speed.",
        ),
    ] = False,
    include_short_calls_speed: Annotated[
        bool,
        typer.Option(
            "--include-short-calls-speed",
            help="Include short (<500 output token) calls when computing Out/s speed.",
        ),
    ] = False,
    fmt: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format: table, json, or csv.")] = "table",
) -> None:
    """Show token usage per conversation (with optional subagent roll-up)."""

    def _exec() -> None:
        if limit < 0:
            raise ValidationError("--limit must be 0 or a positive integer.")
        _validate_detail_flags(costs=costs, timing=timing, speed=speed)
        cfg = load_config(db_override=db, tz_override=tz)
        pricing = load_pricing_catalog(cfg.pricing_path)
        flt = _resolve_filter(
            cfg,
            days=last_days,
            since=since,
            until=until,
            project=project,
            model=model,
            tz_name=tz,
            include_heavy_media_speed=include_heavy_media_speed,
            include_short_calls_speed=include_short_calls_speed,
        )
        conn = _open_for_query(cfg, do_sync=do_sync)
        try:
            rows = query_by_conversation(
                conn,
                flt,
                rollup_subagents=rollup,
                limit=limit,
                sort_by=sort_by,
                pricing=pricing,
            )
        finally:
            conn.close()

        if fmt == "json":
            write_json(
                [
                    {
                        "conversation_id": r.conversation_id,
                        "root_conversation_id": r.root_conversation_id,
                        "is_subagent": r.is_subagent,
                        "subagent_count": r.subagent_count,
                        "project_name": r.project_name,
                        "title": r.title,
                        "last_seen_at": r.last_seen_at,
                        **r.totals.to_dict(),
                        **r.cost.to_dict(),
                        **r.timing.to_dict(),
                    }
                    for r in rows
                ],
            )
        elif fmt == "csv":
            write_csv(
                [
                    "conversation_id",
                    "root_conversation_id",
                    "is_subagent",
                    "subagent_count",
                    "project_name",
                    "title",
                    "last_seen_at",
                    "calls",
                    "uncached_input",
                    "cache_read",
                    "total_input",
                    "cache_hit_pct",
                    "output",
                    "total_tokens",
                    *_csv_cost_headers(cost_detail=costs),
                    *_csv_timing_headers(timing_detail=timing),
                    *_csv_speed_headers(speed_detail=speed),
                ],
                [
                    [
                        r.conversation_id,
                        r.root_conversation_id,
                        int(r.is_subagent),
                        r.subagent_count,
                        r.project_name,
                        r.title,
                        r.last_seen_at or "",
                        r.totals.calls,
                        r.totals.uncached_input,
                        r.totals.cache_read,
                        r.totals.total_input,
                        round(r.totals.cache_hit_pct, 2),
                        r.totals.output,
                        r.totals.total_tokens,
                        *_csv_cost_cells(r.cost, cost_detail=costs),
                        *_csv_timing_cells(r.timing, timing_detail=timing),
                        *_csv_speed_cells(r.totals, r.cost, r.timing, speed_detail=speed),
                    ]
                    for r in rows
                ],
            )
        else:
            mode_label = "" if rollup else " [raw]"
            render_conversations(
                _stdout_console,
                rows,
                tz=flt.tz,
                title=f"Token Usage by Conversation{mode_label}{_filter_subtitle(flt)}",
                exact=exact,
                cost_detail=costs,
                timing_detail=timing,
                speed_detail=speed,
            )

    _run_guarded(_exec)


@app.command()
def show(
    conversation_id: Annotated[str, typer.Argument(help="Full conversation UUID or unambiguous prefix.")],
    *,
    rollup: Annotated[
        bool,
        typer.Option("--rollup/--no-rollup", help="Include subagent tokens in the breakdown."),
    ] = True,
    tz: Annotated[str | None, typer.Option("--tz", help="IANA timezone for timestamps and daily activity.")] = None,
    db: Annotated[Path | None, typer.Option("--db", help="Override SQLite database path.")] = None,
    do_sync: Annotated[bool, typer.Option("--sync", help="Run incremental transcript sync before querying.")] = False,
    exact: Annotated[
        bool,
        typer.Option("--exact", "-e", help="Show exact comma-separated integers instead of K/M/B."),
    ] = False,
    costs: Annotated[
        bool,
        typer.Option("--costs", "-c", help="Show detailed input/cache/output API cost breakdown."),
    ] = False,
    timing: Annotated[
        bool,
        typer.Option("--timing", "-t", help="Show model/tool/user-wait timing and throughput breakdown."),
    ] = False,
    speed: Annotated[
        bool,
        typer.Option("--speed", help="Show per-call latency (p50/p90/avg), verbosity, $/call, and Out/s."),
    ] = False,
    include_heavy_media_speed: Annotated[
        bool,
        typer.Option(
            "--include-heavy-media-speed",
            help="Include video/audio heavy-media calls when computing Out/s speed.",
        ),
    ] = False,
    include_short_calls_speed: Annotated[
        bool,
        typer.Option(
            "--include-short-calls-speed",
            help="Include short (<500 output token) calls when computing Out/s speed.",
        ),
    ] = False,
    fmt: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format: table or json.")] = "table",
) -> None:
    """Inspect model, daily, and subagent token breakdown for one conversation."""

    def _exec() -> None:
        if fmt == "csv":
            raise ValidationError("`show` supports `--format table` or `--format json`.")
        _validate_detail_flags(costs=costs, timing=timing, speed=speed)
        cfg = load_config(db_override=db, tz_override=tz)
        pricing = load_pricing_catalog(cfg.pricing_path)
        tz_info = resolve_timezone(tz or cfg.timezone_name)
        conn = _open_for_query(cfg, do_sync=do_sync)
        try:
            detail = query_conversation_detail(
                conn,
                conversation_id,
                tz=tz_info,
                rollup_subagents=rollup,
                pricing=pricing,
                include_heavy_media_speed=include_heavy_media_speed,
                include_short_calls_speed=include_short_calls_speed,
            )
        finally:
            conn.close()

        if fmt == "json":
            write_json(
                {
                    "conversation_id": detail.conversation_id,
                    "root_conversation_id": detail.root_conversation_id,
                    "is_subagent": detail.is_subagent,
                    "project_id": detail.project_id,
                    "project_name": detail.project_name,
                    "title": detail.title,
                    "source_app": detail.source_app,
                    "first_seen_at": detail.first_seen_at,
                    "last_seen_at": detail.last_seen_at,
                    "rollup_subagents": detail.rollup_subagents,
                    "totals": {**detail.totals.to_dict(), **detail.cost.to_dict(), **detail.timing.to_dict()},
                    "by_model": [
                        {
                            "model": m.model,
                            **m.totals.to_dict(),
                            **m.cost.to_dict(),
                            **m.timing.to_dict(),
                            "rate": m.matched_rate.to_dict() if m.matched_rate is not None else None,
                        }
                        for m in detail.by_model
                    ],
                    "by_day": [
                        {
                            "date": d.day,
                            "weekday": d.weekday,
                            **d.totals.to_dict(),
                            **d.cost.to_dict(),
                            **d.timing.to_dict(),
                        }
                        for d in detail.by_day
                    ],
                    "subagents": [
                        {
                            "conversation_id": s.conversation_id,
                            "title": s.title,
                            "last_seen_at": s.last_seen_at,
                            **s.totals.to_dict(),
                            **s.cost.to_dict(),
                            **s.timing.to_dict(),
                        }
                        for s in detail.subagents
                    ],
                },
            )
        else:
            render_conversation_detail(
                _stdout_console,
                detail,
                tz=tz_info,
                exact=exact,
                cost_detail=costs,
                timing_detail=timing,
                speed_detail=speed,
            )

    _run_guarded(_exec)


def _print_export_summary(console: Console, report: ExportReport) -> None:
    enc_tag = "encrypted" if report.encrypted else "plaintext"
    extra = ", titles redacted" if report.redacted_titles else ""
    console.print(
        f"[green]Exported[/green] device [bold]{escape(report.device_id)}[/bold] "
        f"({fmt_bytes(report.bytes_written)}, {enc_tag}{extra}) → "
        f"[dim]{escape(report.destination)}[/dim]\n"
        f"  {report.invocations:,} invocations · {report.conversations:,} conversations · "
        f"{report.projects:,} projects · {report.quota_cycles:,} quota cycles · "
        f"{report.quota_snapshots:,} quota snapshots",
    )
    if report.removed_counterpart:
        console.print(f"  [dim]Removed previous counterpart snapshot: {escape(report.removed_counterpart)}[/dim]")
    if report.cleanup_warning:
        console.print(f"  [yellow]Warning:[/yellow] {escape(report.cleanup_warning)}")


def _print_merge_summary(console: Console, report: MergeReport) -> None:
    prefix = "[yellow]Dry-run merge[/yellow]" if report.dry_run else "[green]Merged[/green]"
    if not report.sources_merged:
        skipped_note = (
            f" ({report.sources_skipped_self} own snapshot(s) skipped)" if report.sources_skipped_self else ""
        )
        console.print(f"{prefix}: no remote snapshots found to merge{skipped_note}.")
        return
    skipped_note = f", {report.sources_skipped_self} own skipped" if report.sources_skipped_self else ""
    console.print(
        f"{prefix} {len(report.sources_merged)} snapshot(s){skipped_note} → "
        f"[bold]+{report.invocations_inserted:,}[/bold] new / {report.invocations_updated:,} updated invocations · "
        f"+{report.conversations_inserted:,}/{report.conversations_updated:,} conversations · "
        f"+{report.projects_inserted:,}/{report.projects_updated:,} projects · "
        f"+{report.quota_cycles_inserted:,}/{report.quota_cycles_updated:,} quota cycles · "
        f"+{report.quota_snapshots_inserted:,} quota snapshots",
    )
    for src in report.sources_merged:
        enc_label = "encrypted" if src.encrypted else "plaintext"
        console.print(
            f"  [dim]• {escape(src.device_id)} ({enc_label}, {src.exported_at}): "
            f"+{src.invocations_inserted:,} inv, +{src.conversations_inserted:,} conv, "
            f"+{src.quota_snapshots_inserted:,} quota snaps[/dim]",
        )


@app.command("export")
def export_cmd(
    *,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write snapshot directly to a local file."),
    ] = None,
    target: Annotated[
        str | None,
        typer.Option("--target", "-t", help="Override sync target (local directory or s3://bucket/prefix)."),
    ] = None,
    device: Annotated[
        str | None,
        typer.Option("--device", help="Override device ID (default: AGY_TOKENS_DEVICE_ID, sync.json, or hostname)."),
    ] = None,
    redact_titles: Annotated[
        bool | None,
        typer.Option("--redact-titles/--no-redact-titles", help="Strip conversation titles from exported snapshot."),
    ] = None,
    encrypt: Annotated[
        bool | None,
        typer.Option(
            "--encrypt/--no-encrypt",
            help="Encrypt snapshot with AES-256-GCM (default: auto when an encryption key is configured).",
        ),
    ] = None,
    sync_config: Annotated[Path | None, typer.Option("--sync-config", help="Override sync.json path.")] = None,
    db: Annotated[Path | None, typer.Option("--db", help="Override SQLite database path.")] = None,
    fmt: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format: table or json.")] = "table",
) -> None:
    """Export local token & quota history to a `.json.gz` (or encrypted `.enc`) snapshot."""

    def _exec() -> None:
        if fmt == "csv":
            raise ValidationError("`export` supports `--format table` or `--format json`.")
        cfg = load_config(db_override=db)
        sync_cfg = load_sync_config(
            cfg,
            sync_config_override=sync_config,
            target_override=target,
            device_override=device,
            redact_titles_override=redact_titles,
        )
        report = export_snapshot(
            cfg,
            sync_cfg,
            output_path=output,
            target_override=target,
            encrypt=encrypt,
        )
        if fmt == "json":
            write_json(report.to_dict())
        else:
            _print_export_summary(_stderr_console, report)

    _run_guarded(_exec)


@app.command("merge")
def merge_cmd(
    sources: Annotated[
        list[Path] | None,
        typer.Argument(help="Local snapshot file(s) or directory(s) to merge (omit to pull from sync target)."),
    ] = None,
    *,
    target: Annotated[
        str | None,
        typer.Option("--target", "-t", help="Override sync target (local directory or s3://bucket/prefix)."),
    ] = None,
    device: Annotated[
        str | None,
        typer.Option("--device", help="Override current device ID used when skipping own snapshots."),
    ] = None,
    include_self: Annotated[
        bool,
        typer.Option("--include-self", help="Also merge snapshots belonging to the current device."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Preview rows that would be inserted/updated without modifying usage.db."),
    ] = False,
    sync_config: Annotated[Path | None, typer.Option("--sync-config", help="Override sync.json path.")] = None,
    db: Annotated[Path | None, typer.Option("--db", help="Override SQLite database path.")] = None,
    fmt: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format: table or json.")] = "table",
) -> None:
    """Idempotently merge one or more device snapshots into local SQLite storage."""

    def _exec() -> None:
        if fmt == "csv":
            raise ValidationError("`merge` supports `--format table` or `--format json`.")
        cfg = load_config(db_override=db)
        sync_cfg = load_sync_config(
            cfg,
            sync_config_override=sync_config,
            target_override=target,
            device_override=device,
        )
        report = merge_snapshots(
            cfg,
            sync_cfg,
            sources=sources or (),
            target_override=target,
            include_self=include_self,
            dry_run=dry_run,
        )
        if fmt == "json":
            write_json(report.to_dict())
        else:
            _print_merge_summary(_stderr_console, report)

    _run_guarded(_exec)


@app.command()
def sync(
    *,
    force: Annotated[bool, typer.Option("--force", help="Re-parse all transcripts even if unchanged.")] = False,
    no_api: Annotated[bool, typer.Option("--no-api", help="Skip ConversationService metadata lookup.")] = False,
    no_quota: Annotated[bool, typer.Option("--no-quota", help="Skip live quota refresh.")] = False,
    remote: Annotated[
        bool,
        typer.Option(
            "--remote",
            help="Opt-in: after local sync, merge remote snapshots and export this device's snapshot.",
        ),
    ] = False,
    target: Annotated[
        str | None,
        typer.Option("--target", "-t", help="Override remote sync target (requires --remote)."),
    ] = None,
    device: Annotated[
        str | None,
        typer.Option("--device", help="Override device ID for remote sync (requires --remote)."),
    ] = None,
    redact_titles: Annotated[
        bool | None,
        typer.Option(
            "--redact-titles/--no-redact-titles", help="Strip conversation titles on export (requires --remote)."
        ),
    ] = None,
    encrypt: Annotated[
        bool | None,
        typer.Option("--encrypt/--no-encrypt", help="Control remote snapshot encryption (requires --remote)."),
    ] = None,
    sync_config: Annotated[
        Path | None,
        typer.Option("--sync-config", help="Override sync.json path (requires --remote)."),
    ] = None,
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="Suppress human-readable sync summary.")] = False,
    db: Annotated[Path | None, typer.Option("--db", help="Override SQLite database path.")] = None,
) -> None:
    """Scan local Antigravity transcript logs and upsert token usage into SQLite."""

    def _exec() -> None:
        if not remote and any(opt is not None for opt in (target, device, redact_titles, encrypt, sync_config)):
            raise ValidationError(
                "Remote sync options (--target, --device, --redact-titles, --encrypt, --sync-config) "
                "require `--remote`.",
            )
        cfg = load_config(db_override=db)
        sync_cfg = None
        remote_store = None
        if remote:
            sync_cfg = load_sync_config(
                cfg,
                sync_config_override=sync_config,
                target_override=target,
                device_override=device,
                redact_titles_override=redact_titles,
            )
            remote_store = open_snapshot_store(sync_cfg, target_override=target)

        report = sync_all(cfg, force=force, use_api=not no_api)
        if not quiet:
            _stderr_console.print(
                f"[green]Synced[/green] {report.transcripts_parsed}/{report.transcripts_found} transcripts "
                f"({report.transcripts_skipped} unchanged) → "
                f"[bold]+{report.invocations_inserted:,}[/bold] new, "
                f"{report.invocations_updated:,} updated invocations "
                f"(API metadata: {report.api_enriched}, bad lines: {report.bad_lines}) "
                f"in [dim]{escape(str(cfg.db_path))}[/dim]",
            )
        if not no_quota:
            q_res = refresh_quota(cfg)
            if q_res.ok and not quiet:
                _stderr_console.print(
                    f"[green]Quota updated[/green]: {q_res.buckets_seen} buckets "
                    f"({q_res.snapshots_inserted} new snapshot(s))",
                )
            elif not q_res.ok and not quiet:
                _stderr_console.print(f"[yellow]Warning:[/yellow] Quota refresh skipped: {escape(q_res.warning or '')}")

        if remote and sync_cfg is not None and remote_store is not None:
            merge_rep = merge_snapshots(cfg, sync_cfg, store=remote_store)
            if not quiet:
                _print_merge_summary(_stderr_console, merge_rep)
            export_rep = export_snapshot(cfg, sync_cfg, encrypt=encrypt, store=remote_store)
            if not quiet:
                _print_export_summary(_stderr_console, export_rep)

    _run_guarded(_exec)


def _has_cached_quota(db_path: Path) -> bool:
    if not db_path.is_file():
        return False
    conn = open_db(db_path, readonly=True)
    try:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'quota_latest'",
        ).fetchone()
        if exists is None:
            return False
        return conn.execute("SELECT COUNT(*) FROM quota_latest").fetchone()[0] > 0
    finally:
        conn.close()


@app.command()
def quota(
    *,
    refresh: Annotated[
        bool | None,
        typer.Option(
            "--refresh/--no-refresh",
            "-r",
            help="Poll `agy usage --json` first (default: auto-refresh only when no quota data is cached).",
        ),
    ] = None,
    group: Annotated[
        QuotaGroupFilter,
        typer.Option("--group", "-g", help="Filter cycles by model group: all, gemini, or 3p."),
    ] = "all",
    window: Annotated[
        QuotaWindowFilter,
        typer.Option("--window", "-w", help="Cycle window type: weekly, 5h, or all."),
    ] = "weekly",
    limit: Annotated[int, typer.Option("--limit", "-n", help="Max cycles to show (0 for all).")] = 20,
    tz: Annotated[str | None, typer.Option("--tz", help="IANA timezone for timestamps.")] = None,
    db: Annotated[Path | None, typer.Option("--db", help="Override SQLite database path.")] = None,
    exact: Annotated[
        bool,
        typer.Option("--exact", "-e", help="Show exact comma-separated integers instead of K/M/B."),
    ] = False,
    costs: Annotated[
        bool,
        typer.Option("--costs", "-c", help="Show implied 100% weekly capacity estimate."),
    ] = False,
    tokens: Annotated[
        bool,
        typer.Option(
            "--tokens",
            "-t",
            help="Show token usage split into uncached input, cached, output, and total.",
        ),
    ] = False,
    fmt: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format: table, json, or csv.")] = "table",
) -> None:
    """Show live quota limits and recorded weekly/5h cycle history with unused-quota estimates."""

    def _exec() -> None:
        if limit < 0:
            raise ValidationError("--limit must be 0 or a positive integer.")
        cfg = load_config(db_override=db, tz_override=tz)
        pricing = load_pricing_catalog(cfg.pricing_path)
        tz_info = resolve_timezone(tz or cfg.timezone_name)

        should_refresh = refresh if refresh is not None else not _has_cached_quota(cfg.db_path)
        refresh_warning: str | None = None
        if should_refresh:
            q_res = refresh_quota(cfg)
            if not q_res.ok:
                refresh_warning = q_res.warning
                _stderr_console.print(f"[yellow]Warning:[/yellow] Quota refresh failed: {escape(q_res.warning or '')}")

        if not cfg.db_path.is_file():
            raise ValidationError(
                f"Database not found at {cfg.db_path}. Run `agy-tokens sync` or `agy-tokens quota --refresh` first.",
            )

        conn = open_db(cfg.db_path, readonly=True)
        try:
            overview = query_quota_overview(conn, pricing=pricing, window_type=window, group=group, limit=limit)
        finally:
            conn.close()

        if fmt == "json":
            write_json(
                {
                    "live_buckets": [
                        {
                            "bucket_id": b.bucket_id,
                            "group_key": b.group_key,
                            "group_name": b.group_name,
                            "bucket_name": b.bucket_name,
                            "window_type": b.window_type,
                            "models_description": b.models_description,
                            "remaining_fraction": b.remaining_fraction,
                            "remaining_pct": round(b.remaining_fraction * 100.0, 2),
                            "used_pct": round((1.0 - b.remaining_fraction) * 100.0, 2),
                            "reset_time": b.reset_time,
                            "sampled_at": b.sampled_at,
                        }
                        for b in overview.live_buckets
                    ],
                    "cycles": [
                        {
                            "bucket_id": c.bucket_id,
                            "group_key": c.group_key,
                            "group_name": c.group_name,
                            "bucket_name": c.bucket_name,
                            "window_type": c.window_type,
                            "window_start": c.window_start,
                            "reset_time": c.reset_time,
                            "first_sampled_at": c.first_sampled_at,
                            "last_sampled_at": c.last_sampled_at,
                            "first_remaining_fraction": c.first_remaining_fraction,
                            "last_remaining_fraction": c.last_remaining_fraction,
                            "min_remaining_fraction": c.min_remaining_fraction,
                            "exhausted_at": c.exhausted_at,
                            "sample_count": c.sample_count,
                            "status": c.status,
                            "reset_early": c.reset_early,
                            "time_left_seconds": c.time_left_seconds,
                            "unattributed_calls": c.unattributed_calls,
                            "est_unused_usd": round(c.est_unused_usd, 6) if c.est_unused_usd is not None else None,
                            "est_unused_tokens": c.est_unused_tokens,
                            "implied_capacity_usd": (
                                round(c.implied_capacity_usd, 6) if c.implied_capacity_usd is not None else None
                            ),
                            **c.totals.to_dict(),
                            **c.cost.to_dict(),
                        }
                        for c in overview.cycles
                    ],
                    "poll_status": {
                        "last_attempt_at": overview.poll_status.last_attempt_at,
                        "last_success_at": overview.poll_status.last_success_at,
                        "last_error": overview.poll_status.last_error,
                        "consecutive_failures": overview.poll_status.consecutive_failures,
                    },
                    "refresh_warning": refresh_warning,
                    "burndown": (
                        {
                            "bucket_id": overview.active_burndown_key[0],
                            "reset_time": overview.active_burndown_key[1],
                            "window_start": overview.active_burndown_window_start,
                            "points": [
                                {"sampled_at": p.sampled_at, "remaining_fraction": p.remaining_fraction}
                                for p in overview.active_burndown
                            ],
                        }
                        if overview.active_burndown_key is not None
                        else None
                    ),
                },
            )
        elif fmt == "csv":
            write_csv(
                [
                    "bucket_id",
                    "group_name",
                    "window_type",
                    "window_start",
                    "reset_time",
                    "status",
                    "time_left_seconds",
                    "remaining_pct",
                    "calls",
                    *(["uncached_input", "cache_read", "output"] if tokens else []),
                    "total_tokens",
                    "est_cost_usd",
                    "est_unused_usd",
                    "est_unused_tokens",
                    "implied_capacity_usd",
                    "exhausted_at",
                ],
                [
                    [
                        c.bucket_id,
                        c.group_name,
                        c.window_type,
                        c.window_start,
                        c.reset_time,
                        c.status,
                        c.time_left_seconds if c.time_left_seconds is not None else "",
                        round(c.last_remaining_fraction * 100.0, 2),
                        c.totals.calls,
                        *([c.totals.uncached_input, c.totals.cache_read, c.totals.output] if tokens else []),
                        c.totals.total_tokens,
                        round(c.cost.total_usd, 6) if c.cost.has_priced else "",
                        round(c.est_unused_usd, 6) if c.est_unused_usd is not None else "",
                        c.est_unused_tokens if c.est_unused_tokens is not None else "",
                        round(c.implied_capacity_usd, 6) if c.implied_capacity_usd is not None else "",
                        c.exhausted_at or "",
                    ]
                    for c in overview.cycles
                ],
            )
        else:
            window_label = "Weekly" if window == "weekly" else ("5-Hour" if window == "5h" else "All")
            render_quota(
                _stdout_console,
                overview,
                tz=tz_info,
                exact=exact,
                cost_detail=costs,
                token_detail=tokens,
                window_label=window_label,
            )

    _run_guarded(_exec)


@app.command()
def info(
    tz: Annotated[str | None, typer.Option("--tz", help="IANA timezone for timestamps.")] = None,
    db: Annotated[Path | None, typer.Option("--db", help="Override SQLite database path.")] = None,
    sync_config: Annotated[Path | None, typer.Option("--sync-config", help="Override sync.json path.")] = None,
    fmt: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format: table or json.")] = "table",
) -> None:
    """Show database path, record counts, and Stop hook configuration status."""

    def _exec() -> None:
        if fmt == "csv":
            raise ValidationError("`info` supports `--format table` or `--format json`.")
        cfg = load_config(db_override=db, tz_override=tz)
        pricing = load_pricing_catalog(cfg.pricing_path)
        sync_cfg = load_sync_config(cfg, sync_config_override=sync_config)
        tz_info = resolve_timezone(tz or cfg.timezone_name)
        conn = open_db(cfg.db_path, readonly=True) if cfg.db_path.is_file() else None
        try:
            db_info = query_db_info(cfg.db_path, cfg.hooks_file, conn)
        finally:
            if conn is not None:
                conn.close()

        is_s3 = bool(sync_cfg.target and is_s3_target(sync_cfg.target))
        if fmt == "json":
            write_json(
                {
                    "version": __version__,
                    "db_path": str(db_info.db_path),
                    "db_exists": db_info.db_exists,
                    "db_size_bytes": db_info.db_size_bytes,
                    "invocations": db_info.invocations,
                    "root_conversations": db_info.root_conversations,
                    "subagents": db_info.subagents,
                    "projects": db_info.projects,
                    "earliest_at": db_info.earliest_at,
                    "latest_at": db_info.latest_at,
                    "hooks_file": str(db_info.hooks_file),
                    "hook_configured": db_info.hook_configured,
                    "hook_warning": db_info.hook_warning,
                    "pricing": pricing.metadata_dict(),
                    "quota": {
                        "cycles": db_info.quota_cycles,
                        "snapshots": db_info.quota_snapshots,
                        "poll_status": {
                            "last_attempt_at": db_info.quota_poll_status.last_attempt_at,
                            "last_success_at": db_info.quota_poll_status.last_success_at,
                            "last_error": db_info.quota_poll_status.last_error,
                            "consecutive_failures": db_info.quota_poll_status.consecutive_failures,
                        },
                    },
                    "sync": {
                        "config_path": str(sync_cfg.config_path),
                        "config_exists": sync_cfg.config_exists,
                        "configured": bool(sync_cfg.target),
                        "device_id": sync_cfg.device_id,
                        "target": sync_cfg.target,
                        "encrypted": sync_cfg.has_encryption_key,
                        "redact_titles": sync_cfg.redact_titles,
                        "s3_endpoint": sync_cfg.s3.endpoint if is_s3 else None,
                        "s3_region": sync_cfg.s3.region if is_s3 else None,
                        "last_export_at": db_info.remote_sync_status.last_export_at,
                        "last_export_target": db_info.remote_sync_status.last_export_target,
                        "last_import_at": db_info.remote_sync_status.last_import_at,
                        "last_import_target": db_info.remote_sync_status.last_import_target,
                        "last_import_snapshots": db_info.remote_sync_status.last_import_snapshots,
                    },
                },
            )
        else:
            render_info(_stdout_console, db_info, tz=tz_info, pricing=pricing, sync_config=sync_cfg)

    _run_guarded(_exec)


def _run_pricing_show(
    *,
    show_all: bool,
    db: Path | None,
    pricing: Path | None = None,
    fmt: OutputFormat,
) -> None:
    if fmt == "csv":
        raise ValidationError("`pricing show` supports `--format table` or `--format json`.")
    cfg = load_config(db_override=db, pricing_override=pricing)
    catalog = load_pricing_catalog(cfg.pricing_path)

    db_models: list[tuple[str, ModelRate | None]] = []
    matched_keys: set[str] = set()
    if cfg.db_path.is_file():
        conn = open_db(cfg.db_path, readonly=True)
        try:
            raw_models = [
                str(r["model"]) for r in conn.execute("SELECT DISTINCT model FROM invocations ORDER BY LOWER(model)")
            ]
        finally:
            conn.close()
        for name in raw_models:
            rate = catalog.resolve(name)
            db_models.append((name, rate))
            if rate is not None:
                matched_keys.add(rate.model_key)

    if show_all:
        visible_rates = [catalog.rates[k] for k in sorted(catalog.rates)]
    else:
        keys = set(BUNDLED_RATES) | matched_keys
        for k, r in catalog.rates.items():
            if r.origin == "override":
                keys.add(k)
        visible_rates = [catalog.rates[k] for k in sorted(keys) if k in catalog.rates]

    if fmt == "json":
        write_json(
            {
                "metadata": catalog.metadata_dict(),
                "rates": [r.to_dict() for r in visible_rates],
                "db_models": [
                    {
                        "model": name,
                        "matched_rate": rate.to_dict() if rate is not None else None,
                    }
                    for name, rate in db_models
                ],
            },
        )
    else:
        render_pricing_table(
            _stdout_console,
            catalog,
            rates=visible_rates,
            db_models=db_models,
        )


@pricing_app.callback(invoke_without_command=True)
def pricing_default(ctx: typer.Context) -> None:
    """Inspect or refresh API pricing rates (defaults to `show`)."""
    if ctx.invoked_subcommand is None:
        _run_guarded(lambda: _run_pricing_show(show_all=False, db=None, fmt="table"))


@pricing_app.command("show")
def pricing_show(
    show_all: Annotated[bool, typer.Option("--all", "-a", help="Show all loaded rates including fetched models.")] = (
        False
    ),
    db: Annotated[Path | None, typer.Option("--db", help="Override SQLite database path.")] = None,
    pricing: Annotated[Path | None, typer.Option("--pricing", help="Override pricing.json path.")] = None,
    fmt: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format: table or json.")] = "table",
) -> None:
    """Show active API pricing rates and local DB model mappings."""
    _run_guarded(lambda: _run_pricing_show(show_all=show_all, db=db, pricing=pricing, fmt=fmt))


@pricing_app.command("update")
def pricing_update(
    source: Annotated[
        PricingSource,
        typer.Option("--source", "-s", help="Pricing feed to fetch: openrouter or litellm."),
    ] = "openrouter",
    pricing: Annotated[Path | None, typer.Option("--pricing", help="Override pricing.json path.")] = None,
    timeout: Annotated[float, typer.Option("--timeout", help="HTTP timeout in seconds.")] = 15.0,
) -> None:
    """Fetch current API pricing rates on demand and save them locally (preserving overrides)."""

    def _exec() -> None:
        cfg = load_config(pricing_override=pricing)
        target = resolve_pricing_path(cfg)
        report = update_pricing_cache(target, source=source, timeout_seconds=timeout)
        _stderr_console.print(
            f"[green]Updated pricing[/green] from [bold]{report.source}[/bold]: "
            f"{report.rates_fetched} rates ({report.rates_changed} changed, "
            f"{report.overrides_preserved} override(s) preserved) → [dim]{escape(str(report.pricing_path))}[/dim]",
        )

    _run_guarded(_exec)


@plugin_app.command("install")
def plugin_install(
    source: Annotated[
        Path | None,
        typer.Option("--source", "-s", help="Path to the agy-tokens repo directory (defaults to editable checkout)."),
    ] = None,
    target: Annotated[
        Path | None,
        typer.Option(
            "--target", "-t", help="Override install directory (default: ~/.gemini/config/plugins/agy-tokens)."
        ),
    ] = None,
) -> None:
    """Copy-install the Antigravity plugin bundle (auto-configuring .cmd launchers on Windows)."""

    def _exec() -> None:
        cfg = load_config()
        res = install_plugin(cfg, source_dir=source, target_dir=target)
        verb = "Updated" if res.replaced else "Installed"
        _stderr_console.print(
            f"[green]{verb} plugin[/green] ({res.platform_mode}) → [dim]{escape(str(res.target_dir))}[/dim]",
        )
        _stderr_console.print(
            "[dim]Refresh or restart Antigravity App if the plugin does not appear immediately.[/dim]",
        )

    _run_guarded(_exec)


@plugin_app.command("uninstall")
def plugin_uninstall(
    target: Annotated[
        Path | None,
        typer.Option("--target", "-t", help="Override installed plugin directory."),
    ] = None,
    purge_data: Annotated[
        bool,
        typer.Option("--purge-data", help="Also delete usage.db (and WAL sidecars) and pricing.json."),
    ] = False,
) -> None:
    """Remove the installed Antigravity plugin directory (keeps usage data unless --purge-data)."""

    def _exec() -> None:
        cfg = load_config()
        res = uninstall_plugin(cfg, target_dir=target, purge_data=purge_data)
        if res.removed_plugin:
            _stderr_console.print(f"[green]Removed plugin[/green] from [dim]{escape(str(res.target_dir))}[/dim]")
        else:
            _stderr_console.print(f"[yellow]Plugin directory not found:[/yellow] {escape(str(res.target_dir))}")
        if res.removed_data_paths:
            removed_list = ", ".join(escape(str(p)) for p in res.removed_data_paths)
            _stderr_console.print(f"[green]Purged data:[/green] {removed_list}")
        elif res.kept_data_paths:
            kept_list = ", ".join(escape(str(p)) for p in res.kept_data_paths)
            _stderr_console.print(f"[dim]Kept usage data ({kept_list}). Pass --purge-data to delete it.[/dim]")

    _run_guarded(_exec)


@app.command()
def hook() -> None:
    """Process an Antigravity Stop hook JSON payload from stdin (fail-open)."""
    from agy_tokens.hook import main as hook_main  # noqa: PLC0415

    hook_main()


def main() -> None:
    """CLI entrypoint with fast-path dispatch for `agy-tokens hook`."""
    if sys.argv[1:2] == ["hook"] and not (set(sys.argv[2:]) & {"-h", "--help"}):
        from agy_tokens.hook import main as hook_main  # noqa: PLC0415

        hook_main()
        return
    app()
