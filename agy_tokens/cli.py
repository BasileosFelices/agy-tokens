"""Typer CLI for querying and syncing Antigravity token usage."""

import sqlite3
import sys
from collections.abc import Callable, Sequence
from datetime import timedelta
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape

from agy_tokens import __version__
from agy_tokens.config import AppConfig, SyncConfig, load_config, load_sync_config, resolve_pricing_path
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
from agy_tokens.quota import QuotaRefreshResult, refresh_quota
from agy_tokens.render import (
    ActionFormat,
    ReportFormat,
    ReportView,
    TableJsonFormat,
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
from agy_tokens.storage import SnapshotStore, is_s3_target, open_snapshot_store
from agy_tokens.sync import sync_all
from agy_tokens.time_utils import local_today, parse_date_arg, resolve_timezone


class SpeedInclude(StrEnum):
    """Call categories normally excluded from `Out/s` speed calculations."""

    MEDIA = "media"
    SHORT = "short"
    ALL = "all"


_PANEL_REPORTS = "Reports"
_PANEL_SYNC = "Sync & Snapshots"
_PANEL_CONFIG = "Configuration"

_OPT_FILTERS = "Filters"
_OPT_OUTPUT = "Output"
_OPT_DATABASE = "Database"
_OPT_REMOTE = "Remote Sync"

app = typer.Typer(
    name="agy-tokens",
    help="Long-term SQLite token usage tracker and reporter for Google Antigravity.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)
snapshot_app = typer.Typer(
    name="snapshot",
    help="Export and merge multi-device usage snapshots.",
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
    no_args_is_help=True,
    rich_markup_mode="rich",
)
app.add_typer(snapshot_app, name="snapshot", rich_help_panel=_PANEL_SYNC)
app.add_typer(pricing_app, name="pricing", rich_help_panel=_PANEL_CONFIG)
app.add_typer(plugin_app, name="plugin", rich_help_panel=_PANEL_CONFIG)

_stdout_console = Console()
_stderr_console = Console(stderr=True)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"agy-tokens {__version__}")
        raise typer.Exit


@app.callback()
def root_callback(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show version and exit.",
        ),
    ] = False,
) -> None:
    """Long-term SQLite token usage tracker and reporter for Google Antigravity."""


# Shared CLI option type aliases
DaysOpt = Annotated[
    int | None,
    typer.Option("--days", "-d", help="Limit to the last N local calendar days.", rich_help_panel=_OPT_FILTERS),
]
SinceOpt = Annotated[
    str | None,
    typer.Option("--since", help="Start local date (YYYY-MM-DD, inclusive).", rich_help_panel=_OPT_FILTERS),
]
UntilOpt = Annotated[
    str | None,
    typer.Option("--until", help="End local date (YYYY-MM-DD, inclusive).", rich_help_panel=_OPT_FILTERS),
]
ProjectOpt = Annotated[
    str | None,
    typer.Option("--project", "-p", help="Filter by project ID or name substring.", rich_help_panel=_OPT_FILTERS),
]
ModelOpt = Annotated[
    str | None,
    typer.Option("--model", "-m", help="Filter by model name substring.", rich_help_panel=_OPT_FILTERS),
]
TzOpt = Annotated[
    str | None,
    typer.Option("--tz", help="IANA timezone for calendar days and timestamps.", rich_help_panel=_OPT_DATABASE),
]
DbOpt = Annotated[
    Path | None,
    typer.Option("--db", help="Override SQLite database path.", rich_help_panel=_OPT_DATABASE),
]
SyncOpt = Annotated[
    bool,
    typer.Option("--sync", help="Run incremental transcript sync before querying.", rich_help_panel=_OPT_DATABASE),
]
ExactOpt = Annotated[
    bool,
    typer.Option(
        "--exact",
        "-e",
        help="Show exact comma-separated integers instead of K/M/B.",
        rich_help_panel=_OPT_OUTPUT,
    ),
]
ViewOpt = Annotated[
    ReportView,
    typer.Option(
        "--view",
        "-v",
        help="Table/CSV metric view: tokens, costs, timing, or speed.",
        rich_help_panel=_OPT_OUTPUT,
    ),
]
SpeedIncludeOpt = Annotated[
    list[SpeedInclude] | None,
    typer.Option(
        "--speed-include",
        help="Include calls normally excluded from Out/s (media, short, or all; repeatable).",
        rich_help_panel=_OPT_OUTPUT,
    ),
]
ReportFormatOpt = Annotated[
    ReportFormat,
    typer.Option("--format", "-f", help="Output format: table, json, or csv.", rich_help_panel=_OPT_OUTPUT),
]
TableJsonFormatOpt = Annotated[
    TableJsonFormat,
    typer.Option("--format", "-f", help="Output format: table or json.", rich_help_panel=_OPT_OUTPUT),
]
ActionFormatOpt = Annotated[
    ActionFormat,
    typer.Option("--format", "-f", help="Output format: text or json.", rich_help_panel=_OPT_OUTPUT),
]


def _parse_speed_include(items: Sequence[SpeedInclude] | None) -> tuple[bool, bool]:
    chosen = set(items or ())
    if SpeedInclude.ALL in chosen:
        return True, True
    return (SpeedInclude.MEDIA in chosen), (SpeedInclude.SHORT in chosen)


def _csv_view_headers(view: ReportView) -> list[str]:
    if view == "costs":
        return [
            "est_input_cost_usd",
            "est_cache_cost_usd",
            "est_output_cost_usd",
            "est_cost_usd",
            "unpriced_calls",
            "est_cost_per_call_usd",
        ]
    if view == "timing":
        return [
            "est_cost_usd",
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
    if view == "speed":
        return [
            "est_cost_usd",
            "timed_calls",
            "avg_model_seconds",
            "p50_model_seconds",
            "p90_model_seconds",
            "avg_output_per_call",
            "est_cost_per_call_usd",
            "output_tokens_per_sec",
        ]
    return ["est_cost_usd"]


def _csv_view_cells(
    totals: TokenTotals,
    cost: CostBreakdown,
    timing: TimingTotals,
    *,
    view: ReportView,
) -> list[object]:
    c_info = cost.to_dict()
    est_cost = c_info["est_cost_usd"] if c_info["est_cost_usd"] is not None else ""
    if view == "costs":
        return [
            c_info["est_input_cost_usd"] if c_info["est_input_cost_usd"] is not None else "",
            c_info["est_cache_cost_usd"] if c_info["est_cache_cost_usd"] is not None else "",
            c_info["est_output_cost_usd"] if c_info["est_output_cost_usd"] is not None else "",
            est_cost,
            cost.unpriced_calls,
            c_info["est_cost_per_call_usd"] if c_info["est_cost_per_call_usd"] is not None else "",
        ]
    if view == "timing":
        t_info = timing.to_dict()
        return [
            est_cost,
            t_info["model_seconds"],
            t_info["tool_seconds"],
            t_info["user_wait_seconds"],
            t_info["active_seconds"],
            t_info["timed_calls"],
            t_info["output_tokens_per_sec"] if t_info["output_tokens_per_sec"] is not None else "",
            t_info["avg_model_seconds"] if t_info["avg_model_seconds"] is not None else "",
            t_info["p50_model_seconds"] if t_info["p50_model_seconds"] is not None else "",
            t_info["p90_model_seconds"] if t_info["p90_model_seconds"] is not None else "",
        ]
    if view == "speed":
        t_info = timing.to_dict()
        tok_info = totals.to_dict()
        return [
            est_cost,
            t_info["timed_calls"],
            t_info["avg_model_seconds"] if t_info["avg_model_seconds"] is not None else "",
            t_info["p50_model_seconds"] if t_info["p50_model_seconds"] is not None else "",
            t_info["p90_model_seconds"] if t_info["p90_model_seconds"] is not None else "",
            tok_info["avg_output_per_call"] if tok_info["avg_output_per_call"] is not None else "",
            c_info["est_cost_per_call_usd"] if c_info["est_cost_per_call_usd"] is not None else "",
            t_info["output_tokens_per_sec"] if t_info["output_tokens_per_sec"] is not None else "",
        ]
    return [est_cost]


def _resolve_filter(
    config: AppConfig,
    *,
    days: int | None,
    since: str | None,
    until: str | None,
    project: str | None,
    model: str | None,
    tz_name: str | None,
    speed_include: Sequence[SpeedInclude] | None = None,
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

    inc_heavy, inc_short = _parse_speed_include(speed_include)
    return QueryFilter(
        tz=tz,
        since=since_date,
        until=until_date,
        project=project,
        model=model,
        include_heavy_media_speed=inc_heavy,
        include_short_calls_speed=inc_short,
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


@app.command(rich_help_panel=_PANEL_REPORTS)
def summary(
    *,
    days: DaysOpt = None,
    since: SinceOpt = None,
    until: UntilOpt = None,
    project: ProjectOpt = None,
    model: ModelOpt = None,
    tz: TzOpt = None,
    db: DbOpt = None,
    do_sync: SyncOpt = False,
    exact: ExactOpt = False,
    view: ViewOpt = "tokens",
    speed_include: SpeedIncludeOpt = None,
    fmt: TableJsonFormatOpt = "table",
) -> None:
    """Show overall token usage totals with top models and projects."""

    def _exec() -> None:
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
            speed_include=speed_include,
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
                view=view,
            )

    _run_guarded(_exec)


@app.command(rich_help_panel=_PANEL_REPORTS)
def days(
    *,
    last_days: Annotated[
        int | None,
        typer.Option(
            "--days",
            "-d",
            help="Show the last N local calendar days (default: 14 unless --all/--since).",
            rich_help_panel=_OPT_FILTERS,
        ),
    ] = None,
    show_all: Annotated[
        bool,
        typer.Option("--all", "-a", help="Show all recorded days.", rich_help_panel=_OPT_FILTERS),
    ] = False,
    since: SinceOpt = None,
    until: UntilOpt = None,
    project: ProjectOpt = None,
    model: ModelOpt = None,
    by_model: Annotated[
        bool,
        typer.Option("--by-model", help="Break down each day by model.", rich_help_panel=_OPT_FILTERS),
    ] = False,
    tz: TzOpt = None,
    db: DbOpt = None,
    do_sync: SyncOpt = False,
    exact: ExactOpt = False,
    view: ViewOpt = "tokens",
    speed_include: SpeedIncludeOpt = None,
    fmt: ReportFormatOpt = "table",
) -> None:
    """Show token usage grouped by local calendar day."""

    def _exec() -> None:
        if show_all and (last_days is not None or since is not None):
            raise ValidationError("Use --all without --days or --since.")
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
            speed_include=speed_include,
        )
        conn = _open_for_query(cfg, do_sync=do_sync)
        try:
            rows = query_by_day(conn, flt, by_model=by_model, pricing=pricing)
            pooled_pct = (
                query_overall_timing_percentiles(conn, flt) if (fmt == "table" and view == "speed" and rows) else None
            )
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
                [
                    "calls",
                    "uncached_input",
                    "cache_read",
                    "total_input",
                    "cache_hit_pct",
                    "output",
                    "total_tokens",
                    *_csv_view_headers(view),
                ],
            )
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
                    *_csv_view_cells(r.totals, r.cost, r.timing, view=view),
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
                view=view,
                pooled_percentiles=pooled_pct,
            )

    _run_guarded(_exec)


@app.command(rich_help_panel=_PANEL_REPORTS)
def models(
    *,
    last_days: DaysOpt = None,
    since: SinceOpt = None,
    until: UntilOpt = None,
    project: ProjectOpt = None,
    model: ModelOpt = None,
    tz: TzOpt = None,
    db: DbOpt = None,
    do_sync: SyncOpt = False,
    exact: ExactOpt = False,
    view: ViewOpt = "tokens",
    speed_include: SpeedIncludeOpt = None,
    fmt: ReportFormatOpt = "table",
) -> None:
    """Show token usage grouped by model."""

    def _exec() -> None:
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
            speed_include=speed_include,
        )
        conn = _open_for_query(cfg, do_sync=do_sync)
        try:
            rows = query_by_model(conn, flt, pricing=pricing)
            pooled_pct = (
                query_overall_timing_percentiles(conn, flt) if (fmt == "table" and view == "speed" and rows) else None
            )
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
                    *_csv_view_headers(view),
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
                        *_csv_view_cells(r.totals, r.cost, r.timing, view=view),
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
                view=view,
                pooled_percentiles=pooled_pct,
            )

    _run_guarded(_exec)


@app.command(rich_help_panel=_PANEL_REPORTS)
def projects(
    *,
    last_days: DaysOpt = None,
    since: SinceOpt = None,
    until: UntilOpt = None,
    project: ProjectOpt = None,
    model: ModelOpt = None,
    tz: TzOpt = None,
    db: DbOpt = None,
    do_sync: SyncOpt = False,
    exact: ExactOpt = False,
    view: ViewOpt = "tokens",
    speed_include: SpeedIncludeOpt = None,
    fmt: ReportFormatOpt = "table",
) -> None:
    """Show token usage grouped by Antigravity project."""

    def _exec() -> None:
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
            speed_include=speed_include,
        )
        conn = _open_for_query(cfg, do_sync=do_sync)
        try:
            rows = query_by_project(conn, flt, pricing=pricing)
            pooled_pct = (
                query_overall_timing_percentiles(conn, flt) if (fmt == "table" and view == "speed" and rows) else None
            )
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
                    *_csv_view_headers(view),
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
                        *_csv_view_cells(r.totals, r.cost, r.timing, view=view),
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
                view=view,
                pooled_percentiles=pooled_pct,
            )

    _run_guarded(_exec)


@app.command(rich_help_panel=_PANEL_REPORTS)
def conversations(
    *,
    last_days: DaysOpt = None,
    since: SinceOpt = None,
    until: UntilOpt = None,
    project: ProjectOpt = None,
    model: ModelOpt = None,
    limit: Annotated[
        int,
        typer.Option("--limit", "-n", help="Max conversations to show (0 for all).", rich_help_panel=_OPT_FILTERS),
    ] = 25,
    sort_by: Annotated[
        SortOrder,
        typer.Option(
            "--sort",
            "-s",
            help="Sort order: total, recent, output, uncached, or time.",
            rich_help_panel=_OPT_FILTERS,
        ),
    ] = "total",
    rollup: Annotated[
        bool,
        typer.Option(
            "--rollup/--no-rollup",
            help="Roll subagent tokens into their parent root conversation.",
            rich_help_panel=_OPT_FILTERS,
        ),
    ] = True,
    tz: TzOpt = None,
    db: DbOpt = None,
    do_sync: SyncOpt = False,
    exact: ExactOpt = False,
    view: ViewOpt = "tokens",
    speed_include: SpeedIncludeOpt = None,
    fmt: ReportFormatOpt = "table",
) -> None:
    """Show token usage per conversation (with optional subagent roll-up)."""

    def _exec() -> None:
        if limit < 0:
            raise ValidationError("--limit must be 0 or a positive integer.")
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
            speed_include=speed_include,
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
                    *_csv_view_headers(view),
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
                        *_csv_view_cells(r.totals, r.cost, r.timing, view=view),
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
                view=view,
            )

    _run_guarded(_exec)


@app.command(rich_help_panel=_PANEL_REPORTS)
def show(
    conversation_id: Annotated[str, typer.Argument(help="Full conversation UUID or unambiguous prefix.")],
    *,
    rollup: Annotated[
        bool,
        typer.Option(
            "--rollup/--no-rollup",
            help="Include subagent tokens in the breakdown.",
            rich_help_panel=_OPT_FILTERS,
        ),
    ] = True,
    tz: TzOpt = None,
    db: DbOpt = None,
    do_sync: SyncOpt = False,
    exact: ExactOpt = False,
    view: ViewOpt = "tokens",
    speed_include: SpeedIncludeOpt = None,
    fmt: TableJsonFormatOpt = "table",
) -> None:
    """Inspect model, daily, and subagent token breakdown for one conversation."""

    def _exec() -> None:
        cfg = load_config(db_override=db, tz_override=tz)
        pricing = load_pricing_catalog(cfg.pricing_path)
        tz_info = resolve_timezone(tz or cfg.timezone_name)
        inc_heavy, inc_short = _parse_speed_include(speed_include)
        conn = _open_for_query(cfg, do_sync=do_sync)
        try:
            detail = query_conversation_detail(
                conn,
                conversation_id,
                tz=tz_info,
                rollup_subagents=rollup,
                pricing=pricing,
                include_heavy_media_speed=inc_heavy,
                include_short_calls_speed=inc_short,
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
                view=view,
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


def _quota_refresh_to_dict(q_res: QuotaRefreshResult) -> dict[str, object]:
    return {
        "ok": q_res.ok,
        "sampled_at": q_res.sampled_at,
        "buckets_seen": q_res.buckets_seen,
        "cycles_touched": q_res.cycles_touched,
        "snapshots_inserted": q_res.snapshots_inserted,
        "warning": q_res.warning,
    }


@snapshot_app.command("export")
def snapshot_export(
    *,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write snapshot directly to a local file."),
    ] = None,
    target: Annotated[
        str | None,
        typer.Option("--target", help="Override sync target (local directory or s3://bucket/prefix)."),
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
    db: DbOpt = None,
    fmt: ActionFormatOpt = "text",
) -> None:
    """Export local token & quota history to a `.json.gz` (or encrypted `.enc`) snapshot."""

    def _exec() -> None:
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


@snapshot_app.command("merge")
def snapshot_merge(
    sources: Annotated[
        list[Path] | None,
        typer.Argument(help="Local snapshot file(s) or directory(s) to merge (omit to pull from sync target)."),
    ] = None,
    *,
    target: Annotated[
        str | None,
        typer.Option("--target", help="Override sync target (local directory or s3://bucket/prefix)."),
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
    db: DbOpt = None,
    fmt: ActionFormatOpt = "text",
) -> None:
    """Idempotently merge one or more device snapshots into local SQLite storage."""

    def _exec() -> None:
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


def _run_remote_sync(
    cfg: AppConfig,
    sync_cfg: SyncConfig,
    remote_store: SnapshotStore,
    *,
    encrypt: bool | None,
    emit_text: bool,
) -> tuple[MergeReport | None, ExportReport | None]:
    merge_rep: MergeReport | None = None
    export_rep: ExportReport | None = None
    if sync_cfg.mode.allows_import:
        merge_rep = merge_snapshots(cfg, sync_cfg, store=remote_store)
        if emit_text:
            _print_merge_summary(_stderr_console, merge_rep)
    elif emit_text:
        _stderr_console.print(f"[dim]Skipped remote merge (sync mode: {sync_cfg.mode.value}).[/dim]")
    if sync_cfg.mode.allows_export:
        export_rep = export_snapshot(cfg, sync_cfg, encrypt=encrypt, store=remote_store)
        if emit_text:
            _print_export_summary(_stderr_console, export_rep)
    elif emit_text:
        _stderr_console.print(f"[dim]Skipped remote export (sync mode: {sync_cfg.mode.value}).[/dim]")
    return (merge_rep, export_rep)


@app.command(rich_help_panel=_PANEL_SYNC)
def sync(
    *,
    force: Annotated[bool, typer.Option("--force", help="Re-parse all transcripts even if unchanged.")] = False,
    use_api: Annotated[
        bool,
        typer.Option("--api/--no-api", help="Enrich conversations via ConversationService metadata lookup."),
    ] = True,
    with_quota: Annotated[
        bool,
        typer.Option("--quota/--no-quota", help="Refresh live quota buckets after local transcript sync."),
    ] = True,
    remote: Annotated[
        bool,
        typer.Option(
            "--remote",
            help="Opt-in: after local sync, run remote snapshot merge/export according to sync mode.",
            rich_help_panel=_OPT_REMOTE,
        ),
    ] = False,
    target: Annotated[
        str | None,
        typer.Option("--target", help="Override remote sync target (requires --remote).", rich_help_panel=_OPT_REMOTE),
    ] = None,
    device: Annotated[
        str | None,
        typer.Option(
            "--device", help="Override device ID for remote sync (requires --remote).", rich_help_panel=_OPT_REMOTE
        ),
    ] = None,
    redact_titles: Annotated[
        bool | None,
        typer.Option(
            "--redact-titles/--no-redact-titles",
            help="Strip conversation titles on export (requires --remote).",
            rich_help_panel=_OPT_REMOTE,
        ),
    ] = None,
    encrypt: Annotated[
        bool | None,
        typer.Option(
            "--encrypt/--no-encrypt",
            help="Control remote snapshot encryption (requires --remote).",
            rich_help_panel=_OPT_REMOTE,
        ),
    ] = None,
    sync_config: Annotated[
        Path | None,
        typer.Option("--sync-config", help="Override sync.json path (requires --remote).", rich_help_panel=_OPT_REMOTE),
    ] = None,
    quiet: Annotated[
        bool,
        typer.Option("--quiet", "-q", help="Suppress human-readable sync summary.", rich_help_panel=_OPT_OUTPUT),
    ] = False,
    fmt: ActionFormatOpt = "text",
    db: DbOpt = None,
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

        emit_text = fmt == "text" and not quiet
        report = sync_all(cfg, force=force, use_api=use_api)
        if emit_text:
            _stderr_console.print(
                f"[green]Synced[/green] {report.transcripts_parsed}/{report.transcripts_found} transcripts "
                f"({report.transcripts_skipped} unchanged) → "
                f"[bold]+{report.invocations_inserted:,}[/bold] new, "
                f"{report.invocations_updated:,} updated invocations "
                f"(API metadata: {report.api_enriched}, bad lines: {report.bad_lines}) "
                f"in [dim]{escape(str(cfg.db_path))}[/dim]",
            )

        q_res: QuotaRefreshResult | None = None
        if with_quota:
            q_res = refresh_quota(cfg)
            if emit_text:
                if q_res.ok:
                    _stderr_console.print(
                        f"[green]Quota updated[/green]: {q_res.buckets_seen} buckets "
                        f"({q_res.snapshots_inserted} new snapshot(s))",
                    )
                else:
                    _stderr_console.print(
                        f"[yellow]Warning:[/yellow] Quota refresh skipped: {escape(q_res.warning or '')}",
                    )

        merge_rep: MergeReport | None = None
        export_rep: ExportReport | None = None
        if remote and sync_cfg is not None and remote_store is not None:
            merge_rep, export_rep = _run_remote_sync(
                cfg,
                sync_cfg,
                remote_store,
                encrypt=encrypt,
                emit_text=emit_text,
            )

        if fmt == "json":
            write_json(
                {
                    "db_path": str(cfg.db_path),
                    "sync": {
                        "transcripts_found": report.transcripts_found,
                        "transcripts_parsed": report.transcripts_parsed,
                        "transcripts_skipped": report.transcripts_skipped,
                        "invocations_inserted": report.invocations_inserted,
                        "invocations_updated": report.invocations_updated,
                        "api_enriched": report.api_enriched,
                        "bad_lines": report.bad_lines,
                    },
                    "quota": _quota_refresh_to_dict(q_res) if q_res is not None else None,
                    "remote_mode": sync_cfg.mode.value if sync_cfg is not None else None,
                    "remote_merge": merge_rep.to_dict() if merge_rep is not None else None,
                    "remote_export": export_rep.to_dict() if export_rep is not None else None,
                },
            )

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


@app.command(rich_help_panel=_PANEL_REPORTS)
def quota(
    *,
    refresh: Annotated[
        bool | None,
        typer.Option(
            "--refresh/--no-refresh",
            "-r",
            help="Poll `agy usage --json` first (default: auto-refresh only when no quota data is cached).",
            rich_help_panel=_OPT_DATABASE,
        ),
    ] = None,
    group: Annotated[
        QuotaGroupFilter,
        typer.Option(
            "--group", "-g", help="Filter cycles by model group: all, gemini, or 3p.", rich_help_panel=_OPT_FILTERS
        ),
    ] = "all",
    window: Annotated[
        QuotaWindowFilter,
        typer.Option("--window", "-w", help="Cycle window type: weekly, 5h, or all.", rich_help_panel=_OPT_FILTERS),
    ] = "weekly",
    limit: Annotated[
        int,
        typer.Option("--limit", "-n", help="Max cycles to show (0 for all).", rich_help_panel=_OPT_FILTERS),
    ] = 20,
    tz: TzOpt = None,
    db: DbOpt = None,
    exact: ExactOpt = False,
    detail: Annotated[
        bool,
        typer.Option(
            "--detail",
            help="Expand tokens into uncached/cached/output/total and show implied 100% capacity.",
            rich_help_panel=_OPT_OUTPUT,
        ),
    ] = False,
    fmt: ReportFormatOpt = "table",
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
                    "reset_early",
                    "time_left_seconds",
                    "remaining_pct",
                    "calls",
                    *(["uncached_input", "cache_read", "output"] if detail else []),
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
                        int(c.reset_early),
                        c.time_left_seconds if c.time_left_seconds is not None else "",
                        round(c.last_remaining_fraction * 100.0, 2),
                        c.totals.calls,
                        *([c.totals.uncached_input, c.totals.cache_read, c.totals.output] if detail else []),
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
                detail=detail,
                window_label=window_label,
            )

    _run_guarded(_exec)


@app.command(rich_help_panel=_PANEL_CONFIG)
def info(
    tz: TzOpt = None,
    db: DbOpt = None,
    sync_config: Annotated[
        Path | None,
        typer.Option("--sync-config", help="Override sync.json path.", rich_help_panel=_OPT_DATABASE),
    ] = None,
    fmt: TableJsonFormatOpt = "table",
) -> None:
    """Show database path, record counts, and Stop hook configuration status."""

    def _exec() -> None:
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
                        "mode": sync_cfg.mode.value,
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
            render_info(
                _stdout_console,
                db_info,
                tz=tz_info,
                version=__version__,
                pricing=pricing,
                sync_config=sync_cfg,
            )

    _run_guarded(_exec)


def _run_pricing_show(
    *,
    show_all: bool,
    db: Path | None,
    pricing: Path | None = None,
    fmt: TableJsonFormat,
) -> None:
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
    db: DbOpt = None,
    pricing: Annotated[Path | None, typer.Option("--pricing", help="Override pricing.json path.")] = None,
    fmt: TableJsonFormatOpt = "table",
) -> None:
    """Show active API pricing rates and local DB model mappings."""
    _run_guarded(lambda: _run_pricing_show(show_all=show_all, db=db, pricing=pricing, fmt=fmt))


@pricing_app.command("update")
def pricing_update(
    source: Annotated[
        PricingSource,
        typer.Option("--source", help="Pricing feed to fetch: openrouter or litellm."),
    ] = "openrouter",
    pricing: Annotated[Path | None, typer.Option("--pricing", help="Override pricing.json path.")] = None,
    timeout: Annotated[float, typer.Option("--timeout", help="HTTP timeout in seconds.")] = 15.0,
    fmt: ActionFormatOpt = "text",
) -> None:
    """Fetch current API pricing rates on demand and save them locally (preserving overrides)."""

    def _exec() -> None:
        cfg = load_config(pricing_override=pricing)
        target = resolve_pricing_path(cfg)
        report = update_pricing_cache(target, source=source, timeout_seconds=timeout)
        if fmt == "json":
            write_json(
                {
                    "source": report.source,
                    "pricing_path": str(report.pricing_path),
                    "fetched_at": report.fetched_at,
                    "rates_fetched": report.rates_fetched,
                    "rates_changed": report.rates_changed,
                    "overrides_preserved": report.overrides_preserved,
                },
            )
        else:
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
        typer.Option("--source", help="Path to the agy-tokens repo directory (defaults to editable checkout)."),
    ] = None,
    target: Annotated[
        Path | None,
        typer.Option("--target", help="Override install directory (default: ~/.gemini/config/plugins/agy-tokens)."),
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
        typer.Option("--target", help="Override installed plugin directory."),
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


@app.command(hidden=True)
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
