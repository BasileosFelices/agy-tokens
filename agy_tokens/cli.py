"""Typer CLI for querying and syncing Antigravity token usage."""

import sqlite3
import sys
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from agy_tokens import __version__
from agy_tokens.config import AppConfig, load_config, resolve_pricing_path
from agy_tokens.db import open_db
from agy_tokens.exceptions import DomainError, ValidationError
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
    SortOrder,
    query_by_conversation,
    query_by_day,
    query_by_model,
    query_by_project,
    query_conversation_detail,
    query_db_info,
    query_summary,
)
from agy_tokens.render import (
    OutputFormat,
    render_conversation_detail,
    render_conversations,
    render_days,
    render_info,
    render_models,
    render_pricing_table,
    render_projects,
    render_summary,
    write_csv,
    write_json,
)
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
app.add_typer(pricing_app, name="pricing")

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
        ]
    return [info["est_cost_usd"] if info["est_cost_usd"] is not None else ""]


def _resolve_filter(
    config: AppConfig,
    *,
    days: int | None,
    since: str | None,
    until: str | None,
    project: str | None,
    model: str | None,
    tz_name: str | None,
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

    return QueryFilter(tz=tz, since=since_date, until=until_date, project=project, model=model)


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
        _stderr_console.print(f"[red]Error:[/red] {exc.detail}")
        raise typer.Exit(code=1) from None
    except sqlite3.Error as exc:
        _stderr_console.print(f"[red]Database error:[/red] {exc}")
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
        parts.append(f"project~{flt.project}")
    if flt.model:
        parts.append(f"model~{flt.model}")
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
    fmt: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format: table or json.")] = "table",
) -> None:
    """Show overall token usage totals with top models and projects."""

    def _exec() -> None:
        if fmt == "csv":
            raise ValidationError("`summary` supports `--format table` or `--format json`.")
        cfg = load_config(db_override=db, tz_override=tz)
        pricing = load_pricing_catalog(cfg.pricing_path)
        flt = _resolve_filter(cfg, days=days, since=since, until=until, project=project, model=model, tz_name=tz)
        conn = _open_for_query(cfg, do_sync=do_sync)
        try:
            data = query_summary(conn, flt, pricing=pricing)
        finally:
            conn.close()

        if fmt == "json":
            write_json(
                {
                    "totals": {**data.totals.to_dict(), **data.cost.to_dict()},
                    "root_conversations": data.root_conversations,
                    "subagents": data.subagents,
                    "distinct_models": data.distinct_models,
                    "distinct_projects": data.distinct_projects,
                    "earliest_at": data.earliest_at,
                    "latest_at": data.latest_at,
                    "top_models": [
                        {"model": m.model, **m.totals.to_dict(), **m.cost.to_dict()} for m in data.top_models
                    ],
                    "top_projects": [
                        {
                            "project_id": p.project_id,
                            "project_name": p.project_name,
                            "root_conversations": p.root_conversations,
                            "subagents": p.subagents,
                            **p.totals.to_dict(),
                            **p.cost.to_dict(),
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
    fmt: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format: table, json, or csv.")] = "table",
) -> None:
    """Show token usage grouped by local calendar day."""

    def _exec() -> None:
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
        )
        conn = _open_for_query(cfg, do_sync=do_sync)
        try:
            rows = query_by_day(conn, flt, by_model=by_model, pricing=pricing)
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
    fmt: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format: table, json, or csv.")] = "table",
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
        )
        conn = _open_for_query(cfg, do_sync=do_sync)
        try:
            rows = query_by_model(conn, flt, pricing=pricing)
        finally:
            conn.close()

        if fmt == "json":
            write_json(
                [
                    {
                        "model": r.model,
                        **r.totals.to_dict(),
                        **r.cost.to_dict(),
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
    fmt: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format: table, json, or csv.")] = "table",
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
        )
        conn = _open_for_query(cfg, do_sync=do_sync)
        try:
            rows = query_by_project(conn, flt, pricing=pricing)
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
        typer.Option("--sort", "-s", help="Sort order: total, recent, output, or uncached."),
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
    fmt: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format: table, json, or csv.")] = "table",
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
    fmt: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format: table or json.")] = "table",
) -> None:
    """Inspect model, daily, and subagent token breakdown for one conversation."""

    def _exec() -> None:
        if fmt == "csv":
            raise ValidationError("`show` supports `--format table` or `--format json`.")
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
                    "totals": {**detail.totals.to_dict(), **detail.cost.to_dict()},
                    "by_model": [
                        {
                            "model": m.model,
                            **m.totals.to_dict(),
                            **m.cost.to_dict(),
                            "rate": m.matched_rate.to_dict() if m.matched_rate is not None else None,
                        }
                        for m in detail.by_model
                    ],
                    "by_day": [
                        {"date": d.day, "weekday": d.weekday, **d.totals.to_dict(), **d.cost.to_dict()}
                        for d in detail.by_day
                    ],
                    "subagents": [
                        {
                            "conversation_id": s.conversation_id,
                            "title": s.title,
                            "last_seen_at": s.last_seen_at,
                            **s.totals.to_dict(),
                            **s.cost.to_dict(),
                        }
                        for s in detail.subagents
                    ],
                },
            )
        else:
            render_conversation_detail(_stdout_console, detail, tz=tz_info, exact=exact, cost_detail=costs)

    _run_guarded(_exec)


@app.command()
def sync(
    force: Annotated[bool, typer.Option("--force", help="Re-parse all transcripts even if unchanged.")] = False,
    no_api: Annotated[bool, typer.Option("--no-api", help="Skip ConversationService metadata lookup.")] = False,
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="Suppress human-readable sync summary.")] = False,
    db: Annotated[Path | None, typer.Option("--db", help="Override SQLite database path.")] = None,
) -> None:
    """Scan local Antigravity transcript logs and upsert token usage into SQLite."""

    def _exec() -> None:
        cfg = load_config(db_override=db)
        report = sync_all(cfg, force=force, use_api=not no_api)
        if not quiet:
            _stderr_console.print(
                f"[green]Synced[/green] {report.transcripts_parsed}/{report.transcripts_found} transcripts "
                f"({report.transcripts_skipped} unchanged) → "
                f"[bold]+{report.invocations_inserted:,}[/bold] new, "
                f"{report.invocations_updated:,} updated invocations "
                f"(API metadata: {report.api_enriched}, bad lines: {report.bad_lines}) "
                f"in [dim]{cfg.db_path}[/dim]",
            )

    _run_guarded(_exec)


@app.command()
def info(
    tz: Annotated[str | None, typer.Option("--tz", help="IANA timezone for timestamps.")] = None,
    db: Annotated[Path | None, typer.Option("--db", help="Override SQLite database path.")] = None,
    fmt: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format: table or json.")] = "table",
) -> None:
    """Show database path, record counts, and Stop hook configuration status."""

    def _exec() -> None:
        if fmt == "csv":
            raise ValidationError("`info` supports `--format table` or `--format json`.")
        cfg = load_config(db_override=db, tz_override=tz)
        pricing = load_pricing_catalog(cfg.pricing_path)
        tz_info = resolve_timezone(tz or cfg.timezone_name)
        conn = open_db(cfg.db_path, readonly=True) if cfg.db_path.is_file() else None
        try:
            db_info = query_db_info(cfg.db_path, cfg.hooks_file, conn)
        finally:
            if conn is not None:
                conn.close()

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
                    "pricing": pricing.metadata_dict(),
                },
            )
        else:
            render_info(_stdout_console, db_info, tz=tz_info, pricing=pricing)

    _run_guarded(_exec)


def _run_pricing_show(
    *,
    show_all: bool,
    db: Path | None,
    fmt: OutputFormat,
) -> None:
    if fmt == "csv":
        raise ValidationError("`pricing show` supports `--format table` or `--format json`.")
    cfg = load_config(db_override=db)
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
    fmt: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format: table or json.")] = "table",
) -> None:
    """Show active API pricing rates and local DB model mappings."""
    _run_guarded(lambda: _run_pricing_show(show_all=show_all, db=db, fmt=fmt))


@pricing_app.command("update")
def pricing_update(
    source: Annotated[
        PricingSource,
        typer.Option("--source", "-s", help="Pricing feed to fetch: openrouter or litellm."),
    ] = "openrouter",
    timeout: Annotated[float, typer.Option("--timeout", help="HTTP timeout in seconds.")] = 15.0,
) -> None:
    """Fetch current API pricing rates on demand and save them locally (preserving overrides)."""

    def _exec() -> None:
        cfg = load_config()
        target = resolve_pricing_path(cfg)
        report = update_pricing_cache(target, source=source, timeout_seconds=timeout)
        _stderr_console.print(
            f"[green]Updated pricing[/green] from [bold]{report.source}[/bold]: "
            f"{report.rates_fetched} rates ({report.rates_changed} changed, "
            f"{report.overrides_preserved} override(s) preserved) → [dim]{report.pricing_path}[/dim]",
        )

    _run_guarded(_exec)


@app.command()
def hook() -> None:
    """Process an Antigravity Stop hook JSON payload from stdin (fail-open)."""
    from agy_tokens.hook import main as hook_main  # noqa: PLC0415

    hook_main()


def main() -> None:
    """CLI entrypoint with fast-path dispatch for `agy-tokens hook`."""
    if sys.argv[1:2] == ["hook"]:
        from agy_tokens.hook import main as hook_main  # noqa: PLC0415

        hook_main()
        return
    app()
