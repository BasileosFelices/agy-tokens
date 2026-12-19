"""MCP App stdio server exposing Antigravity token usage dashboards with zero LLM cost."""

import os
import sqlite3
from datetime import timedelta
from pathlib import Path
from typing import Literal

from mcp import types
from mcp.server.mcpserver import MCPServer

from agy_tokens import __version__
from agy_tokens.config import AppConfig, load_config, resolve_pricing_path
from agy_tokens.db import open_db
from agy_tokens.exceptions import DomainError
from agy_tokens.pricing import PricingCatalog, PricingUpdateReport, load_pricing_catalog, update_pricing_cache
from agy_tokens.queries import (
    QueryFilter,
    SortOrder,
    query_by_conversation,
    query_by_day,
    query_by_model,
    query_by_project,
    query_conversation_detail,
    query_summary,
)
from agy_tokens.sync import SyncReport, sync_all
from agy_tokens.time_utils import local_today, resolve_timezone, utc_now_iso

APP_URI = "ui://agy-tokens/dashboard.html"
_DEFAULT_HTML_PATH = Path(__file__).parent / "ui" / "dashboard.html"
_DEFAULT_CONVERSATIONS_LIMIT = 60

_ENTRYPOINT_META: dict[str, object] = {
    "ui": {
        "resourceUri": APP_URI,
        "visibility": ["app"],
    },
    "com.google.antigravity/ui": {
        "entrypoints": [
            {"type": "aux_pane", "title": "Token Tracker"},
            {"type": "global", "title": "Token Tracker"},
        ],
    },
}

_APP_ONLY_META: dict[str, object] = {
    "ui": {
        "visibility": ["app"],
    },
}

mcp = MCPServer("agy-tokens")


def _load_ui_html() -> str:
    override = os.environ.get("AGY_TOKENS_APP_HTML", "").strip()
    target = Path(override).expanduser() if override else _DEFAULT_HTML_PATH
    if not target.is_file():
        return (
            "<!doctype html><html><body style='font-family:system-ui;padding:16px'>"
            "<h3>agy-tokens UI bundle missing</h3>"
            f"<p>Expected bundled HTML at <code>{target}</code>. "
            "Run <code>npm run build</code> inside <code>ui/</code>.</p>"
            "</body></html>"
        )
    return target.read_text(encoding="utf-8")


def _build_spotlight(
    conn: sqlite3.Connection,
    *,
    flt: QueryFilter,
    pricing: PricingCatalog,
) -> dict[str, object] | None:
    """Return the most recently active root conversation and its project rollup."""
    unfiltered = QueryFilter(tz=flt.tz)
    recent = query_by_conversation(conn, unfiltered, rollup_subagents=True, limit=1, sort_by="recent", pricing=pricing)
    if not recent:
        return None
    latest = recent[0]
    project_rows = query_by_project(conn, QueryFilter(tz=flt.tz, project=latest.project_name), pricing=pricing)
    matched_project = next((p for p in project_rows if p.project_name == latest.project_name), None)

    return {
        "conversation": {
            "conversation_id": latest.conversation_id,
            "title": latest.title,
            "project_name": latest.project_name,
            "subagent_count": latest.subagent_count,
            "last_seen_at": latest.last_seen_at,
            **latest.totals.to_dict(),
            **latest.cost.to_dict(),
        },
        "project": (
            {
                "project_id": matched_project.project_id,
                "project_name": matched_project.project_name,
                "root_conversations": matched_project.root_conversations,
                "subagents": matched_project.subagents,
                **matched_project.totals.to_dict(),
                **matched_project.cost.to_dict(),
            }
            if matched_project is not None
            else None
        ),
    }


def _list_filter_choices(conn: sqlite3.Connection) -> tuple[list[str], list[str]]:
    project_names = [
        str(row["project_name"])
        for row in conn.execute(
            """
            SELECT DISTINCT COALESCE(p.name, c.project_name, '(unknown)') AS project_name
            FROM conversations c
            LEFT JOIN projects p ON p.project_id = c.project_id
            ORDER BY LOWER(project_name)
            """,
        )
        if row["project_name"]
    ]
    model_names = [
        str(row["model"])
        for row in conn.execute("SELECT DISTINCT model FROM invocations ORDER BY LOWER(model)")
        if row["model"]
    ]
    return project_names, model_names


def _sync_report_dict(report: SyncReport | None) -> dict[str, int] | None:
    if report is None:
        return None
    return {
        "transcripts_found": report.transcripts_found,
        "transcripts_parsed": report.transcripts_parsed,
        "transcripts_skipped": report.transcripts_skipped,
        "invocations_inserted": report.invocations_inserted,
        "invocations_updated": report.invocations_updated,
    }


def _pricing_update_dict(report: PricingUpdateReport | None) -> dict[str, object] | None:
    if report is None:
        return None
    return {
        "source": report.source,
        "fetched_at": report.fetched_at,
        "rates_fetched": report.rates_fetched,
        "rates_changed": report.rates_changed,
        "overrides_preserved": report.overrides_preserved,
    }


def build_dashboard_payload(
    config: AppConfig,
    *,
    days: int | None = 14,
    project: str | None = None,
    model: str | None = None,
    rollup: bool = True,
    sort_by: SortOrder = "recent",
    sync_first: bool = True,
    refresh_pricing: bool = False,
) -> tuple[str, dict[str, object]]:
    """Query SQLite and assemble structured payload + plain-text fallback for the dashboard."""
    sync_report: SyncReport | None = None
    if sync_first or not config.db_path.is_file():
        sync_report = sync_all(config, force=False, use_api=True)

    pricing_update: PricingUpdateReport | None = None
    if refresh_pricing:
        pricing_update = update_pricing_cache(resolve_pricing_path(config), source="openrouter")
    pricing = load_pricing_catalog(config.pricing_path)

    tz = resolve_timezone(config.timezone_name)
    since_date = None
    if days is not None and days > 0:
        since_date = local_today(tz) - timedelta(days=days - 1)

    flt = QueryFilter(
        tz=tz,
        since=since_date,
        project=project.strip() if project and project.strip() else None,
        model=model.strip() if model and model.strip() else None,
    )

    conn = open_db(config.db_path, readonly=True)
    try:
        summary = query_summary(conn, flt, top_n=8, pricing=pricing)
        day_rows = query_by_day(conn, flt, by_model=False, pricing=pricing)
        model_rows = query_by_model(conn, flt, pricing=pricing)
        project_rows = query_by_project(conn, flt, pricing=pricing)
        conv_rows = query_by_conversation(
            conn,
            flt,
            rollup_subagents=rollup,
            limit=_DEFAULT_CONVERSATIONS_LIMIT,
            sort_by=sort_by,
            pricing=pricing,
        )
        spotlight = _build_spotlight(conn, flt=flt, pricing=pricing)
        available_projects, available_models = _list_filter_choices(conn)
    finally:
        conn.close()

    t = summary.totals
    cost_suffix = f", ~${summary.cost.total_usd:.2f} est. API" if summary.cost.has_priced else ""
    plain_text = (
        f"Antigravity Token Tracker ({days}d)" if days and days > 0 else "Antigravity Token Tracker (all time)"
    ) + (
        f": {t.total_tokens:,} total tokens "
        f"({t.uncached_input:,} uncached in, {t.cache_read:,} cached [{t.cache_hit_pct:.1f}%], "
        f"{t.output:,} out across {t.calls:,} calls{cost_suffix})."
    )

    payload: dict[str, object] = {
        "version": __version__,
        "view": "dashboard",
        "generated_at": utc_now_iso(),
        "db_path": str(config.db_path),
        "filters": {
            "days": days if days and days > 0 else 0,
            "project": flt.project or "",
            "model": flt.model or "",
            "rollup": rollup,
            "sort_by": sort_by,
        },
        "sync": _sync_report_dict(sync_report),
        "pricing": pricing.metadata_dict(),
        "pricing_updated": _pricing_update_dict(pricing_update),
        "spotlight": spotlight,
        "summary": {
            "totals": {**t.to_dict(), **summary.cost.to_dict()},
            "root_conversations": summary.root_conversations,
            "subagents": summary.subagents,
            "distinct_models": summary.distinct_models,
            "distinct_projects": summary.distinct_projects,
            "earliest_at": summary.earliest_at,
            "latest_at": summary.latest_at,
        },
        "days": [{"date": r.day, "weekday": r.weekday, **r.totals.to_dict(), **r.cost.to_dict()} for r in day_rows],
        "models": [
            {
                "model": r.model,
                **r.totals.to_dict(),
                **r.cost.to_dict(),
                "rate": r.matched_rate.to_dict() if r.matched_rate is not None else None,
            }
            for r in model_rows
        ],
        "projects": [
            {
                "project_id": r.project_id,
                "project_name": r.project_name,
                "root_conversations": r.root_conversations,
                "subagents": r.subagents,
                **r.totals.to_dict(),
                **r.cost.to_dict(),
            }
            for r in project_rows
        ],
        "conversations": [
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
            for r in conv_rows
        ],
        "available_projects": available_projects,
        "available_models": available_models,
    }
    return plain_text, payload


def build_conversation_payload(
    config: AppConfig,
    *,
    conversation_id: str,
    rollup: bool = True,
) -> tuple[str, dict[str, object]]:
    """Query detailed per-model, daily, and subagent breakdown for one conversation."""
    pricing = load_pricing_catalog(config.pricing_path)
    tz = resolve_timezone(config.timezone_name)
    conn = open_db(config.db_path, readonly=True)
    try:
        detail = query_conversation_detail(
            conn,
            conversation_id,
            tz=tz,
            rollup_subagents=rollup,
            pricing=pricing,
        )
    finally:
        conn.close()

    t = detail.totals
    plain_text = (
        f"Conversation {detail.conversation_id[:8]} ({detail.title}): "
        f"{t.total_tokens:,} total tokens ({t.uncached_input:,} uncached, "
        f"{t.cache_read:,} cached [{t.cache_hit_pct:.1f}%], {t.output:,} out)."
    )
    payload: dict[str, object] = {
        "view": "conversation",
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
        "totals": {**t.to_dict(), **detail.cost.to_dict()},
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
            {"date": d.day, "weekday": d.weekday, **d.totals.to_dict(), **d.cost.to_dict()} for d in detail.by_day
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
    }
    return plain_text, payload


@mcp.resource(
    APP_URI,
    name="Antigravity Token Tracker UI",
    mime_type="text/html;profile=mcp-app",
    meta={"ui": {"prefersBorder": False}},
)
def dashboard_html() -> str:
    """Serve the self-contained MCP App HTML dashboard."""
    return _load_ui_html()


@mcp.tool(
    name="open_token_tracker",
    title="Token Tracker",
    description="Open the interactive Antigravity Token Tracker dashboard (zero-token UI view).",
    meta=_ENTRYPOINT_META,
)
def open_token_tracker(
    days: int = 14,
    project: str | None = None,
    model: str | None = None,
    rollup: bool = True,
) -> types.CallToolResult:
    """Entrypoint tool launched by Antigravity sidebar/side-pane menus (receives `{}`)."""
    cfg = load_config()
    try:
        text, payload = build_dashboard_payload(
            cfg,
            days=days,
            project=project,
            model=model,
            rollup=rollup,
            sort_by="recent",
            sync_first=True,
        )
    except DomainError as exc:
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=f"Error: {exc.detail}")],
            is_error=True,
        )
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=text)],
        structured_content=payload,
    )


@mcp.tool(
    name="query_usage",
    title="Query Token Usage",
    description="Query filtered token usage aggregates or a single conversation breakdown from SQLite.",
    meta=_APP_ONLY_META,
)
def query_usage(
    *,
    view: Literal["dashboard", "conversation"] = "dashboard",
    days: int = 14,
    project: str | None = None,
    model: str | None = None,
    rollup: bool = True,
    sort_by: SortOrder = "recent",
    conversation_id: str | None = None,
    sync_first: bool = False,
    refresh_pricing: bool = False,
) -> types.CallToolResult:
    """App-only data endpoint called by the UI iframe for live filtering, drill-down, sync, and pricing refresh."""
    cfg = load_config()
    try:
        if view == "conversation":
            if not conversation_id:
                return types.CallToolResult(
                    content=[types.TextContent(type="text", text="Error: conversation_id is required.")],
                    is_error=True,
                )
            text, payload = build_conversation_payload(cfg, conversation_id=conversation_id, rollup=rollup)
        else:
            text, payload = build_dashboard_payload(
                cfg,
                days=days,
                project=project,
                model=model,
                rollup=rollup,
                sort_by=sort_by,
                sync_first=sync_first,
                refresh_pricing=refresh_pricing,
            )
    except DomainError as exc:
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=f"Error: {exc.detail}")],
            is_error=True,
        )
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=text)],
        structured_content=payload,
    )


def main() -> None:
    """Run the agy-tokens MCP stdio server."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
