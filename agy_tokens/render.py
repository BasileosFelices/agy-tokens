"""Rich table renderers and JSON/CSV exporters for agy-tokens reports."""

import csv
import json
import sys
from collections.abc import Sequence
from datetime import tzinfo
from typing import Literal

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from agy_tokens.queries import (
    ConversationDetail,
    ConversationRow,
    DayRow,
    DbInfo,
    ModelRow,
    ProjectRow,
    SummaryData,
    TokenTotals,
    sum_totals,
)
from agy_tokens.time_utils import parse_utc_timestamp

OutputFormat = Literal["table", "json", "csv"]

_BILLION = 1_000_000_000
_MILLION = 1_000_000
_THOUSAND = 1_000
_CACHE_HIGH_PCT = 75.0
_CACHE_MID_PCT = 40.0
_BYTES_KB = 1024.0


def fmt_tokens(value: int, *, exact: bool = False) -> str:
    """Format a token count as compact K/M/B string (default) or exact comma-separated integer."""
    if exact:
        return f"{value:,}"
    abs_val = abs(value)
    if abs_val >= _BILLION:
        return f"{value / _BILLION:.2f}B"
    if abs_val >= _MILLION:
        return f"{value / _MILLION:.2f}M"
    if abs_val >= _THOUSAND:
        return f"{value / _THOUSAND:.1f}K"
    return str(value)


def fmt_cache_pct(pct: float) -> Text:
    """Render cache-hit percentage with semantic traffic-light coloring."""
    label = f"{pct:4.1f}%"
    if pct >= _CACHE_HIGH_PCT:
        return Text(label, style="green")
    if pct >= _CACHE_MID_PCT:
        return Text(label, style="yellow")
    return Text(label, style="red")


def fmt_local_ts(utc_iso: str | None, tz: tzinfo) -> str:
    """Format a UTC ISO timestamp in local timezone (`YYYY-MM-DD HH:MM`)."""
    if not utc_iso:
        return "—"
    try:
        return parse_utc_timestamp(utc_iso).astimezone(tz).strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return utc_iso


def fmt_bytes(num_bytes: int) -> str:
    """Format byte size into human-readable units."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < _BYTES_KB or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= _BYTES_KB
    return f"{num_bytes} B"


def _add_token_columns(table: Table, *, include_total_input: bool = True) -> None:
    table.add_column("Calls", justify="right", style="dim", no_wrap=True)
    table.add_column("Uncached", justify="right", style="cyan", no_wrap=True)
    table.add_column("Cached", justify="right", style="green", no_wrap=True)
    if include_total_input:
        table.add_column("Input", justify="right", no_wrap=True)
    table.add_column("Cache%", justify="right", no_wrap=True)
    table.add_column("Output", justify="right", style="magenta", no_wrap=True)
    table.add_column("Total", justify="right", style="bold", no_wrap=True)


def _token_cells(totals: TokenTotals, *, exact: bool, include_total_input: bool = True) -> list[str | Text]:
    cells: list[str | Text] = [
        f"{totals.calls:,}",
        fmt_tokens(totals.uncached_input, exact=exact),
        fmt_tokens(totals.cache_read, exact=exact),
    ]
    if include_total_input:
        cells.append(fmt_tokens(totals.total_input, exact=exact))
    cells.extend(
        [
            fmt_cache_pct(totals.cache_hit_pct),
            fmt_tokens(totals.output, exact=exact),
            fmt_tokens(totals.total_tokens, exact=exact),
        ],
    )
    return cells


def write_json(payload: object) -> None:
    """Emit formatted JSON to stdout."""
    sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def write_csv(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    """Emit RFC 4180 CSV to stdout."""
    writer = csv.writer(sys.stdout)
    writer.writerow(headers)
    for row in rows:
        writer.writerow(row)


def render_summary(
    console: Console,
    data: SummaryData,
    *,
    tz: tzinfo,
    title: str,
    exact: bool = False,
) -> None:
    """Render the high-level token overview dashboard."""
    t = data.totals
    if t.calls == 0:
        console.print("[yellow]No token usage records match the current filter.[/yellow]")
        return

    span = f"{fmt_local_ts(data.earliest_at, tz)} → {fmt_local_ts(data.latest_at, tz)}"

    overview = Table.grid(padding=(0, 2))
    overview.add_column(style="bold")
    overview.add_column(justify="right")
    overview.add_column(style="dim")
    overview.add_row("Total tokens", Text(fmt_tokens(t.total_tokens, exact=True), style="bold white"), span)
    overview.add_row(
        "Input (uncached)",
        Text(fmt_tokens(t.uncached_input, exact=True), style="cyan"),
        f"of {fmt_tokens(t.total_input, exact=True)} total input",
    )
    overview.add_row(
        "Input (cached)",
        Text(fmt_tokens(t.cache_read, exact=True), style="green"),
        Text.assemble("cache hit ", fmt_cache_pct(t.cache_hit_pct)),
    )
    overview.add_row("Output", Text(fmt_tokens(t.output, exact=True), style="magenta"), f"{t.calls:,} model calls")
    overview.add_row(
        "Scope",
        f"{data.root_conversations:,} convs (+{data.subagents:,} sub)",
        f"{data.distinct_projects} projects · {data.distinct_models} models",
    )
    console.print(Panel(overview, title=title, border_style="blue", expand=False))

    if data.top_models:
        render_models(
            console,
            list(data.top_models),
            title="Top Models",
            exact=exact,
            show_footer=False,
            grand_total_tokens=t.total_tokens,
        )
    if data.top_projects:
        render_projects(console, list(data.top_projects), title="Top Projects", exact=exact, show_footer=False)


def render_days(
    console: Console,
    rows: Sequence[DayRow],
    *,
    by_model: bool = False,
    title: str = "Token Usage by Day",
    exact: bool = False,
) -> None:
    """Render daily token usage table."""
    if not rows:
        console.print("[yellow]No daily usage records match the current filter.[/yellow]")
        return

    table = Table(title=title, box=box.SIMPLE_HEAVY, show_footer=True)
    table.add_column("Date", style="bold", no_wrap=True, footer="TOTAL")
    table.add_column("Day", style="dim", no_wrap=True, footer=f"{len({r.day for r in rows})}d")
    if by_model:
        table.add_column("Model", style="yellow", no_wrap=True)
    _add_token_columns(table)

    grand = sum_totals([r.totals for r in rows])
    footer_cells = _token_cells(grand, exact=exact)
    offset = 3 if by_model else 2
    for idx, val in enumerate(footer_cells):
        table.columns[offset + idx].footer = val

    for r in rows:
        lead: list[str | Text] = [r.day, r.weekday]
        if by_model:
            lead.append(r.model or "unknown")
        table.add_row(*lead, *_token_cells(r.totals, exact=exact))

    console.print(table)


def render_models(
    console: Console,
    rows: Sequence[ModelRow],
    *,
    title: str = "Token Usage by Model",
    exact: bool = False,
    show_footer: bool = True,
    grand_total_tokens: int | None = None,
) -> None:
    """Render model token breakdown table."""
    if not rows:
        console.print("[yellow]No model usage records match the current filter.[/yellow]")
        return

    grand = sum_totals([r.totals for r in rows])
    denom = grand_total_tokens if grand_total_tokens is not None else grand.total_tokens

    table = Table(title=title, box=box.SIMPLE_HEAVY, show_footer=show_footer)
    table.add_column("Model", style="yellow", no_wrap=True, footer="TOTAL")
    table.add_column("Share", justify="right", style="dim", no_wrap=True, footer="100.0%")
    _add_token_columns(table)

    if show_footer:
        for idx, val in enumerate(_token_cells(grand, exact=exact)):
            table.columns[2 + idx].footer = val

    for r in rows:
        share = (r.totals.total_tokens / denom * 100.0) if denom > 0 else 0.0
        table.add_row(r.model, f"{share:4.1f}%", *_token_cells(r.totals, exact=exact))

    console.print(table)


def render_projects(
    console: Console,
    rows: Sequence[ProjectRow],
    *,
    title: str = "Token Usage by Project",
    exact: bool = False,
    show_footer: bool = True,
) -> None:
    """Render project token breakdown table."""
    if not rows:
        console.print("[yellow]No project usage records match the current filter.[/yellow]")
        return

    grand = sum_totals([r.totals for r in rows])
    table = Table(title=title, box=box.SIMPLE_HEAVY, show_footer=show_footer)
    table.add_column("Project", style="bold blue", no_wrap=True, max_width=24, overflow="ellipsis", footer="TOTAL")
    table.add_column(
        "Convs",
        justify="right",
        style="dim",
        no_wrap=True,
        footer=f"{sum(r.root_conversations for r in rows):,}",
    )
    _add_token_columns(table)

    if show_footer:
        for idx, val in enumerate(_token_cells(grand, exact=exact)):
            table.columns[2 + idx].footer = val

    for r in rows:
        conv_label = f"{r.root_conversations:,}" + (f"+{r.subagents}" if r.subagents else "")
        table.add_row(r.project_name, conv_label, *_token_cells(r.totals, exact=exact))

    console.print(table)


def render_conversations(
    console: Console,
    rows: Sequence[ConversationRow],
    *,
    tz: tzinfo,
    title: str = "Token Usage by Conversation",
    exact: bool = False,
    max_title_len: int = 26,
) -> None:
    """Render per-conversation token breakdown table."""
    if not rows:
        console.print("[yellow]No conversations match the current filter.[/yellow]")
        return

    grand = sum_totals([r.totals for r in rows])
    table = Table(title=title, box=box.SIMPLE_HEAVY, show_footer=True, pad_edge=False)
    table.add_column("ID", style="dim", no_wrap=True, footer="TOTAL")
    table.add_column("Date", style="dim", no_wrap=True, footer=f"{len(rows)} shown")
    table.add_column("Project", style="blue", no_wrap=True, max_width=14, overflow="ellipsis")
    table.add_column("Conversation", no_wrap=True, max_width=max_title_len, overflow="ellipsis")
    _add_token_columns(table, include_total_input=False)

    for idx, val in enumerate(_token_cells(grand, exact=exact, include_total_input=False)):
        table.columns[4 + idx].footer = val

    for r in rows:
        label = r.title
        if r.subagent_count > 0:
            label = f"{label} [dim](+{r.subagent_count})[/dim]"
        elif r.is_subagent:
            label = f"[dim][sub][/dim] {label}"
        date_only = fmt_local_ts(r.last_seen_at, tz)[:10]
        table.add_row(
            r.conversation_id[:8],
            date_only,
            r.project_name,
            label,
            *_token_cells(r.totals, exact=exact, include_total_input=False),
        )

    console.print(table)


def render_conversation_detail(
    console: Console,
    detail: ConversationDetail,
    *,
    tz: tzinfo,
    exact: bool = False,
) -> None:
    """Render detailed inspection view for a single conversation."""
    t = detail.totals
    meta = Table.grid(padding=(0, 2))
    meta.add_column(style="bold")
    meta.add_column()
    meta.add_row("Conversation", f"{detail.conversation_id}  ({detail.source_app})")
    if detail.is_subagent:
        meta.add_row("Root", detail.root_conversation_id)
    meta.add_row("Title", detail.title)
    meta.add_row("Project", f"{detail.project_name} [dim]({detail.project_id})[/dim]")
    meta.add_row("Active", f"{fmt_local_ts(detail.first_seen_at, tz)} → {fmt_local_ts(detail.last_seen_at, tz)}")
    scope_note = (
        f"includes {len(detail.subagents)} subagent(s)"
        if detail.rollup_subagents and detail.subagents
        else "root conversation only"
    )
    meta.add_row(
        "Tokens",
        Text.assemble(
            (fmt_tokens(t.total_tokens, exact=True), "bold"),
            " total  |  ",
            (fmt_tokens(t.uncached_input, exact=True), "cyan"),
            " uncached in  |  ",
            (fmt_tokens(t.cache_read, exact=True), "green"),
            " cached (",
            fmt_cache_pct(t.cache_hit_pct),
            ")  |  ",
            (fmt_tokens(t.output, exact=True), "magenta"),
            f" out  ({t.calls:,} calls; {scope_note})",
        ),
    )
    console.print(Panel(meta, title="Conversation Detail", border_style="blue", expand=False))

    if detail.by_model:
        render_models(console, list(detail.by_model), title="Models Used", exact=exact)
    if detail.by_day:
        render_days(console, list(detail.by_day), title="Daily Activity", exact=exact)
    if detail.subagents:
        render_conversations(console, list(detail.subagents), tz=tz, title="Subagents", exact=exact)


def render_info(console: Console, info: DbInfo, *, tz: tzinfo) -> None:
    """Render database diagnostics and Stop hook status."""
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold")
    grid.add_column()
    grid.add_row("Database", f"{info.db_path} ({fmt_bytes(info.db_size_bytes) if info.db_exists else 'not created'})")
    grid.add_row("Invocations", f"{info.invocations:,}")
    grid.add_row("Conversations", f"{info.root_conversations:,} root + {info.subagents:,} subagents")
    grid.add_row("Projects", f"{info.projects:,}")
    grid.add_row("Date span", f"{fmt_local_ts(info.earliest_at, tz)} → {fmt_local_ts(info.latest_at, tz)}")
    hook_status = Text("configured", style="green") if info.hook_configured else Text("not configured", style="yellow")
    grid.add_row("Stop hook", Text.assemble(hook_status, f" ({info.hooks_file})"))
    console.print(Panel(grid, title="agy-tokens status", border_style="blue", expand=False))
