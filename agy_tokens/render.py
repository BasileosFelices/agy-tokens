"""Rich table renderers and JSON/CSV exporters for agy-tokens reports."""

import csv
import json
import sys
from collections.abc import Sequence
from datetime import datetime, tzinfo
from typing import Literal

from rich import box
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from agy_tokens.config import SyncConfig
from agy_tokens.db import RemoteSyncStatus
from agy_tokens.pricing import CostBreakdown, ModelRate, PricingCatalog, sum_costs
from agy_tokens.queries import (
    ConversationDetail,
    ConversationRow,
    DayRow,
    DbInfo,
    ModelRow,
    ProjectRow,
    QuotaCycleRow,
    QuotaOverview,
    SummaryData,
    TimingTotals,
    TokenTotals,
    sum_timings,
    sum_totals,
)
from agy_tokens.time_utils import parse_utc_timestamp, utc_now

OutputFormat = Literal["table", "json", "csv"]

_BILLION = 1_000_000_000
_MILLION = 1_000_000
_THOUSAND = 1_000
_CACHE_HIGH_PCT = 75.0
_CACHE_MID_PCT = 40.0
_BYTES_KB = 1024.0
_TINY_USD_THRESHOLD = 0.01
_SUBDOLLAR_USD_THRESHOLD = 1.0
_THOUSAND_USD_THRESHOLD = 1000.0
_RATE_MIN_DECIMALS = 2
_RATE_SUBCENT_EPS = 1e-9
_HIGH_TPS_THRESHOLD = 100.0
_TIMING_SECONDS_PER_DAY = 86_400
_TIMING_SECONDS_PER_HOUR = 3_600
_TIMING_SECONDS_PER_MINUTE = 60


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


def fmt_usd(amount: float) -> str:
    """Format a USD cost value concisely."""
    if amount == 0.0:
        return "$0.00"
    if abs(amount) < _TINY_USD_THRESHOLD:
        return f"${amount:.4f}"
    if abs(amount) >= _THOUSAND_USD_THRESHOLD:
        return f"${amount:,.2f}"
    return f"${amount:.2f}"


def fmt_usd_per_call_str(amount: float) -> str:
    """Format a per-call USD cost with extra precision below $1 (e.g. `$0.075`)."""
    if amount == 0.0:
        return "$0.000"
    if abs(amount) < _TINY_USD_THRESHOLD:
        return f"${amount:.4f}"
    if abs(amount) < _SUBDOLLAR_USD_THRESHOLD:
        return f"${amount:.3f}"
    return fmt_usd(amount)


def fmt_usd_per_call(cost: CostBreakdown, *, bold: bool = False) -> Text:
    """Render estimated cost per priced call."""
    per_call = cost.cost_per_call_usd
    if per_call is None:
        return Text("—", style="dim")
    suffix = "*" if cost.is_partial else ""
    style = "bold" if bold else "dim yellow"
    return Text(f"{fmt_usd_per_call_str(per_call)}{suffix}", style=style)


def fmt_cost(cost: CostBreakdown, *, prefix: str = "", bold: bool = False) -> Text:
    """Render an estimated API cost with subtle secondary styling by default."""
    if cost.is_unpriced or (cost.priced_calls == 0 and cost.unpriced_calls == 0):
        return Text("—", style="dim")
    suffix = "*" if cost.is_partial else ""
    style = "bold" if bold else "dim yellow"
    return Text(f"{prefix}{fmt_usd(cost.total_usd)}{suffix}", style=style)


def fmt_cost_part(amount: float, *, has_priced: bool) -> Text:
    """Render one component (input/cache/output) of a cost breakdown."""
    if not has_priced:
        return Text("—", style="dim")
    return Text(fmt_usd(amount))


def fmt_rate_usd(amount: float) -> str:
    """Format a per-1M-token USD rate without hiding sub-cent precision (e.g. `$0.075`)."""
    if amount == 0.0:
        return "$0.00"
    if abs(amount - round(amount, _RATE_MIN_DECIMALS)) < _RATE_SUBCENT_EPS:
        return f"${amount:,.2f}"
    text = f"{amount:.6f}".rstrip("0")
    if len(text.split(".", 1)[1]) < _RATE_MIN_DECIMALS:
        text = f"{amount:.2f}"
    return f"${text}"


def fmt_rate_triple(rate: ModelRate | None) -> str:
    """Format `in/cache/out` USD per 1M tokens for compact display."""
    if rate is None:
        return "—"
    return (
        f"{fmt_rate_usd(rate.input_per_1m)}/{fmt_rate_usd(rate.cache_read_per_1m)}/{fmt_rate_usd(rate.output_per_1m)}"
    )


def fmt_active_duration(seconds: int | None, *, has_data: bool = True) -> str:
    """Format an active duration in seconds as concise `42s`, `3m 12s`, `2h 15m`, or `1d 4h`."""
    if seconds is None or not has_data:
        return "—"
    total = max(int(seconds), 0)
    if total < _TIMING_SECONDS_PER_MINUTE:
        return f"{total}s"
    if total < _TIMING_SECONDS_PER_HOUR:
        mins, secs = divmod(total, _TIMING_SECONDS_PER_MINUTE)
        return f"{mins}m {secs}s" if secs > 0 else f"{mins}m"
    if total < _TIMING_SECONDS_PER_DAY:
        hours, rem = divmod(total, _TIMING_SECONDS_PER_HOUR)
        mins = rem // _TIMING_SECONDS_PER_MINUTE
        return f"{hours}h {mins}m" if mins > 0 else f"{hours}h"
    days, rem = divmod(total, _TIMING_SECONDS_PER_DAY)
    hours = rem // _TIMING_SECONDS_PER_HOUR
    return f"{days}d {hours}h" if hours > 0 else f"{days}d"


def fmt_tok_per_sec(tps: float | None) -> Text:
    """Render output throughput in tokens/sec."""
    if tps is None:
        return Text("—", style="dim")
    label = f"{tps:.0f}/s" if tps >= _HIGH_TPS_THRESHOLD else f"{tps:.1f}/s"
    return Text(label, style="magenta")


def fmt_call_seconds(seconds: float | None, *, style: str = "") -> Text:
    """Format a per-call latency value as `8.0s` (<60s) or `2m 5s` (>=60s)."""
    if seconds is None:
        return Text("—", style="dim")
    val = max(float(seconds), 0.0)
    label = f"{val:.1f}s" if val < _TIMING_SECONDS_PER_MINUTE else fmt_active_duration(round(val))
    return Text(label, style=style) if style else Text(label)


def fmt_avg_output_per_call(avg_out: float | None, *, exact: bool = False) -> Text:
    """Render average output tokens per call."""
    if avg_out is None:
        return Text("—", style="dim")
    return Text(fmt_tokens(round(avg_out), exact=exact), style="magenta")


def fmt_timed_coverage(timed_calls: int, total_calls: int) -> Text:
    """Render percentage of invocations with measured model timing."""
    if total_calls <= 0 or timed_calls <= 0:
        return Text("—", style="dim")
    pct = min(max(timed_calls / total_calls * 100.0, 0.0), 100.0)
    return Text(f"{pct:3.0f}%", style="dim")


def _add_timing_columns(table: Table) -> None:
    table.add_column("Calls", justify="right", style="dim", no_wrap=True)
    table.add_column("Total", justify="right", no_wrap=True)
    table.add_column("Model", justify="right", style="bold cyan", no_wrap=True)
    table.add_column("Tools", justify="right", style="green", no_wrap=True)
    table.add_column("Wait", justify="right", style="yellow", no_wrap=True)
    table.add_column("Active", justify="right", style="bold", no_wrap=True)
    table.add_column("Out/s", justify="right", no_wrap=True)
    table.add_column("Timed", justify="right", style="dim", no_wrap=True)


def _add_speed_columns(table: Table) -> None:
    table.add_column("Calls", justify="right", style="dim", no_wrap=True)
    table.add_column("Avg", justify="right", no_wrap=True)
    table.add_column("p50", justify="right", no_wrap=True)
    table.add_column("p90", justify="right", no_wrap=True)
    table.add_column("Out/c", justify="right", no_wrap=True)
    table.add_column("$/call", justify="right", no_wrap=True)
    table.add_column("Out/s", justify="right", no_wrap=True)
    table.add_column("Timed", justify="right", style="dim", no_wrap=True)


def _timing_cells(totals: TokenTotals, timing: TimingTotals, *, exact: bool) -> list[str | Text]:
    has_data = timing.has_timing
    return [
        f"{totals.calls:,}",
        fmt_tokens(totals.total_tokens, exact=exact),
        fmt_active_duration(timing.model_seconds, has_data=has_data),
        fmt_active_duration(timing.tool_seconds, has_data=has_data),
        fmt_active_duration(timing.user_wait_seconds, has_data=has_data),
        fmt_active_duration(timing.active_seconds, has_data=has_data),
        fmt_tok_per_sec(timing.output_tokens_per_sec),
        fmt_timed_coverage(timing.timed_calls, totals.calls),
    ]


def _speed_cells(totals: TokenTotals, cost: CostBreakdown, timing: TimingTotals, *, exact: bool) -> list[str | Text]:
    return [
        f"{totals.calls:,}",
        fmt_call_seconds(timing.avg_model_seconds, style="cyan"),
        fmt_call_seconds(timing.p50_model_seconds, style="bold cyan"),
        fmt_call_seconds(timing.p90_model_seconds, style="yellow"),
        fmt_avg_output_per_call(totals.avg_output_per_call, exact=exact),
        fmt_usd_per_call(cost),
        fmt_tok_per_sec(timing.output_tokens_per_sec),
        fmt_timed_coverage(timing.timed_calls, totals.calls),
    ]


def _format_timing_overview_note(timing: TimingTotals, *, total_calls: int) -> str:
    if not timing.has_timing:
        return "no timed calls yet (run `agy-tokens sync`)"
    parts = [f"{fmt_active_duration(timing.tool_seconds)} tools"]
    if timing.user_wait_seconds > 0:
        parts.append(f"{fmt_active_duration(timing.user_wait_seconds)} user wait")
    if timing.p50_model_seconds is not None:
        parts.append(f"p50 {fmt_call_seconds(timing.p50_model_seconds).plain}")
    if timing.p90_model_seconds is not None:
        parts.append(f"p90 {fmt_call_seconds(timing.p90_model_seconds).plain}")
    tps = timing.output_tokens_per_sec
    if tps is not None:
        parts.append(f"{tps:.1f} tok/s")
    if timing.timed_calls < total_calls:
        parts.append(f"{timing.timed_calls:,}/{total_calls:,} calls timed")
    return " · ".join(parts)


def _add_metric_columns(
    table: Table,
    *,
    cost_detail: bool,
    timing_detail: bool,
    speed_detail: bool = False,
    include_total_input: bool = True,
    include_rate: bool = False,
) -> None:
    if speed_detail:
        _add_speed_columns(table)
    elif timing_detail:
        _add_timing_columns(table)
    elif cost_detail:
        _add_cost_columns(table, include_rate=include_rate)
    else:
        _add_token_columns(table, include_total_input=include_total_input)


def _metric_row_cells(
    totals: TokenTotals,
    cost: CostBreakdown,
    timing: TimingTotals,
    *,
    exact: bool,
    cost_detail: bool,
    timing_detail: bool,
    speed_detail: bool = False,
    include_total_input: bool = True,
    rate_label: str | None = None,
) -> list[str | Text]:
    if speed_detail:
        return _speed_cells(totals, cost, timing, exact=exact)
    if timing_detail:
        return _timing_cells(totals, timing, exact=exact)
    if cost_detail:
        return _cost_cells(totals, cost, exact=exact, rate_label=rate_label)
    return _token_cells(totals, exact=exact, include_total_input=include_total_input, cost=cost)


def _apply_footer_cells(table: Table, offset: int, cells: Sequence[str | Text]) -> None:
    for idx, val in enumerate(cells):
        table.columns[offset + idx].footer = val


def _print_partial_cost_footnote(console: Console, costs: Sequence[CostBreakdown]) -> None:
    unpriced_total = sum(c.unpriced_calls for c in costs)
    if unpriced_total > 0:
        console.print(f"[dim]* Excludes {unpriced_total:,} unpriced call(s) with unknown/unmapped model rates.[/dim]")


def _print_speed_exclusion_footnote(console: Console, timings: Sequence[TimingTotals]) -> None:
    heavy = sum(t.speed_excluded_heavy_media_calls for t in timings)
    short = sum(t.speed_excluded_short_calls for t in timings)
    parts: list[str] = []
    if heavy > 0:
        parts.append(f"{heavy:,} heavy-media (video/audio)")
    if short > 0:
        parts.append(f"{short:,} short (<500 out)")
    if parts:
        console.print(f"[dim]Out/s excludes {' and '.join(parts)} call(s).[/dim]")


def _print_speed_view_footnotes(
    console: Console,
    timings: Sequence[TimingTotals],
    costs: Sequence[CostBreakdown],
) -> None:
    if any(t.has_timing for t in timings):
        console.print("[dim]Avg/p50/p90 (per call) include all timed calls.[/dim]")
    _print_speed_exclusion_footnote(console, timings)
    _print_partial_cost_footnote(console, costs)


def _add_token_columns(table: Table, *, include_total_input: bool = True, include_est_cost: bool = True) -> None:
    table.add_column("Calls", justify="right", style="dim", no_wrap=True)
    table.add_column("Uncached", justify="right", style="cyan", no_wrap=True)
    table.add_column("Cached", justify="right", style="green", no_wrap=True)
    if include_total_input:
        table.add_column("Input", justify="right", no_wrap=True)
    table.add_column("Cache%", justify="right", no_wrap=True)
    table.add_column("Output", justify="right", style="magenta", no_wrap=True)
    table.add_column("Total", justify="right", style="bold", no_wrap=True)
    if include_est_cost:
        table.add_column("Est. $", justify="right", no_wrap=True)


def _add_cost_columns(table: Table, *, include_rate: bool = False) -> None:
    table.add_column("Calls", justify="right", style="dim", no_wrap=True)
    table.add_column("Total", justify="right", no_wrap=True)
    if include_rate:
        table.add_column("$/1M", justify="right", style="dim", no_wrap=True)
    table.add_column("In $", justify="right", style="cyan", no_wrap=True)
    table.add_column("Cache $", justify="right", style="green", no_wrap=True)
    table.add_column("Out $", justify="right", style="magenta", no_wrap=True)
    table.add_column("$/call", justify="right", no_wrap=True)
    table.add_column("Est. $", justify="right", style="bold", no_wrap=True)


def _token_cells(
    totals: TokenTotals,
    *,
    exact: bool,
    include_total_input: bool = True,
    cost: CostBreakdown | None = None,
) -> list[str | Text]:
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
    if cost is not None:
        cells.append(fmt_cost(cost))
    return cells


def _cost_cells(
    totals: TokenTotals,
    cost: CostBreakdown,
    *,
    exact: bool,
    rate_label: str | None = None,
) -> list[str | Text]:
    cells: list[str | Text] = [
        f"{totals.calls:,}",
        fmt_tokens(totals.total_tokens, exact=exact),
    ]
    if rate_label is not None:
        cells.append(rate_label)
    cells.extend(
        [
            fmt_cost_part(cost.input_usd, has_priced=cost.has_priced),
            fmt_cost_part(cost.cache_read_usd, has_priced=cost.has_priced),
            fmt_cost_part(cost.output_usd, has_priced=cost.has_priced),
            fmt_usd_per_call(cost),
            fmt_cost(cost, bold=True),
        ],
    )
    return cells


def write_json(payload: object) -> None:
    """Emit formatted JSON to stdout."""
    sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def write_csv(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    """Emit RFC 4180 CSV to stdout."""
    writer = csv.writer(sys.stdout, lineterminator="\n")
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
    cost_detail: bool = False,
    timing_detail: bool = False,
    speed_detail: bool = False,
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
    out_note = f"{t.calls:,} model calls"
    if t.avg_output_per_call is not None:
        out_note += f" · {fmt_tokens(round(t.avg_output_per_call), exact=exact)} avg/call"
    overview.add_row("Output", Text(fmt_tokens(t.output, exact=True), style="magenta"), out_note)
    overview.add_row(
        "Scope",
        f"{data.root_conversations:,} convs (+{data.subagents:,} sub)",
        f"{data.distinct_projects} projects · {data.distinct_models} models",
    )
    tm = data.timing
    model_time_text = (
        Text(fmt_active_duration(tm.model_seconds), style="bold cyan" if (timing_detail or speed_detail) else "cyan")
        if tm.has_timing
        else Text("—", style="dim")
    )
    overview.add_row("Model time", model_time_text, _format_timing_overview_note(tm, total_calls=t.calls))
    c = data.cost
    per_call_label = fmt_usd_per_call_str(c.cost_per_call_usd) if c.cost_per_call_usd is not None else None
    if cost_detail and c.has_priced:
        cost_note = f"{fmt_usd(c.input_usd)} in · {fmt_usd(c.cache_read_usd)} cache · {fmt_usd(c.output_usd)} out"
        if per_call_label is not None:
            cost_note += f" · {per_call_label}/call"
        if c.unpriced_calls > 0:
            cost_note += f" ({c.unpriced_calls:,} unpriced excl.)"
    elif speed_detail and c.has_priced and per_call_label is not None:
        cost_note = f"{per_call_label}/call"
        if c.unpriced_calls > 0:
            cost_note += f" ({c.unpriced_calls:,} unpriced excl.)"
    elif c.is_unpriced:
        cost_note = f"{c.unpriced_calls:,} unpriced call(s)"
    elif c.is_partial:
        cost_note = f"{c.unpriced_calls:,} unpriced calls excluded"
    else:
        cost_note = f"{per_call_label}/call · standard rates" if per_call_label is not None else "standard rates"
    overview.add_row("Est. API cost", fmt_cost(c, prefix="~", bold=cost_detail), cost_note)
    console.print(Panel(overview, title=title, border_style="blue", expand=False))

    if data.top_models:
        render_models(
            console,
            list(data.top_models),
            title="Top Models",
            exact=exact,
            cost_detail=cost_detail,
            timing_detail=timing_detail,
            speed_detail=speed_detail,
            show_footer=False,
            grand_total_tokens=t.total_tokens,
        )
    if data.top_projects:
        render_projects(
            console,
            list(data.top_projects),
            title="Top Projects",
            exact=exact,
            cost_detail=cost_detail,
            timing_detail=timing_detail,
            speed_detail=speed_detail,
            show_footer=False,
        )


def render_days(
    console: Console,
    rows: Sequence[DayRow],
    *,
    by_model: bool = False,
    title: str = "Token Usage by Day",
    exact: bool = False,
    cost_detail: bool = False,
    timing_detail: bool = False,
    speed_detail: bool = False,
    pooled_percentiles: tuple[float | None, float | None] | None = None,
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

    grand = sum_totals([r.totals for r in rows])
    grand_cost = sum_costs([r.cost for r in rows])
    p50, p90 = pooled_percentiles if pooled_percentiles is not None else (None, None)
    grand_timing = sum_timings([r.timing for r in rows], p50_model_seconds=p50, p90_model_seconds=p90)
    offset = 3 if by_model else 2
    _add_metric_columns(table, cost_detail=cost_detail, timing_detail=timing_detail, speed_detail=speed_detail)
    _apply_footer_cells(
        table,
        offset,
        _metric_row_cells(
            grand,
            grand_cost,
            grand_timing,
            exact=exact,
            cost_detail=cost_detail,
            timing_detail=timing_detail,
            speed_detail=speed_detail,
        ),
    )

    for r in rows:
        lead: list[str | Text] = [r.day, r.weekday]
        if by_model:
            lead.append(escape(r.model or "unknown"))
        cells = _metric_row_cells(
            r.totals,
            r.cost,
            r.timing,
            exact=exact,
            cost_detail=cost_detail,
            timing_detail=timing_detail,
            speed_detail=speed_detail,
        )
        table.add_row(*lead, *cells)

    console.print(table)
    if speed_detail:
        _print_speed_view_footnotes(console, [r.timing for r in rows], [r.cost for r in rows])
    elif timing_detail:
        _print_speed_exclusion_footnote(console, [r.timing for r in rows])
    else:
        _print_partial_cost_footnote(console, [r.cost for r in rows])


def render_models(
    console: Console,
    rows: Sequence[ModelRow],
    *,
    title: str = "Token Usage by Model",
    exact: bool = False,
    cost_detail: bool = False,
    timing_detail: bool = False,
    speed_detail: bool = False,
    show_footer: bool = True,
    grand_total_tokens: int | None = None,
    pooled_percentiles: tuple[float | None, float | None] | None = None,
) -> None:
    """Render model token breakdown table."""
    if not rows:
        console.print("[yellow]No model usage records match the current filter.[/yellow]")
        return

    grand = sum_totals([r.totals for r in rows])
    grand_cost = sum_costs([r.cost for r in rows])
    p50, p90 = pooled_percentiles if pooled_percentiles is not None else (None, None)
    grand_timing = sum_timings([r.timing for r in rows], p50_model_seconds=p50, p90_model_seconds=p90)
    denom = grand_total_tokens if grand_total_tokens is not None else grand.total_tokens

    table = Table(title=title, box=box.SIMPLE_HEAVY, show_footer=show_footer)
    table.add_column("Model", style="yellow", no_wrap=True, footer="TOTAL")
    table.add_column("Share", justify="right", style="dim", no_wrap=True, footer="100.0%")
    _add_metric_columns(
        table,
        cost_detail=cost_detail,
        timing_detail=timing_detail,
        speed_detail=speed_detail,
        include_rate=True,
    )
    if show_footer:
        _apply_footer_cells(
            table,
            2,
            _metric_row_cells(
                grand,
                grand_cost,
                grand_timing,
                exact=exact,
                cost_detail=cost_detail,
                timing_detail=timing_detail,
                speed_detail=speed_detail,
                rate_label="",
            ),
        )

    for r in rows:
        share = (r.totals.total_tokens / denom * 100.0) if denom > 0 else 0.0
        cells = _metric_row_cells(
            r.totals,
            r.cost,
            r.timing,
            exact=exact,
            cost_detail=cost_detail,
            timing_detail=timing_detail,
            speed_detail=speed_detail,
            rate_label=fmt_rate_triple(r.matched_rate),
        )
        table.add_row(escape(r.model), f"{share:4.1f}%", *cells)

    console.print(table)
    if show_footer:
        if speed_detail:
            _print_speed_view_footnotes(console, [r.timing for r in rows], [r.cost for r in rows])
        elif timing_detail:
            _print_speed_exclusion_footnote(console, [r.timing for r in rows])
        else:
            _print_partial_cost_footnote(console, [r.cost for r in rows])


def render_projects(
    console: Console,
    rows: Sequence[ProjectRow],
    *,
    title: str = "Token Usage by Project",
    exact: bool = False,
    cost_detail: bool = False,
    timing_detail: bool = False,
    speed_detail: bool = False,
    show_footer: bool = True,
    pooled_percentiles: tuple[float | None, float | None] | None = None,
) -> None:
    """Render project token breakdown table."""
    if not rows:
        console.print("[yellow]No project usage records match the current filter.[/yellow]")
        return

    grand = sum_totals([r.totals for r in rows])
    grand_cost = sum_costs([r.cost for r in rows])
    p50, p90 = pooled_percentiles if pooled_percentiles is not None else (None, None)
    grand_timing = sum_timings([r.timing for r in rows], p50_model_seconds=p50, p90_model_seconds=p90)
    table = Table(title=title, box=box.SIMPLE_HEAVY, show_footer=show_footer)
    table.add_column("Project", style="bold blue", no_wrap=True, max_width=24, overflow="ellipsis", footer="TOTAL")
    table.add_column(
        "Convs",
        justify="right",
        style="dim",
        no_wrap=True,
        footer=f"{sum(r.root_conversations for r in rows):,}",
    )
    _add_metric_columns(table, cost_detail=cost_detail, timing_detail=timing_detail, speed_detail=speed_detail)
    if show_footer:
        _apply_footer_cells(
            table,
            2,
            _metric_row_cells(
                grand,
                grand_cost,
                grand_timing,
                exact=exact,
                cost_detail=cost_detail,
                timing_detail=timing_detail,
                speed_detail=speed_detail,
            ),
        )

    for r in rows:
        conv_label = f"{r.root_conversations:,}" + (f"+{r.subagents}" if r.subagents else "")
        cells = _metric_row_cells(
            r.totals,
            r.cost,
            r.timing,
            exact=exact,
            cost_detail=cost_detail,
            timing_detail=timing_detail,
            speed_detail=speed_detail,
        )
        table.add_row(escape(r.project_name), conv_label, *cells)

    console.print(table)
    if show_footer:
        if speed_detail:
            _print_speed_view_footnotes(console, [r.timing for r in rows], [r.cost for r in rows])
        elif timing_detail:
            _print_speed_exclusion_footnote(console, [r.timing for r in rows])
        else:
            _print_partial_cost_footnote(console, [r.cost for r in rows])


def render_conversations(
    console: Console,
    rows: Sequence[ConversationRow],
    *,
    tz: tzinfo,
    title: str = "Token Usage by Conversation",
    exact: bool = False,
    cost_detail: bool = False,
    timing_detail: bool = False,
    speed_detail: bool = False,
    max_title_len: int = 26,
) -> None:
    """Render per-conversation token breakdown table."""
    if not rows:
        console.print("[yellow]No conversations match the current filter.[/yellow]")
        return

    grand = sum_totals([r.totals for r in rows])
    grand_cost = sum_costs([r.cost for r in rows])
    grand_timing = sum_timings([r.timing for r in rows])
    table = Table(title=title, box=box.SIMPLE_HEAVY, show_footer=True, pad_edge=False)
    table.add_column("ID", style="dim", no_wrap=True, footer="TOTAL")
    table.add_column("Date", style="dim", no_wrap=True, footer=f"{len(rows)} shown")
    table.add_column("Project", style="blue", no_wrap=True, max_width=14, overflow="ellipsis")
    table.add_column("Conversation", no_wrap=True, max_width=max_title_len, overflow="ellipsis")
    _add_metric_columns(
        table,
        cost_detail=cost_detail,
        timing_detail=timing_detail,
        speed_detail=speed_detail,
        include_total_input=False,
    )
    _apply_footer_cells(
        table,
        4,
        _metric_row_cells(
            grand,
            grand_cost,
            grand_timing,
            exact=exact,
            cost_detail=cost_detail,
            timing_detail=timing_detail,
            speed_detail=speed_detail,
            include_total_input=False,
        ),
    )

    for r in rows:
        if r.subagent_count > 0:
            label = Text.assemble(r.title, (f" (+{r.subagent_count})", "dim"))
        elif r.is_subagent:
            label = Text.assemble(("[sub] ", "dim"), r.title)
        else:
            label = Text(r.title)
        date_only = fmt_local_ts(r.last_seen_at, tz)[:10]
        cells = _metric_row_cells(
            r.totals,
            r.cost,
            r.timing,
            exact=exact,
            cost_detail=cost_detail,
            timing_detail=timing_detail,
            speed_detail=speed_detail,
            include_total_input=False,
        )
        table.add_row(r.conversation_id[:8], date_only, escape(r.project_name), label, *cells)

    console.print(table)
    if speed_detail:
        _print_speed_view_footnotes(console, [r.timing for r in rows], [r.cost for r in rows])
    elif timing_detail:
        _print_speed_exclusion_footnote(console, [r.timing for r in rows])
    else:
        _print_partial_cost_footnote(console, [r.cost for r in rows])


def render_conversation_detail(
    console: Console,
    detail: ConversationDetail,
    *,
    tz: tzinfo,
    exact: bool = False,
    cost_detail: bool = False,
    timing_detail: bool = False,
    speed_detail: bool = False,
) -> None:
    """Render detailed inspection view for a single conversation."""
    t = detail.totals
    meta = Table.grid(padding=(0, 2))
    meta.add_column(style="bold")
    meta.add_column()
    meta.add_row("Conversation", Text(f"{detail.conversation_id}  ({detail.source_app})"))
    if detail.is_subagent:
        meta.add_row("Root", Text(detail.root_conversation_id))
    meta.add_row("Title", Text(detail.title))
    meta.add_row("Project", Text.assemble(detail.project_name, (f" ({detail.project_id})", "dim")))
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
    tm = detail.timing
    time_line = Text.assemble(
        (
            fmt_active_duration(tm.model_seconds, has_data=tm.has_timing),
            "bold cyan" if (timing_detail or speed_detail) and tm.has_timing else ("cyan" if tm.has_timing else "dim"),
        ),
        (f"  ({_format_timing_overview_note(tm, total_calls=t.calls)})", "dim"),
    )
    meta.add_row("Model time", time_line)
    c = detail.cost
    cost_line = Text.assemble(fmt_cost(c, prefix="~", bold=cost_detail))
    if cost_detail and c.has_priced:
        per_call_part = (
            f" · {fmt_usd_per_call_str(c.cost_per_call_usd)}/call" if c.cost_per_call_usd is not None else ""
        )
        cost_line.append(
            f"  ({fmt_usd(c.input_usd)} in · {fmt_usd(c.cache_read_usd)} cache · "
            f"{fmt_usd(c.output_usd)} out{per_call_part})",
            style="dim",
        )
    elif c.cost_per_call_usd is not None:
        cost_line.append(f"  ({fmt_usd_per_call_str(c.cost_per_call_usd)}/call)", style="dim")
    if c.unpriced_calls > 0:
        cost_line.append(f"  ({c.unpriced_calls:,} unpriced call(s) excluded)", style="dim")
    meta.add_row("Est. API cost", cost_line)
    console.print(Panel(meta, title="Conversation Detail", border_style="blue", expand=False))

    pooled = (tm.p50_model_seconds, tm.p90_model_seconds)
    if detail.by_model:
        render_models(
            console,
            list(detail.by_model),
            title="Models Used",
            exact=exact,
            cost_detail=cost_detail,
            timing_detail=timing_detail,
            speed_detail=speed_detail,
            pooled_percentiles=pooled,
        )
    if detail.by_day:
        render_days(
            console,
            list(detail.by_day),
            title="Daily Activity",
            exact=exact,
            cost_detail=cost_detail,
            timing_detail=timing_detail,
            speed_detail=speed_detail,
            pooled_percentiles=pooled,
        )
    if detail.subagents:
        render_conversations(
            console,
            list(detail.subagents),
            tz=tz,
            title="Subagents",
            exact=exact,
            cost_detail=cost_detail,
            timing_detail=timing_detail,
            speed_detail=speed_detail,
        )


def _format_sync_info(sync_config: SyncConfig) -> Text:
    if not sync_config.target:
        return Text(
            f"not configured (create {sync_config.config_path} or set AGY_TOKENS_SYNC_TARGET)",
            style="dim",
        )
    enc_text = Text("encrypted", style="green") if sync_config.has_encryption_key else Text("plaintext", style="dim")
    sync_line = Text.assemble(sync_config.target, f" · device: {sync_config.device_id} · ", enc_text)
    if sync_config.redact_titles:
        sync_line.append(" · titles redacted", style="dim")
    if sync_config.config_exists:
        sync_line.append(f" ({sync_config.config_path})", style="dim")
    return sync_line


def _format_sync_history(status: RemoteSyncStatus, *, tz: tzinfo) -> Text | None:
    if not status.last_export_at and not status.last_import_at:
        return None
    export_part = f"last export {fmt_local_ts(status.last_export_at, tz)}" if status.last_export_at else "export: never"
    if status.last_import_at:
        snap_word = "snapshot" if status.last_import_snapshots == 1 else "snapshots"
        import_part = (
            f"last import {fmt_local_ts(status.last_import_at, tz)} ({status.last_import_snapshots} {snap_word})"
        )
    else:
        import_part = "import: never"
    return Text(f"{export_part} · {import_part}", style="dim")


def render_info(
    console: Console,
    info: DbInfo,
    *,
    tz: tzinfo,
    pricing: PricingCatalog | None = None,
    sync_config: SyncConfig | None = None,
) -> None:
    """Render database diagnostics and Stop hook status."""
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold")
    grid.add_column()
    grid.add_row(
        "Database",
        Text(f"{info.db_path} ({fmt_bytes(info.db_size_bytes) if info.db_exists else 'not created'})"),
    )
    grid.add_row("Invocations", f"{info.invocations:,}")
    grid.add_row("Conversations", f"{info.root_conversations:,} root + {info.subagents:,} subagents")
    grid.add_row("Projects", f"{info.projects:,}")
    grid.add_row("Date span", f"{fmt_local_ts(info.earliest_at, tz)} → {fmt_local_ts(info.latest_at, tz)}")
    hook_status = Text("configured", style="green") if info.hook_configured else Text("not configured", style="yellow")
    grid.add_row("Stop hook", Text.assemble(hook_status, f" ({info.hooks_file})"))
    if info.hook_warning:
        grid.add_row("", Text(f"⚠ {info.hook_warning}", style="yellow"))
    if pricing is not None:
        if pricing.fetched_source:
            date_part = pricing.fetched_at[:10] if pricing.fetched_at else "unknown date"
            label = f"{pricing.fetched_source} ({date_part}) · {len(pricing.rates)} models"
        else:
            label = f"bundled defaults ({len(pricing.rates)} models)"
        if pricing.override_count:
            label += f" · {pricing.override_count} override(s)"
        grid.add_row("Pricing", label)
    qp = info.quota_poll_status
    if info.quota_cycles or info.quota_snapshots or qp.last_success_at or qp.last_error:
        q_parts = [f"{info.quota_cycles:,} cycles", f"{info.quota_snapshots:,} snapshots"]
        if qp.last_success_at:
            q_parts.append(f"last ok {fmt_local_ts(qp.last_success_at, tz)}")
        q_text = Text(" · ".join(q_parts))
        if qp.last_error:
            fail_ts = fmt_local_ts(qp.last_attempt_at, tz)
            q_text.append(f"  ⚠ last failed ({fail_ts}, {qp.consecutive_failures}x): {qp.last_error}", style="yellow")
        grid.add_row("Quota", q_text)
    else:
        grid.add_row("Quota", Text("no snapshots yet (run `agy-tokens quota --refresh`)", style="dim"))
    if sync_config is not None:
        grid.add_row("Remote sync", _format_sync_info(sync_config))
    sync_hist = _format_sync_history(info.remote_sync_status, tz=tz)
    if sync_hist is not None:
        grid.add_row("" if sync_config is not None else "Remote sync", sync_hist)
    console.print(Panel(grid, title="agy-tokens status", border_style="blue", expand=False))


_SECONDS_PER_DAY = 86_400
_SECONDS_PER_HOUR = 3_600
_SECONDS_PER_MINUTE = 60
_BAR_WIDTH = 12
_QUOTA_LOW_PCT = 20.0
_QUOTA_MID_PCT = 50.0


def fmt_duration_compact(seconds: int | None) -> str:
    """Format a duration in seconds as compact `Xd Yh`, `Xh Ym`, `Xm`, or `<1m`."""
    if seconds is None:
        return "—"
    total = max(int(seconds), 0)
    if total < _SECONDS_PER_MINUTE:
        return "<1m"
    days, rem = divmod(total, _SECONDS_PER_DAY)
    hours, rem = divmod(rem, _SECONDS_PER_HOUR)
    minutes = rem // _SECONDS_PER_MINUTE
    if days > 0:
        return f"{days}d {hours}h" if hours > 0 else f"{days}d"
    if hours > 0:
        return f"{hours}h {minutes}m" if minutes > 0 else f"{hours}h"
    return f"{minutes}m"


def _fmt_quota_bar(remaining_fraction: float) -> Text:
    clamped = min(max(remaining_fraction, 0.0), 1.0)
    pct = clamped * 100.0
    filled = round(clamped * _BAR_WIDTH)
    bar = "█" * filled + "░" * (_BAR_WIDTH - filled)
    style = "green" if pct >= _QUOTA_MID_PCT else ("yellow" if pct >= _QUOTA_LOW_PCT else "red")
    return Text(f"{bar} {pct:5.1f}%", style=style)


def _fmt_cycle_status(row: QuotaCycleRow) -> Text:
    dur = fmt_duration_compact(row.time_left_seconds)
    if row.status == "active":
        return Text(f"{dur} left", style="green")
    if row.status == "active_exhausted":
        return Text(f"Hit 0% · {dur}", style="red")
    if row.status == "reset_early":
        return Text("Reset early", style="dim")
    if row.status == "ended_exhausted":
        if row.reset_early:
            return Text(f"Hit 0% · {dur} · Reset early", style="yellow")
        return Text(f"Hit 0% · {dur} early", style="yellow")
    return Text("Ended", style="dim")


def _fmt_unused_cell(row: QuotaCycleRow, *, exact: bool) -> Text:
    if row.est_unused_usd is None and row.est_unused_tokens is None:
        return Text("—", style="dim")
    if row.last_remaining_fraction <= 0.001:  # noqa: PLR2004
        return Text("$0.00 (0)", style="dim")
    parts: list[str] = []
    if row.est_unused_usd is not None:
        parts.append(f"~{fmt_usd(row.est_unused_usd)}")
    if row.est_unused_tokens is not None:
        parts.append(f"(~{fmt_tokens(row.est_unused_tokens, exact=exact)})")
    return Text(" ".join(parts), style="dim yellow")


def _build_live_quota_panel(overview: QuotaOverview, *, tz: tzinfo, now_dt: datetime) -> Panel:
    qp = overview.poll_status
    live_grid = Table.grid(padding=(0, 2))
    live_grid.add_column(style="bold", no_wrap=True)
    live_grid.add_column(style="dim", no_wrap=True)
    live_grid.add_column(no_wrap=True)
    live_grid.add_column(no_wrap=True)
    live_grid.add_column(style="dim", no_wrap=True)

    if overview.live_buckets:
        for b in overview.live_buckets:
            win_tag = "Weekly" if b.window_type == "weekly" else ("5h" if b.window_type == "5h" else b.window_type)
            if b.reset_time:
                reset_dt = parse_utc_timestamp(b.reset_time)
                secs_left = max(0, int((reset_dt - now_dt).total_seconds()))
                reset_str = fmt_local_ts(b.reset_time, tz)
                countdown = f"in {fmt_duration_compact(secs_left)}" if now_dt < reset_dt else "reset due"
            else:
                reset_str = "—"
                countdown = "ready · untouched"
            live_grid.add_row(escape(b.group_name), win_tag, _fmt_quota_bar(b.remaining_fraction), reset_str, countdown)
    else:
        live_grid.add_row(Text("No live quota data cached yet.", style="dim"), "", "", "", "")

    panel_body = Table.grid(padding=(0, 0))
    panel_body.add_row(live_grid)
    panel_body.add_row(Text(""))
    checked_label = (
        f"Last checked: {fmt_local_ts(qp.last_success_at, tz)}" if qp.last_success_at else "Last checked: never"
    )
    panel_body.add_row(Text(checked_label, style="dim"))
    if qp.last_error:
        fail_ts = fmt_local_ts(qp.last_attempt_at, tz)
        panel_body.add_row(
            Text(f"⚠ Last quota poll failed ({fail_ts}, {qp.consecutive_failures}x): {qp.last_error}", style="yellow"),
        )
    return Panel(panel_body, title="Live Quota", border_style="blue", expand=False)


def _build_quota_cycles_table(
    cycles: Sequence[QuotaCycleRow],
    *,
    tz: tzinfo,
    exact: bool,
    cost_detail: bool,
    token_detail: bool,
    window_label: str,
) -> Table:
    table = Table(title=f"{window_label} Quota Cycles", box=box.SIMPLE_HEAVY)
    table.add_column("Group", style="bold", no_wrap=True)
    if window_label == "All":
        table.add_column("Window", style="dim", no_wrap=True)
    table.add_column("Ended", no_wrap=True)
    table.add_column("Time Left / Status", no_wrap=True)
    table.add_column("Left", justify="right", no_wrap=True)
    if token_detail:
        table.add_column("Uncached", justify="right", style="cyan", no_wrap=True)
        table.add_column("Cached", justify="right", style="green", no_wrap=True)
        table.add_column("Output", justify="right", style="magenta", no_wrap=True)
        table.add_column("Total", justify="right", style="bold", no_wrap=True)
    else:
        table.add_column("Tokens", justify="right", no_wrap=True)
    table.add_column("Est. Cost", justify="right", no_wrap=True)
    table.add_column("Est. Unused", justify="right", no_wrap=True)
    if cost_detail:
        table.add_column("Implied 100%", justify="right", style="dim", no_wrap=True)

    unattributed_total = 0
    for row in cycles:
        unattributed_total += row.unattributed_calls
        left_pct = row.last_remaining_fraction * 100.0
        pct_style = "green" if left_pct >= _QUOTA_MID_PCT else ("yellow" if left_pct >= _QUOTA_LOW_PCT else "red")
        cells: list[str | Text] = [escape(row.group_name)]
        if window_label == "All":
            cells.append("Weekly" if row.window_type == "weekly" else row.window_type)
        cells.extend(
            [
                fmt_local_ts(row.reset_time, tz),
                _fmt_cycle_status(row),
                Text(f"{left_pct:5.1f}%", style=pct_style),
            ],
        )
        if token_detail:
            cells.extend(
                [
                    fmt_tokens(row.totals.uncached_input, exact=exact),
                    fmt_tokens(row.totals.cache_read, exact=exact),
                    fmt_tokens(row.totals.output, exact=exact),
                    fmt_tokens(row.totals.total_tokens, exact=exact),
                ],
            )
        else:
            cells.append(fmt_tokens(row.totals.total_tokens, exact=exact))
        cells.extend(
            [
                fmt_cost(row.cost),
                _fmt_unused_cell(row, exact=exact),
            ],
        )
        if cost_detail:
            cells.append(f"~{fmt_usd(row.implied_capacity_usd)}" if row.implied_capacity_usd is not None else "—")
        table.add_row(*cells)

    caption_parts = ["Unused estimates extrapolate linearly from each cycle's model mix & API cost (≥5% used)."]
    if unattributed_total > 0:
        caption_parts.append(f"{unattributed_total:,} unknown-model call(s) excluded from group totals.")
    table.caption = " ".join(caption_parts)
    return table


def render_quota(
    console: Console,
    overview: QuotaOverview,
    *,
    tz: tzinfo,
    exact: bool = False,
    cost_detail: bool = False,
    token_detail: bool = False,
    window_label: str = "Weekly",
) -> None:
    """Render live quota progress bars, warning banners, and recorded cycle history table."""
    console.print(_build_live_quota_panel(overview, tz=tz, now_dt=utc_now()))
    if not overview.cycles:
        console.print("[yellow]No recorded quota cycles yet. Run `agy-tokens quota --refresh` to sample.[/yellow]")
        return
    console.print(
        _build_quota_cycles_table(
            overview.cycles,
            tz=tz,
            exact=exact,
            cost_detail=cost_detail,
            token_detail=token_detail,
            window_label=window_label,
        ),
    )


def render_pricing_table(
    console: Console,
    catalog: PricingCatalog,
    *,
    rates: Sequence[ModelRate],
    db_models: Sequence[tuple[str, ModelRate | None]] = (),
    title: str = "API Pricing Rates (USD per 1M tokens)",
) -> None:
    """Render active pricing rates and optional local DB model mapping."""
    source_label = (
        f"{catalog.fetched_source} ({catalog.fetched_at[:10]})"
        if catalog.fetched_source and catalog.fetched_at
        else (catalog.fetched_source or "bundled defaults")
    )
    subtitle = f"Source: {source_label} · {len(catalog.rates)} total models"
    if catalog.override_count:
        subtitle += f" · {catalog.override_count} override(s)"

    table = Table(title=title, caption=subtitle, box=box.SIMPLE_HEAVY)
    table.add_column("Model", style="yellow", no_wrap=True)
    table.add_column("In $/1M", justify="right", style="cyan", no_wrap=True)
    table.add_column("Cache $/1M", justify="right", style="green", no_wrap=True)
    table.add_column("Out $/1M", justify="right", style="magenta", no_wrap=True)
    table.add_column("Source", style="dim", no_wrap=True)
    for r in rates:
        table.add_row(
            escape(r.model_key),
            fmt_rate_usd(r.input_per_1m),
            fmt_rate_usd(r.cache_read_per_1m),
            fmt_rate_usd(r.output_per_1m),
            r.origin,
        )
    console.print(table)

    if db_models:
        map_table = Table(title="Local DB Model Mapping", box=box.SIMPLE_HEAVY)
        map_table.add_column("DB Model", style="yellow", no_wrap=True)
        map_table.add_column("Matched Key", no_wrap=True)
        map_table.add_column("In / Cache / Out ($/1M)", justify="right", style="dim", no_wrap=True)
        map_table.add_column("Source", style="dim", no_wrap=True)
        for model_name, matched in db_models:
            if matched is None:
                map_table.add_row(escape(model_name), Text("unpriced", style="red"), "—", "—")
            else:
                map_table.add_row(
                    escape(model_name), escape(matched.model_key), fmt_rate_triple(matched), matched.origin
                )
        console.print(map_table)
