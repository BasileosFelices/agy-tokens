"""SQLite aggregation queries for daily, model, project, and conversation reports."""

import json
import math
import os
import sqlite3
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, tzinfo
from pathlib import Path
from typing import Literal

from agy_tokens.db import (
    QUOTA_EXHAUSTED_EPS,
    QuotaPollStatus,
    RemoteSyncStatus,
    has_heavy_media_column,
    has_invocation_timing_columns,
    is_unscheduled_quota_reset_jump,
    load_quota_poll_status,
    load_remote_sync_status,
)
from agy_tokens.exceptions import NotFoundError, ValidationError
from agy_tokens.pricing import CostBreakdown, ModelRate, PricingCatalog, sum_costs
from agy_tokens.projects import NO_PROJECT_ID, NO_PROJECT_NAME
from agy_tokens.quota import QuotaGroupKey, bucket_quota_group, classify_model_quota_group
from agy_tokens.time_utils import local_date_bounds_to_utc, parse_utc_timestamp, to_local_date, utc_now

UNKNOWN_PROJECT_ID = "__unknown__"
UNKNOWN_PROJECT_NAME = "(unknown)"
_MIN_USED_FRACTION_FOR_ESTIMATE = 0.05
_QUOTA_EXACT_FULL_THRESHOLD = 0.999
MIN_OUTPUT_TOKENS_FOR_SPEED = 500

SortOrder = Literal["total", "recent", "output", "uncached", "time"]
QuotaWindowFilter = Literal["weekly", "5h", "all"]
QuotaGroupFilter = Literal["all", "gemini", "3p"]
QuotaCycleStatus = Literal["active", "active_exhausted", "ended", "ended_exhausted", "reset_early"]


@dataclass(frozen=True, slots=True)
class TokenTotals:
    """Aggregated token counters with derived input total, grand total, and cache ratio."""

    calls: int
    uncached_input: int
    cache_read: int
    output: int

    @property
    def total_input(self) -> int:
        return self.uncached_input + self.cache_read

    @property
    def total_tokens(self) -> int:
        return self.uncached_input + self.cache_read + self.output

    @property
    def cache_hit_pct(self) -> float:
        total_in = self.total_input
        return (self.cache_read / total_in * 100.0) if total_in > 0 else 0.0

    @property
    def avg_output_per_call(self) -> float | None:
        return (self.output / self.calls) if self.calls > 0 else None

    def to_dict(self) -> dict[str, int | float | None]:
        avg_out = self.avg_output_per_call
        return {
            "calls": self.calls,
            "uncached_input": self.uncached_input,
            "cache_read": self.cache_read,
            "total_input": self.total_input,
            "cache_hit_pct": round(self.cache_hit_pct, 2),
            "output": self.output,
            "avg_output_per_call": round(avg_out, 1) if avg_out is not None else None,
            "total_tokens": self.total_tokens,
        }


@dataclass(frozen=True, slots=True)
class TimingTotals:
    """Aggregated model, tool, and mid-turn user-wait durations with latency percentiles and throughput."""

    model_seconds: int = 0
    tool_seconds: int = 0
    user_wait_seconds: int = 0
    timed_calls: int = 0
    timed_output_tokens: int = 0
    speed_model_seconds: int = 0
    speed_output_tokens: int = 0
    speed_excluded_heavy_media_calls: int = 0
    speed_excluded_short_calls: int = 0
    p50_model_seconds: float | None = None
    p90_model_seconds: float | None = None

    @property
    def active_seconds(self) -> int:
        return self.model_seconds + self.tool_seconds

    @property
    def has_timing(self) -> bool:
        return self.timed_calls > 0

    @property
    def avg_model_seconds(self) -> float | None:
        return (self.model_seconds / self.timed_calls) if self.timed_calls > 0 else None

    @property
    def output_tokens_per_sec(self) -> float | None:
        return (self.speed_output_tokens / self.speed_model_seconds) if self.speed_model_seconds > 0 else None

    def to_dict(self) -> dict[str, int | float | None]:
        tps = self.output_tokens_per_sec
        avg_sec = self.avg_model_seconds
        return {
            "model_seconds": self.model_seconds,
            "tool_seconds": self.tool_seconds,
            "user_wait_seconds": self.user_wait_seconds,
            "active_seconds": self.active_seconds,
            "timed_calls": self.timed_calls,
            "timed_output_tokens": self.timed_output_tokens,
            "speed_model_seconds": self.speed_model_seconds,
            "speed_output_tokens": self.speed_output_tokens,
            "speed_excluded_heavy_media_calls": self.speed_excluded_heavy_media_calls,
            "speed_excluded_short_calls": self.speed_excluded_short_calls,
            "avg_model_seconds": round(avg_sec, 1) if avg_sec is not None else None,
            "p50_model_seconds": round(self.p50_model_seconds, 1) if self.p50_model_seconds is not None else None,
            "p90_model_seconds": round(self.p90_model_seconds, 1) if self.p90_model_seconds is not None else None,
            "output_tokens_per_sec": round(tps, 1) if tps is not None else None,
        }


@dataclass(frozen=True, slots=True)
class QueryFilter:
    """Shared filter options across all report queries."""

    tz: tzinfo
    since: date | None = None
    until: date | None = None
    project: str | None = None
    project_id: str | None = None
    model: str | None = None
    exact_match: bool = False
    include_heavy_media_speed: bool = False
    include_short_calls_speed: bool = False


@dataclass(frozen=True, slots=True)
class DayRow:
    """Aggregated metrics for one local calendar day (optionally split by model)."""

    day: str
    weekday: str
    model: str | None
    totals: TokenTotals
    cost: CostBreakdown = field(default_factory=CostBreakdown)
    timing: TimingTotals = field(default_factory=TimingTotals)


@dataclass(frozen=True, slots=True)
class ModelRow:
    """Aggregated metrics for one model."""

    model: str
    totals: TokenTotals
    cost: CostBreakdown = field(default_factory=CostBreakdown)
    matched_rate: ModelRate | None = None
    timing: TimingTotals = field(default_factory=TimingTotals)


@dataclass(frozen=True, slots=True)
class ProjectRow:
    """Aggregated metrics for one project."""

    project_id: str
    project_name: str
    root_conversations: int
    subagents: int
    totals: TokenTotals
    cost: CostBreakdown = field(default_factory=CostBreakdown)
    timing: TimingTotals = field(default_factory=TimingTotals)


@dataclass(frozen=True, slots=True)
class ConversationRow:
    """Aggregated metrics for one conversation (optionally rolling up subagents)."""

    conversation_id: str
    root_conversation_id: str
    is_subagent: bool
    subagent_count: int
    project_name: str
    title: str
    last_seen_at: str | None
    totals: TokenTotals
    cost: CostBreakdown = field(default_factory=CostBreakdown)
    timing: TimingTotals = field(default_factory=TimingTotals)


@dataclass(frozen=True, slots=True)
class SummaryData:
    """High-level overview payload for the `summary` command."""

    totals: TokenTotals
    root_conversations: int
    subagents: int
    distinct_models: int
    distinct_projects: int
    earliest_at: str | None
    latest_at: str | None
    top_models: tuple[ModelRow, ...]
    top_projects: tuple[ProjectRow, ...]
    cost: CostBreakdown = field(default_factory=CostBreakdown)
    timing: TimingTotals = field(default_factory=TimingTotals)


@dataclass(frozen=True, slots=True)
class ConversationDetail:
    """Detailed breakdown for a single conversation (with optional subagent roll-up)."""

    conversation_id: str
    root_conversation_id: str
    is_subagent: bool
    project_id: str
    project_name: str
    title: str
    source_app: str
    first_seen_at: str | None
    last_seen_at: str | None
    rollup_subagents: bool
    totals: TokenTotals
    by_model: tuple[ModelRow, ...]
    by_day: tuple[DayRow, ...]
    subagents: tuple[ConversationRow, ...]
    cost: CostBreakdown = field(default_factory=CostBreakdown)
    timing: TimingTotals = field(default_factory=TimingTotals)


@dataclass(frozen=True, slots=True)
class DbInfo:
    """Database and global hook diagnostic summary."""

    db_path: Path
    db_exists: bool
    db_size_bytes: int
    invocations: int
    root_conversations: int
    subagents: int
    projects: int
    earliest_at: str | None
    latest_at: str | None
    hooks_file: Path
    hook_configured: bool
    hook_warning: str | None = None
    quota_cycles: int = 0
    quota_snapshots: int = 0
    quota_poll_status: QuotaPollStatus = field(default_factory=QuotaPollStatus)
    remote_sync_status: RemoteSyncStatus = field(default_factory=RemoteSyncStatus)


@dataclass(frozen=True, slots=True)
class QuotaLiveBucket:
    """Latest polled quota reading for a single bucket."""

    bucket_id: str
    group_key: QuotaGroupKey | None
    group_name: str
    bucket_name: str
    window_type: str
    models_description: str | None
    remaining_fraction: float
    reset_time: str | None
    sampled_at: str


@dataclass(frozen=True, slots=True)
class QuotaBurndownPoint:
    """One timestamped remaining-fraction point in a cycle burndown curve."""

    sampled_at: str
    remaining_fraction: float


@dataclass(frozen=True, slots=True)
class QuotaCycleRow:
    """One recorded quota cycle correlated with token usage, cost, and unused estimates."""

    bucket_id: str
    group_key: QuotaGroupKey | None
    group_name: str
    bucket_name: str
    window_type: str
    window_start: str
    reset_time: str
    first_sampled_at: str
    last_sampled_at: str
    first_remaining_fraction: float
    last_remaining_fraction: float
    min_remaining_fraction: float
    exhausted_at: str | None
    sample_count: int
    status: QuotaCycleStatus
    time_left_seconds: int | None
    totals: TokenTotals
    cost: CostBreakdown
    unattributed_calls: int
    est_unused_usd: float | None
    est_unused_tokens: int | None
    implied_capacity_usd: float | None
    timing: TimingTotals = field(default_factory=TimingTotals)
    reset_early: bool = False


@dataclass(frozen=True, slots=True)
class QuotaOverview:
    """Combined live quota readings, correlated cycles, poll status, and selected burndown series."""

    live_buckets: tuple[QuotaLiveBucket, ...]
    cycles: tuple[QuotaCycleRow, ...]
    poll_status: QuotaPollStatus
    active_burndown_key: tuple[str, str] | None
    active_burndown_window_start: str | None
    active_burndown: tuple[QuotaBurndownPoint, ...]


def effective_project_id_expr(conv_alias: str = "c") -> str:
    """Return SQL expression resolving a conversation's effective project ID."""
    return f"COALESCE({conv_alias}.project_id, '{UNKNOWN_PROJECT_ID}')"


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", r"\%").replace("_", r"\_")


def effective_project_name_expr(conv_alias: str = "c", proj_alias: str = "p") -> str:
    """Return SQL expression resolving a conversation's effective display project name."""
    return (
        f"COALESCE({proj_alias}.name, {conv_alias}.project_name, "
        f"CASE WHEN {conv_alias}.project_id = '{NO_PROJECT_ID}' THEN '{NO_PROJECT_NAME}' "
        f"ELSE '{UNKNOWN_PROJECT_NAME}' END)"
    )


def _build_where(flt: QueryFilter) -> tuple[str, list[object]]:
    clauses: list[str] = []
    params: list[object] = []

    start_utc, end_utc = local_date_bounds_to_utc(flt.since, flt.until, flt.tz)
    if start_utc is not None:
        clauses.append("i.created_at >= ?")
        params.append(start_utc)
    if end_utc is not None:
        clauses.append("i.created_at < ?")
        params.append(end_utc)
    if flt.model and flt.model.strip():
        needle = flt.model.strip().lower()
        if flt.exact_match:
            clauses.append("LOWER(i.model) = ?")
            params.append(needle)
        else:
            clauses.append(r"LOWER(i.model) LIKE ? ESCAPE '\'")
            params.append(f"%{_escape_like(needle)}%")
    if flt.project_id and flt.project_id.strip():
        pid_expr = effective_project_id_expr("c")
        clauses.append(f"LOWER({pid_expr}) = ?")
        params.append(flt.project_id.strip().lower())
    if flt.project and flt.project.strip():
        needle = flt.project.strip().lower()
        pname_expr = effective_project_name_expr("c", "p")
        pid_expr = effective_project_id_expr("c")
        if flt.exact_match:
            clauses.append(f"(LOWER({pid_expr}) = ? OR LOWER({pname_expr}) = ?)")
            params.extend([needle, needle])
        else:
            clauses.append(rf"(LOWER({pid_expr}) = ? OR LOWER({pname_expr}) LIKE ? ESCAPE '\')")
            params.extend([needle, f"%{_escape_like(needle)}%"])

    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    return where_sql, params


def _timing_agg_sql(
    conn: sqlite3.Connection,
    alias: str = "i",
    *,
    include_heavy_media_speed: bool = False,
    include_short_calls_speed: bool = False,
) -> str:
    if not has_invocation_timing_columns(conn):
        return (
            "0 AS model_seconds, 0 AS tool_seconds, 0 AS user_wait_seconds, "
            "0 AS timed_calls, 0 AS timed_output_tokens, "
            "0 AS speed_model_seconds, 0 AS speed_output_tokens, "
            "0 AS speed_excluded_heavy_media_calls, 0 AS speed_excluded_short_calls"
        )
    heavy_expr = f"{alias}.has_heavy_media" if has_heavy_media_column(conn) else "0"
    speed_conds = [f"{alias}.model_seconds > 0"]
    if not include_heavy_media_speed:
        speed_conds.append(f"{heavy_expr} = 0")
    if not include_short_calls_speed:
        speed_conds.append(f"{alias}.output_tokens >= {MIN_OUTPUT_TOKENS_FOR_SPEED}")
    speed_cond = " AND ".join(speed_conds)

    excl_heavy_expr = (
        "0"
        if include_heavy_media_speed
        else f"COALESCE(SUM(CASE WHEN {alias}.model_seconds > 0 AND {heavy_expr} != 0 THEN 1 ELSE 0 END), 0)"
    )
    if include_short_calls_speed:
        excl_short_expr = "0"
    elif include_heavy_media_speed:
        excl_short_expr = (
            f"COALESCE(SUM(CASE WHEN {alias}.model_seconds > 0 "
            f"AND {alias}.output_tokens < {MIN_OUTPUT_TOKENS_FOR_SPEED} THEN 1 ELSE 0 END), 0)"
        )
    else:
        excl_short_expr = (
            f"COALESCE(SUM(CASE WHEN {alias}.model_seconds > 0 AND {heavy_expr} = 0 "
            f"AND {alias}.output_tokens < {MIN_OUTPUT_TOKENS_FOR_SPEED} THEN 1 ELSE 0 END), 0)"
        )

    return (
        f"COALESCE(SUM({alias}.model_seconds), 0) AS model_seconds, "
        f"COALESCE(SUM({alias}.tool_seconds), 0) AS tool_seconds, "
        f"COALESCE(SUM({alias}.user_wait_seconds), 0) AS user_wait_seconds, "
        f"COUNT({alias}.model_seconds) AS timed_calls, "
        f"COALESCE(SUM(CASE WHEN {alias}.model_seconds > 0 THEN {alias}.output_tokens ELSE 0 END), 0) "
        f"AS timed_output_tokens, "
        f"COALESCE(SUM(CASE WHEN {speed_cond} THEN {alias}.model_seconds ELSE 0 END), 0) AS speed_model_seconds, "
        f"COALESCE(SUM(CASE WHEN {speed_cond} THEN {alias}.output_tokens ELSE 0 END), 0) AS speed_output_tokens, "
        f"{excl_heavy_expr} AS speed_excluded_heavy_media_calls, "
        f"{excl_short_expr} AS speed_excluded_short_calls"
    )


def _timing_row_sql(conn: sqlite3.Connection, alias: str = "i") -> str:
    heavy_expr = f"{alias}.has_heavy_media" if has_heavy_media_column(conn) else "0 AS has_heavy_media"
    if not has_invocation_timing_columns(conn):
        return f"NULL AS model_seconds, NULL AS tool_seconds, NULL AS user_wait_seconds, {heavy_expr}"
    return f"{alias}.model_seconds, {alias}.tool_seconds, {alias}.user_wait_seconds, {heavy_expr}"


def compute_percentile(sorted_values: Sequence[int], quantile: float) -> float | None:
    """Compute linear-interpolated percentile (R-7 / `PERCENTILE_CONT`) over a sorted sequence."""
    n = len(sorted_values)
    if n == 0:
        return None
    q = min(max(quantile, 0.0), 1.0)
    pos = (n - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo])


def _percentiles_from_durations(durations: Sequence[int]) -> tuple[float | None, float | None]:
    if not durations:
        return (None, None)
    ordered = sorted(durations)
    return (compute_percentile(ordered, 0.50), compute_percentile(ordered, 0.90))


def _query_grouped_percentiles(
    conn: sqlite3.Connection,
    *,
    group_expr: str,
    where_sql: str,
    params: Sequence[object],
) -> dict[str, tuple[float | None, float | None]]:
    if not has_invocation_timing_columns(conn):
        return {}
    cond = f"{where_sql} AND i.model_seconds IS NOT NULL" if where_sql else "WHERE i.model_seconds IS NOT NULL"
    sql = f"""
        SELECT {group_expr} AS grp, i.model_seconds AS sec
        FROM invocations i
        JOIN conversations c ON c.conversation_id = i.conversation_id
        LEFT JOIN projects p ON p.project_id = c.project_id
        {cond}
    """  # noqa: S608
    buckets: dict[str, list[int]] = {}
    for row in conn.execute(sql, params):
        buckets.setdefault(str(row["grp"]), []).append(int(row["sec"]))
    return {grp: _percentiles_from_durations(vals) for grp, vals in buckets.items()}


def _query_overall_percentiles(
    conn: sqlite3.Connection,
    *,
    where_sql: str,
    params: Sequence[object],
) -> tuple[float | None, float | None]:
    if not has_invocation_timing_columns(conn):
        return (None, None)
    cond = f"{where_sql} AND i.model_seconds IS NOT NULL" if where_sql else "WHERE i.model_seconds IS NOT NULL"
    sql = f"""
        SELECT i.model_seconds AS sec
        FROM invocations i
        JOIN conversations c ON c.conversation_id = i.conversation_id
        LEFT JOIN projects p ON p.project_id = c.project_id
        {cond}
    """  # noqa: S608
    vals = [int(row["sec"]) for row in conn.execute(sql, params)]
    return _percentiles_from_durations(vals)


def query_overall_timing_percentiles(
    conn: sqlite3.Connection,
    flt: QueryFilter,
) -> tuple[float | None, float | None]:
    """Compute exact pooled `(p50_model_seconds, p90_model_seconds)` across all matching timed calls."""
    where_sql, params = _build_where(flt)
    return _query_overall_percentiles(conn, where_sql=where_sql, params=params)


def _timing_from_row(
    row: sqlite3.Row,
    *,
    p50_model_seconds: float | None = None,
    p90_model_seconds: float | None = None,
) -> TimingTotals:
    return TimingTotals(
        model_seconds=int(row["model_seconds"] or 0),
        tool_seconds=int(row["tool_seconds"] or 0),
        user_wait_seconds=int(row["user_wait_seconds"] or 0),
        timed_calls=int(row["timed_calls"] or 0),
        timed_output_tokens=int(row["timed_output_tokens"] or 0),
        speed_model_seconds=int(row["speed_model_seconds"] or 0),
        speed_output_tokens=int(row["speed_output_tokens"] or 0),
        speed_excluded_heavy_media_calls=int(row["speed_excluded_heavy_media_calls"] or 0),
        speed_excluded_short_calls=int(row["speed_excluded_short_calls"] or 0),
        p50_model_seconds=p50_model_seconds,
        p90_model_seconds=p90_model_seconds,
    )


def _new_timing_acc() -> list[int]:
    return [0, 0, 0, 0, 0, 0, 0, 0, 0]


def _accumulate_timing_row(
    acc: list[int],
    row: sqlite3.Row,
    *,
    output: int,
    durations: list[int] | None = None,
    include_heavy_media_speed: bool = False,
    include_short_calls_speed: bool = False,
) -> None:
    m_sec = row["model_seconds"]
    t_sec = row["tool_seconds"]
    w_sec = row["user_wait_seconds"]
    is_heavy = bool(row["has_heavy_media"])
    if m_sec is not None:
        m_val = int(m_sec)
        acc[0] += m_val
        acc[3] += 1
        if durations is not None:
            durations.append(m_val)
        if m_val > 0:
            acc[4] += output
            if not include_heavy_media_speed and is_heavy:
                acc[7] += 1
            elif not include_short_calls_speed and output < MIN_OUTPUT_TOKENS_FOR_SPEED:
                acc[8] += 1
            else:
                acc[5] += m_val
                acc[6] += output
    if t_sec is not None:
        acc[1] += int(t_sec)
    if w_sec is not None:
        acc[2] += int(w_sec)


def _timing_from_acc(acc: list[int], *, durations: Sequence[int] | None = None) -> TimingTotals:
    p50, p90 = _percentiles_from_durations(durations) if durations else (None, None)
    return TimingTotals(
        model_seconds=acc[0],
        tool_seconds=acc[1],
        user_wait_seconds=acc[2],
        timed_calls=acc[3],
        timed_output_tokens=acc[4],
        speed_model_seconds=acc[5],
        speed_output_tokens=acc[6],
        speed_excluded_heavy_media_calls=acc[7],
        speed_excluded_short_calls=acc[8],
        p50_model_seconds=p50,
        p90_model_seconds=p90,
    )


def sum_timings(
    items: Sequence[TimingTotals],
    *,
    p50_model_seconds: float | None = None,
    p90_model_seconds: float | None = None,
) -> TimingTotals:
    """Sum additive fields of `TimingTotals` (non-additive percentiles default to `None`)."""
    return TimingTotals(
        model_seconds=sum(t.model_seconds for t in items),
        tool_seconds=sum(t.tool_seconds for t in items),
        user_wait_seconds=sum(t.user_wait_seconds for t in items),
        timed_calls=sum(t.timed_calls for t in items),
        timed_output_tokens=sum(t.timed_output_tokens for t in items),
        speed_model_seconds=sum(t.speed_model_seconds for t in items),
        speed_output_tokens=sum(t.speed_output_tokens for t in items),
        speed_excluded_heavy_media_calls=sum(t.speed_excluded_heavy_media_calls for t in items),
        speed_excluded_short_calls=sum(t.speed_excluded_short_calls for t in items),
        p50_model_seconds=p50_model_seconds,
        p90_model_seconds=p90_model_seconds,
    )


def _totals_from_row(row: sqlite3.Row) -> TokenTotals:
    return TokenTotals(
        calls=int(row["calls"] or 0),
        uncached_input=int(row["uncached_input"] or 0),
        cache_read=int(row["cache_read"] or 0),
        output=int(row["output"] or 0),
    )


def sum_totals(items: list[TokenTotals]) -> TokenTotals:
    """Sum a sequence of `TokenTotals`."""
    return TokenTotals(
        calls=sum(t.calls for t in items),
        uncached_input=sum(t.uncached_input for t in items),
        cache_read=sum(t.cache_read for t in items),
        output=sum(t.output for t in items),
    )


def _accumulate_cost(acc: list[float], part: CostBreakdown) -> None:
    acc[0] += part.input_usd
    acc[1] += part.cache_read_usd
    acc[2] += part.output_usd
    acc[3] += part.priced_calls
    acc[4] += part.unpriced_calls


def _cost_from_acc(acc: list[float]) -> CostBreakdown:
    return CostBreakdown(
        input_usd=acc[0],
        cache_read_usd=acc[1],
        output_usd=acc[2],
        priced_calls=int(acc[3]),
        unpriced_calls=int(acc[4]),
    )


def _effective_pricing(pricing: PricingCatalog | None) -> PricingCatalog:
    return pricing if pricing is not None else PricingCatalog.bundled()


def query_by_day(
    conn: sqlite3.Connection,
    flt: QueryFilter,
    *,
    by_model: bool = False,
    pricing: PricingCatalog | None = None,
) -> list[DayRow]:
    """Aggregate token usage, estimated API cost, and timing by local calendar day (optionally by model)."""
    catalog = _effective_pricing(pricing)
    where_sql, params = _build_where(flt)
    timing_cols = _timing_row_sql(conn, "i")
    sql = f"""
        SELECT i.created_at, i.model,
               i.uncached_input_tokens, i.cache_read_tokens, i.output_tokens,
               {timing_cols}
        FROM invocations i
        JOIN conversations c ON c.conversation_id = i.conversation_id
        LEFT JOIN projects p ON p.project_id = c.project_id
        {where_sql}
    """  # noqa: S608

    buckets: dict[tuple[date, str | None], list[int]] = {}
    cost_buckets: dict[tuple[date, str | None], list[float]] = {}
    timing_buckets: dict[tuple[date, str | None], list[int]] = {}
    duration_buckets: dict[tuple[date, str | None], list[int]] = {}
    for row in conn.execute(sql, params):
        local_day = to_local_date(row["created_at"], flt.tz)
        model_str = str(row["model"])
        uncached = int(row["uncached_input_tokens"])
        cached = int(row["cache_read_tokens"])
        output = int(row["output_tokens"])
        key = (local_day, model_str if by_model else None)
        acc = buckets.get(key)
        if acc is None:
            buckets[key] = [1, uncached, cached, output]
            c_acc = [0.0, 0.0, 0.0, 0.0, 0.0]
            cost_buckets[key] = c_acc
            t_acc = _new_timing_acc()
            timing_buckets[key] = t_acc
            d_acc: list[int] = []
            duration_buckets[key] = d_acc
        else:
            acc[0] += 1
            acc[1] += uncached
            acc[2] += cached
            acc[3] += output
            c_acc = cost_buckets[key]
            t_acc = timing_buckets[key]
            d_acc = duration_buckets[key]
        _accumulate_cost(
            c_acc,
            catalog.estimate_tokens(model_str, calls=1, uncached_input=uncached, cache_read=cached, output=output),
        )
        _accumulate_timing_row(
            t_acc,
            row,
            output=output,
            durations=d_acc,
            include_heavy_media_speed=flt.include_heavy_media_speed,
            include_short_calls_speed=flt.include_short_calls_speed,
        )

    rows: list[DayRow] = []
    for (local_day, model_name), acc in sorted(
        buckets.items(),
        key=lambda item: (item[0][0], -(item[1][1] + item[1][2] + item[1][3]), item[0][1] or ""),
    ):
        rows.append(
            DayRow(
                day=local_day.isoformat(),
                weekday=local_day.strftime("%a"),
                model=model_name,
                totals=TokenTotals(calls=acc[0], uncached_input=acc[1], cache_read=acc[2], output=acc[3]),
                cost=_cost_from_acc(cost_buckets[(local_day, model_name)]),
                timing=_timing_from_acc(
                    timing_buckets[(local_day, model_name)],
                    durations=duration_buckets[(local_day, model_name)],
                ),
            ),
        )
    return rows


def query_by_model(
    conn: sqlite3.Connection,
    flt: QueryFilter,
    *,
    pricing: PricingCatalog | None = None,
) -> list[ModelRow]:
    """Aggregate token usage, estimated API cost, and timing grouped by model, sorted by total tokens descending."""
    catalog = _effective_pricing(pricing)
    where_sql, params = _build_where(flt)
    timing_agg = _timing_agg_sql(
        conn,
        "i",
        include_heavy_media_speed=flt.include_heavy_media_speed,
        include_short_calls_speed=flt.include_short_calls_speed,
    )
    sql = f"""
        SELECT i.model AS model,
               COUNT(*) AS calls,
               SUM(i.uncached_input_tokens) AS uncached_input,
               SUM(i.cache_read_tokens) AS cache_read,
               SUM(i.output_tokens) AS output,
               {timing_agg}
        FROM invocations i
        JOIN conversations c ON c.conversation_id = i.conversation_id
        LEFT JOIN projects p ON p.project_id = c.project_id
        {where_sql}
        GROUP BY i.model
        ORDER BY (SUM(i.uncached_input_tokens) + SUM(i.cache_read_tokens) + SUM(i.output_tokens)) DESC
    """  # noqa: S608
    raw_rows = conn.execute(sql, params).fetchall()
    if not raw_rows:
        return []
    pct_by_model = _query_grouped_percentiles(conn, group_expr="i.model", where_sql=where_sql, params=params)
    rows: list[ModelRow] = []
    for row in raw_rows:
        model_name = str(row["model"])
        totals = _totals_from_row(row)
        rate = catalog.resolve(model_name)
        cost = catalog.estimate_tokens(
            model_name,
            calls=totals.calls,
            uncached_input=totals.uncached_input,
            cache_read=totals.cache_read,
            output=totals.output,
        )
        p50, p90 = pct_by_model.get(model_name, (None, None))
        rows.append(
            ModelRow(
                model=model_name,
                totals=totals,
                cost=cost,
                matched_rate=rate,
                timing=_timing_from_row(row, p50_model_seconds=p50, p90_model_seconds=p90),
            ),
        )
    return rows


def query_by_project(
    conn: sqlite3.Connection,
    flt: QueryFilter,
    *,
    pricing: PricingCatalog | None = None,
) -> list[ProjectRow]:
    """Aggregate token usage, exact per-model API cost, and timing grouped by Antigravity project."""
    catalog = _effective_pricing(pricing)
    where_sql, params = _build_where(flt)
    pid_expr = effective_project_id_expr("c")
    pname_expr = effective_project_name_expr("c", "p")
    timing_agg = _timing_agg_sql(
        conn,
        "i",
        include_heavy_media_speed=flt.include_heavy_media_speed,
        include_short_calls_speed=flt.include_short_calls_speed,
    )
    sql = f"""
        SELECT {pid_expr} AS project_id,
               {pname_expr} AS project_name,
               COUNT(DISTINCT c.root_conversation_id) AS root_conversations,
               COUNT(DISTINCT CASE WHEN c.conversation_id != c.root_conversation_id
                                   THEN c.conversation_id END) AS subagents,
               COUNT(*) AS calls,
               SUM(i.uncached_input_tokens) AS uncached_input,
               SUM(i.cache_read_tokens) AS cache_read,
               SUM(i.output_tokens) AS output,
               {timing_agg}
        FROM invocations i
        JOIN conversations c ON c.conversation_id = i.conversation_id
        LEFT JOIN projects p ON p.project_id = c.project_id
        {where_sql}
        GROUP BY {pid_expr}, {pname_expr}
        ORDER BY (SUM(i.uncached_input_tokens) + SUM(i.cache_read_tokens) + SUM(i.output_tokens)) DESC
    """  # noqa: S608
    raw_rows = conn.execute(sql, params).fetchall()
    if not raw_rows:
        return []

    cost_by_project: dict[str, list[float]] = {}
    cost_sql = f"""
        SELECT {pid_expr} AS project_id,
               i.model AS model,
               COUNT(*) AS calls,
               SUM(i.uncached_input_tokens) AS uncached_input,
               SUM(i.cache_read_tokens) AS cache_read,
               SUM(i.output_tokens) AS output
        FROM invocations i
        JOIN conversations c ON c.conversation_id = i.conversation_id
        LEFT JOIN projects p ON p.project_id = c.project_id
        {where_sql}
        GROUP BY {pid_expr}, i.model
    """  # noqa: S608
    for crow in conn.execute(cost_sql, params):
        pid = str(crow["project_id"])
        acc = cost_by_project.setdefault(pid, [0.0, 0.0, 0.0, 0.0, 0.0])
        _accumulate_cost(
            acc,
            catalog.estimate_tokens(
                str(crow["model"]),
                calls=int(crow["calls"] or 0),
                uncached_input=int(crow["uncached_input"] or 0),
                cache_read=int(crow["cache_read"] or 0),
                output=int(crow["output"] or 0),
            ),
        )

    pct_by_project = _query_grouped_percentiles(conn, group_expr=pid_expr, where_sql=where_sql, params=params)

    return [
        ProjectRow(
            project_id=str(row["project_id"]),
            project_name=str(row["project_name"]),
            root_conversations=int(row["root_conversations"]),
            subagents=int(row["subagents"]),
            totals=_totals_from_row(row),
            cost=(
                _cost_from_acc(cost_by_project[str(row["project_id"])])
                if str(row["project_id"]) in cost_by_project
                else CostBreakdown()
            ),
            timing=_timing_from_row(
                row,
                p50_model_seconds=pct_by_project.get(str(row["project_id"]), (None, None))[0],
                p90_model_seconds=pct_by_project.get(str(row["project_id"]), (None, None))[1],
            ),
        )
        for row in raw_rows
    ]


def query_by_conversation(
    conn: sqlite3.Connection,
    flt: QueryFilter,
    *,
    rollup_subagents: bool = True,
    limit: int = 25,
    sort_by: SortOrder = "total",
    pricing: PricingCatalog | None = None,
) -> list[ConversationRow]:
    """Aggregate token usage, API cost, and timing per conversation (rolling up subagents into root by default)."""
    catalog = _effective_pricing(pricing)
    where_sql, params = _build_where(flt)
    has_timings = has_invocation_timing_columns(conn)
    timing_agg = _timing_agg_sql(
        conn,
        "i",
        include_heavy_media_speed=flt.include_heavy_media_speed,
        include_short_calls_speed=flt.include_short_calls_speed,
    )

    order_expr = {
        "total": "(SUM(i.uncached_input_tokens) + SUM(i.cache_read_tokens) + SUM(i.output_tokens)) DESC",
        "recent": "MAX(i.created_at) DESC",
        "output": "SUM(i.output_tokens) DESC",
        "uncached": "SUM(i.uncached_input_tokens) DESC",
        "time": "COALESCE(SUM(i.model_seconds), 0) DESC" if has_timings else "MAX(i.created_at) DESC",
    }[sort_by]

    limit_sql = "LIMIT ?" if limit > 0 else ""
    query_params: list[object] = list(params)
    if limit > 0:
        query_params.append(limit)

    if rollup_subagents:
        pname_expr = (
            f"COALESCE(rp.name, rc.project_name, p.name, c.project_name, "
            f"CASE WHEN COALESCE(rc.project_id, c.project_id) = '{NO_PROJECT_ID}' THEN '{NO_PROJECT_NAME}' "
            f"ELSE '{UNKNOWN_PROJECT_NAME}' END)"
        )
        sql = f"""
            SELECT c.root_conversation_id AS conv_id,
                   c.root_conversation_id AS root_id,
                   0 AS is_subagent,
                   COUNT(DISTINCT CASE WHEN c.conversation_id != c.root_conversation_id
                                       THEN c.conversation_id END) AS subagent_count,
                   {pname_expr} AS project_name,
                   COALESCE(rc.title, MAX(c.title), '(untitled)') AS title,
                   MAX(i.created_at) AS last_seen_at,
                   COUNT(*) AS calls,
                   SUM(i.uncached_input_tokens) AS uncached_input,
                   SUM(i.cache_read_tokens) AS cache_read,
                   SUM(i.output_tokens) AS output,
                   {timing_agg}
            FROM invocations i
            JOIN conversations c ON c.conversation_id = i.conversation_id
            LEFT JOIN projects p ON p.project_id = c.project_id
            LEFT JOIN conversations rc ON rc.conversation_id = c.root_conversation_id
            LEFT JOIN projects rp ON rp.project_id = rc.project_id
            {where_sql}
            GROUP BY c.root_conversation_id
            ORDER BY {order_expr}
            {limit_sql}
        """  # noqa: S608
    else:
        pname_expr = effective_project_name_expr("c", "p")
        sql = f"""
            SELECT c.conversation_id AS conv_id,
                   c.root_conversation_id AS root_id,
                   c.is_subagent AS is_subagent,
                   0 AS subagent_count,
                   {pname_expr} AS project_name,
                   COALESCE(c.title, '(untitled)') AS title,
                   MAX(i.created_at) AS last_seen_at,
                   COUNT(*) AS calls,
                   SUM(i.uncached_input_tokens) AS uncached_input,
                   SUM(i.cache_read_tokens) AS cache_read,
                   SUM(i.output_tokens) AS output,
                   {timing_agg}
            FROM invocations i
            JOIN conversations c ON c.conversation_id = i.conversation_id
            LEFT JOIN projects p ON p.project_id = c.project_id
            {where_sql}
            GROUP BY c.conversation_id
            ORDER BY {order_expr}
            {limit_sql}
        """  # noqa: S608

    raw_rows = conn.execute(sql, query_params).fetchall()
    if not raw_rows:
        return []

    conv_ids = [str(row["conv_id"]) for row in raw_rows]
    key_col = "c.root_conversation_id" if rollup_subagents else "c.conversation_id"
    placeholders = ",".join("?" for _ in conv_ids)
    in_clause = f"{key_col} IN ({placeholders})"
    cost_where = f"{where_sql} AND {in_clause}" if where_sql else f"WHERE {in_clause}"
    cost_params: list[object] = [*params, *conv_ids]
    cost_sql = f"""
        SELECT {key_col} AS conv_id,
               i.model AS model,
               COUNT(*) AS calls,
               SUM(i.uncached_input_tokens) AS uncached_input,
               SUM(i.cache_read_tokens) AS cache_read,
               SUM(i.output_tokens) AS output
        FROM invocations i
        JOIN conversations c ON c.conversation_id = i.conversation_id
        LEFT JOIN projects p ON p.project_id = c.project_id
        {cost_where}
        GROUP BY {key_col}, i.model
    """  # noqa: S608
    cost_by_conv: dict[str, list[float]] = {}
    for crow in conn.execute(cost_sql, cost_params):
        cid = str(crow["conv_id"])
        acc = cost_by_conv.setdefault(cid, [0.0, 0.0, 0.0, 0.0, 0.0])
        _accumulate_cost(
            acc,
            catalog.estimate_tokens(
                str(crow["model"]),
                calls=int(crow["calls"] or 0),
                uncached_input=int(crow["uncached_input"] or 0),
                cache_read=int(crow["cache_read"] or 0),
                output=int(crow["output"] or 0),
            ),
        )

    pct_by_conv = _query_grouped_percentiles(conn, group_expr=key_col, where_sql=cost_where, params=cost_params)

    return [
        ConversationRow(
            conversation_id=str(row["conv_id"]),
            root_conversation_id=str(row["root_id"]),
            is_subagent=bool(row["is_subagent"]),
            subagent_count=int(row["subagent_count"]),
            project_name=str(row["project_name"]),
            title=str(row["title"]),
            last_seen_at=str(row["last_seen_at"]) if row["last_seen_at"] else None,
            totals=_totals_from_row(row),
            cost=(
                _cost_from_acc(cost_by_conv[str(row["conv_id"])])
                if str(row["conv_id"]) in cost_by_conv
                else CostBreakdown()
            ),
            timing=_timing_from_row(
                row,
                p50_model_seconds=pct_by_conv.get(str(row["conv_id"]), (None, None))[0],
                p90_model_seconds=pct_by_conv.get(str(row["conv_id"]), (None, None))[1],
            ),
        )
        for row in raw_rows
    ]


def query_summary(
    conn: sqlite3.Connection,
    flt: QueryFilter,
    *,
    top_n: int = 5,
    pricing: PricingCatalog | None = None,
) -> SummaryData:
    """Compute top-level dashboard totals alongside top models, projects, timing, and estimated API cost."""
    catalog = _effective_pricing(pricing)
    where_sql, params = _build_where(flt)
    pid_expr = effective_project_id_expr("c")
    timing_agg = _timing_agg_sql(
        conn,
        "i",
        include_heavy_media_speed=flt.include_heavy_media_speed,
        include_short_calls_speed=flt.include_short_calls_speed,
    )
    sql = f"""
        SELECT COUNT(*) AS calls,
               COALESCE(SUM(i.uncached_input_tokens), 0) AS uncached_input,
               COALESCE(SUM(i.cache_read_tokens), 0) AS cache_read,
               COALESCE(SUM(i.output_tokens), 0) AS output,
               {timing_agg},
               COUNT(DISTINCT c.root_conversation_id) AS root_conversations,
               COUNT(DISTINCT CASE WHEN c.conversation_id != c.root_conversation_id
                                   THEN c.conversation_id END) AS subagents,
               COUNT(DISTINCT i.model) AS distinct_models,
               COUNT(DISTINCT {pid_expr}) AS distinct_projects,
               MIN(i.created_at) AS earliest_at,
               MAX(i.created_at) AS latest_at
        FROM invocations i
        JOIN conversations c ON c.conversation_id = i.conversation_id
        LEFT JOIN projects p ON p.project_id = c.project_id
        {where_sql}
    """  # noqa: S608
    row = conn.execute(sql, params).fetchone()
    totals = _totals_from_row(row)
    p50, p90 = _query_overall_percentiles(conn, where_sql=where_sql, params=params)
    timing = _timing_from_row(row, p50_model_seconds=p50, p90_model_seconds=p90)
    all_models = query_by_model(conn, flt, pricing=catalog)
    summary_cost = sum_costs([m.cost for m in all_models])
    top_models = tuple(all_models[:top_n])
    top_projects = tuple(query_by_project(conn, flt, pricing=catalog)[:top_n])

    return SummaryData(
        totals=totals,
        root_conversations=int(row["root_conversations"] or 0),
        subagents=int(row["subagents"] or 0),
        distinct_models=int(row["distinct_models"] or 0),
        distinct_projects=int(row["distinct_projects"] or 0),
        earliest_at=str(row["earliest_at"]) if row["earliest_at"] else None,
        latest_at=str(row["latest_at"]) if row["latest_at"] else None,
        top_models=top_models,
        top_projects=top_projects,
        cost=summary_cost,
        timing=timing,
    )


def _query_subagent_rows(
    conn: sqlite3.Connection,
    *,
    root_id: str,
    conv_id: str,
    project_name: str,
    catalog: PricingCatalog,
    include_heavy_media_speed: bool = False,
    include_short_calls_speed: bool = False,
) -> list[ConversationRow]:
    timing_agg = _timing_agg_sql(
        conn,
        "i",
        include_heavy_media_speed=include_heavy_media_speed,
        include_short_calls_speed=include_short_calls_speed,
    )
    raw_subs = conn.execute(
        f"""
        SELECT c.conversation_id, c.root_conversation_id,
               COALESCE(c.title, '(subagent)') AS title,
               MAX(i.created_at) AS last_seen_at,
               COUNT(*) AS calls,
               SUM(i.uncached_input_tokens) AS uncached_input,
               SUM(i.cache_read_tokens) AS cache_read,
               SUM(i.output_tokens) AS output,
               {timing_agg}
        FROM invocations i
        JOIN conversations c ON c.conversation_id = i.conversation_id
        WHERE c.root_conversation_id = ? AND c.conversation_id != ?
        GROUP BY c.conversation_id
        ORDER BY (SUM(i.uncached_input_tokens) + SUM(i.cache_read_tokens) + SUM(i.output_tokens)) DESC
        """,  # noqa: S608
        (root_id, conv_id),
    ).fetchall()
    if not raw_subs:
        return []

    sub_costs: dict[str, list[float]] = {}
    for crow in conn.execute(
        """
        SELECT c.conversation_id, i.model,
               COUNT(*) AS calls,
               SUM(i.uncached_input_tokens) AS uncached_input,
               SUM(i.cache_read_tokens) AS cache_read,
               SUM(i.output_tokens) AS output
        FROM invocations i
        JOIN conversations c ON c.conversation_id = i.conversation_id
        WHERE c.root_conversation_id = ? AND c.conversation_id != ?
        GROUP BY c.conversation_id, i.model
        """,
        (root_id, conv_id),
    ):
        scid = str(crow["conversation_id"])
        c_acc = sub_costs.setdefault(scid, [0.0, 0.0, 0.0, 0.0, 0.0])
        _accumulate_cost(
            c_acc,
            catalog.estimate_tokens(
                str(crow["model"]),
                calls=int(crow["calls"] or 0),
                uncached_input=int(crow["uncached_input"] or 0),
                cache_read=int(crow["cache_read"] or 0),
                output=int(crow["output"] or 0),
            ),
        )

    sub_pcts: dict[str, tuple[float | None, float | None]] = {}
    if has_invocation_timing_columns(conn):
        sub_durs: dict[str, list[int]] = {}
        for drow in conn.execute(
            """
            SELECT c.conversation_id AS grp, i.model_seconds AS sec
            FROM invocations i
            JOIN conversations c ON c.conversation_id = i.conversation_id
            WHERE c.root_conversation_id = ? AND c.conversation_id != ? AND i.model_seconds IS NOT NULL
            """,
            (root_id, conv_id),
        ):
            sub_durs.setdefault(str(drow["grp"]), []).append(int(drow["sec"]))
        sub_pcts = {grp: _percentiles_from_durations(vals) for grp, vals in sub_durs.items()}

    return [
        ConversationRow(
            conversation_id=str(r["conversation_id"]),
            root_conversation_id=str(r["root_conversation_id"]),
            is_subagent=True,
            subagent_count=0,
            project_name=project_name,
            title=str(r["title"]),
            last_seen_at=str(r["last_seen_at"]) if r["last_seen_at"] else None,
            totals=_totals_from_row(r),
            cost=(
                _cost_from_acc(sub_costs[str(r["conversation_id"])])
                if str(r["conversation_id"]) in sub_costs
                else CostBreakdown()
            ),
            timing=_timing_from_row(
                r,
                p50_model_seconds=sub_pcts.get(str(r["conversation_id"]), (None, None))[0],
                p90_model_seconds=sub_pcts.get(str(r["conversation_id"]), (None, None))[1],
            ),
        )
        for r in raw_subs
    ]


def _query_conversation_day_and_durations(
    conn: sqlite3.Connection,
    *,
    scope_clause: str,
    scope_param: str,
    tz: tzinfo,
    catalog: PricingCatalog,
    include_heavy_media_speed: bool,
    include_short_calls_speed: bool,
) -> tuple[list[DayRow], dict[str, list[int]], list[int]]:
    timing_cols = _timing_row_sql(conn, "i")
    day_buckets: dict[date, list[int]] = {}
    day_cost_buckets: dict[date, list[float]] = {}
    day_timing_buckets: dict[date, list[int]] = {}
    day_duration_buckets: dict[date, list[int]] = {}
    model_duration_buckets: dict[str, list[int]] = {}
    all_durations: list[int] = []
    for r in conn.execute(
        f"""
        SELECT i.created_at, i.model, i.uncached_input_tokens, i.cache_read_tokens, i.output_tokens,
               {timing_cols}
        FROM invocations i
        JOIN conversations c ON c.conversation_id = i.conversation_id
        WHERE {scope_clause}
        """,  # noqa: S608
        (scope_param,),
    ):
        local_day = to_local_date(r["created_at"], tz)
        model_str = str(r["model"])
        uncached = int(r["uncached_input_tokens"])
        cached = int(r["cache_read_tokens"])
        output = int(r["output_tokens"])
        acc = day_buckets.setdefault(local_day, [0, 0, 0, 0])
        acc[0] += 1
        acc[1] += uncached
        acc[2] += cached
        acc[3] += output
        c_acc = day_cost_buckets.setdefault(local_day, [0.0, 0.0, 0.0, 0.0, 0.0])
        _accumulate_cost(
            c_acc,
            catalog.estimate_tokens(
                model_str,
                calls=1,
                uncached_input=uncached,
                cache_read=cached,
                output=output,
            ),
        )
        t_acc = day_timing_buckets.setdefault(local_day, _new_timing_acc())
        d_acc = day_duration_buckets.setdefault(local_day, [])
        _accumulate_timing_row(
            t_acc,
            r,
            output=output,
            durations=d_acc,
            include_heavy_media_speed=include_heavy_media_speed,
            include_short_calls_speed=include_short_calls_speed,
        )
        if r["model_seconds"] is not None:
            m_sec = int(r["model_seconds"])
            all_durations.append(m_sec)
            model_duration_buckets.setdefault(model_str, []).append(m_sec)

    day_rows = [
        DayRow(
            day=d.isoformat(),
            weekday=d.strftime("%a"),
            model=None,
            totals=TokenTotals(calls=acc[0], uncached_input=acc[1], cache_read=acc[2], output=acc[3]),
            cost=_cost_from_acc(day_cost_buckets[d]),
            timing=_timing_from_acc(day_timing_buckets[d], durations=day_duration_buckets[d]),
        )
        for d, acc in sorted(day_buckets.items())
    ]
    return day_rows, model_duration_buckets, all_durations


def query_conversation_detail(
    conn: sqlite3.Connection,
    id_or_prefix: str,
    *,
    tz: tzinfo,
    rollup_subagents: bool = True,
    pricing: PricingCatalog | None = None,
    include_heavy_media_speed: bool = False,
    include_short_calls_speed: bool = False,
) -> ConversationDetail:
    """Return full token and cost breakdown for a conversation matched by exact ID or unambiguous prefix."""
    catalog = _effective_pricing(pricing)
    needle = id_or_prefix.strip()
    if not needle:
        raise ValidationError("Conversation ID or prefix must not be empty.")

    matches = conn.execute(
        """
        SELECT c.conversation_id, c.root_conversation_id, c.is_subagent,
               COALESCE(c.project_id, ?) AS project_id,
               COALESCE(p.name, c.project_name,
                   CASE WHEN c.project_id = ? THEN ? ELSE ? END) AS project_name,
               COALESCE(c.title, '(untitled)') AS title,
               c.source_app, c.first_seen_at, c.last_seen_at
        FROM conversations c
        LEFT JOIN projects p ON p.project_id = c.project_id
        WHERE c.conversation_id = ? OR c.conversation_id LIKE ? ESCAPE '\\'
        ORDER BY c.last_seen_at DESC
        LIMIT 10
        """,
        (UNKNOWN_PROJECT_ID, NO_PROJECT_ID, NO_PROJECT_NAME, UNKNOWN_PROJECT_NAME, needle, f"{_escape_like(needle)}%"),
    ).fetchall()

    exact = [m for m in matches if m["conversation_id"] == needle]
    if exact:
        target = exact[0]
    elif not matches:
        raise NotFoundError(f"No conversation matching {needle!r}.")
    elif len(matches) > 1:
        preview = ", ".join(m["conversation_id"][:12] for m in matches[:5])
        raise ValidationError(f"Ambiguous prefix {needle!r} matched multiple conversations: {preview}")
    else:
        target = matches[0]

    conv_id = str(target["conversation_id"])
    root_id = str(target["root_conversation_id"])
    is_subagent = bool(target["is_subagent"])

    include_children = rollup_subagents and not is_subagent
    scope_clause = "c.root_conversation_id = ?" if include_children else "c.conversation_id = ?"
    scope_param = root_id if include_children else conv_id

    timing_agg = _timing_agg_sql(
        conn,
        "i",
        include_heavy_media_speed=include_heavy_media_speed,
        include_short_calls_speed=include_short_calls_speed,
    )

    total_row = conn.execute(
        f"""
        SELECT COUNT(*) AS calls,
               COALESCE(SUM(i.uncached_input_tokens), 0) AS uncached_input,
               COALESCE(SUM(i.cache_read_tokens), 0) AS cache_read,
               COALESCE(SUM(i.output_tokens), 0) AS output,
               {timing_agg}
        FROM invocations i
        JOIN conversations c ON c.conversation_id = i.conversation_id
        WHERE {scope_clause}
        """,  # noqa: S608
        (scope_param,),
    ).fetchone()

    day_rows, model_duration_buckets, all_durations = _query_conversation_day_and_durations(
        conn,
        scope_clause=scope_clause,
        scope_param=scope_param,
        tz=tz,
        catalog=catalog,
        include_heavy_media_speed=include_heavy_media_speed,
        include_short_calls_speed=include_short_calls_speed,
    )

    model_rows: list[ModelRow] = []
    for r in conn.execute(
        f"""
        SELECT i.model AS model,
               COUNT(*) AS calls,
               SUM(i.uncached_input_tokens) AS uncached_input,
               SUM(i.cache_read_tokens) AS cache_read,
               SUM(i.output_tokens) AS output,
               {timing_agg}
        FROM invocations i
        JOIN conversations c ON c.conversation_id = i.conversation_id
        WHERE {scope_clause}
        GROUP BY i.model
        ORDER BY (SUM(i.uncached_input_tokens) + SUM(i.cache_read_tokens) + SUM(i.output_tokens)) DESC
        """,  # noqa: S608
        (scope_param,),
    ):
        model_name = str(r["model"])
        m_totals = _totals_from_row(r)
        m_rate = catalog.resolve(model_name)
        m_cost = catalog.estimate_tokens(
            model_name,
            calls=m_totals.calls,
            uncached_input=m_totals.uncached_input,
            cache_read=m_totals.cache_read,
            output=m_totals.output,
        )
        m_p50, m_p90 = _percentiles_from_durations(model_duration_buckets.get(model_name, ()))
        model_rows.append(
            ModelRow(
                model=model_name,
                totals=m_totals,
                cost=m_cost,
                matched_rate=m_rate,
                timing=_timing_from_row(r, p50_model_seconds=m_p50, p90_model_seconds=m_p90),
            ),
        )

    total_cost = sum_costs([m.cost for m in model_rows])
    total_p50, total_p90 = _percentiles_from_durations(all_durations)

    subagent_rows = (
        _query_subagent_rows(
            conn,
            root_id=root_id,
            conv_id=conv_id,
            project_name=str(target["project_name"]),
            catalog=catalog,
            include_heavy_media_speed=include_heavy_media_speed,
            include_short_calls_speed=include_short_calls_speed,
        )
        if include_children
        else []
    )

    return ConversationDetail(
        conversation_id=conv_id,
        root_conversation_id=root_id,
        is_subagent=is_subagent,
        project_id=str(target["project_id"]),
        project_name=str(target["project_name"]),
        title=str(target["title"]),
        source_app=str(target["source_app"]),
        first_seen_at=str(target["first_seen_at"]) if target["first_seen_at"] else None,
        last_seen_at=str(target["last_seen_at"]) if target["last_seen_at"] else None,
        rollup_subagents=include_children,
        totals=_totals_from_row(total_row),
        by_model=tuple(model_rows),
        by_day=tuple(day_rows),
        subagents=tuple(subagent_rows),
        cost=total_cost,
        timing=_timing_from_row(total_row, p50_model_seconds=total_p50, p90_model_seconds=total_p90),
    )


_HOOK_COMMAND_MARKERS = ("agy-tokens", "run-hook.sh", "run-hook.cmd")


def _find_agy_stop_hook_command(hooks_file: Path) -> str | None:
    if not hooks_file.is_file():
        return None
    try:
        data = json.loads(hooks_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    for hook_cfg in data.values():
        if not isinstance(hook_cfg, dict) or hook_cfg.get("enabled") is False:
            continue
        stop_handlers = hook_cfg.get("Stop")
        if not isinstance(stop_handlers, list):
            continue
        for handler in stop_handlers:
            if isinstance(handler, dict):
                cmd = handler.get("command")
                if isinstance(cmd, str) and any(marker in cmd for marker in _HOOK_COMMAND_MARKERS):
                    return cmd.strip()
    return None


def _discover_plugin_hooks_files(config_dir: Path) -> list[Path]:
    candidates: list[Path] = []
    plugins_dir = config_dir / "plugins"
    if plugins_dir.is_dir():
        candidates.extend(sorted(plugins_dir.glob("*/hooks.json")))

    plugins_json = config_dir / "plugins.json"
    if plugins_json.is_file():
        try:
            manifest = json.loads(plugins_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest = {}
        entries = manifest.get("entries") if isinstance(manifest, dict) else None
        if isinstance(entries, list):
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                raw_path = entry.get("path")
                if not isinstance(raw_path, str) or not raw_path.strip():
                    continue
                base = Path(raw_path.strip()).expanduser()
                include_only = entry.get("include_only")
                if isinstance(include_only, list) and include_only:
                    candidates.extend(
                        base / item.strip() / "hooks.json"
                        for item in include_only
                        if isinstance(item, str) and item.strip()
                    )
                elif base.is_dir():
                    candidates.extend(sorted(base.glob("*/hooks.json")))
    return candidates


def _inspect_hook_warning(hooks_file: Path, command: str, *, platform_name: str | None = None) -> str | None:
    active_platform = platform_name if platform_name is not None else sys.platform
    if active_platform == "win32" and "run-hook.sh" in command.lower():
        return "uses POSIX run-hook.sh on Windows; run `agy-tokens plugin install` to configure .cmd"

    expanded_cmd = command.replace("${PLUGIN_ROOT}", str(hooks_file.parent))
    if expanded_cmd.lower().startswith(("bash ", "sh ", "cmd ")):
        return None

    looks_like_path = (
        "/" in expanded_cmd or "\\" in expanded_cmd or expanded_cmd.lower().endswith((".sh", ".cmd", ".bat"))
    )
    if not looks_like_path:
        return None

    candidate = Path(expanded_cmd.replace("\\", os.sep)).expanduser()
    script_path = candidate if candidate.is_absolute() else (hooks_file.parent / candidate)
    if not script_path.is_file():
        return f"hook script not found: {script_path}"
    if active_platform != "win32" and not os.access(script_path, os.X_OK):
        return f"hook script is not executable: {script_path}"
    return None


def _find_configured_hook(hooks_file: Path) -> tuple[Path, str] | None:
    cmd = _find_agy_stop_hook_command(hooks_file)
    if cmd is not None:
        return hooks_file, cmd
    for candidate in _discover_plugin_hooks_files(hooks_file.parent):
        plugin_cmd = _find_agy_stop_hook_command(candidate)
        if plugin_cmd is not None:
            return candidate, plugin_cmd
    return None


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def query_db_info(db_path: Path, hooks_file: Path, conn: sqlite3.Connection | None) -> DbInfo:
    """Inspect database statistics and Stop hook configuration (global or plugin)."""
    db_exists = db_path.is_file()
    db_size = db_path.stat().st_size if db_exists else 0
    matched = _find_configured_hook(hooks_file)
    hook_ok = matched is not None
    effective_hooks_file = matched[0] if matched is not None else hooks_file
    hook_warning = _inspect_hook_warning(matched[0], matched[1]) if matched is not None else None

    if conn is None:
        return DbInfo(
            db_path=db_path,
            db_exists=db_exists,
            db_size_bytes=db_size,
            invocations=0,
            root_conversations=0,
            subagents=0,
            projects=0,
            earliest_at=None,
            latest_at=None,
            hooks_file=effective_hooks_file,
            hook_configured=hook_ok,
            hook_warning=hook_warning,
        )

    inv_row = conn.execute(
        "SELECT COUNT(*) AS cnt, MIN(created_at) AS earliest, MAX(created_at) AS latest FROM invocations",
    ).fetchone()
    conv_row = conn.execute(
        """
        SELECT COUNT(DISTINCT root_conversation_id) AS roots,
               COUNT(DISTINCT CASE WHEN conversation_id != root_conversation_id THEN conversation_id END) AS subs
        FROM conversations
        """,
    ).fetchone()
    proj_row = conn.execute("SELECT COUNT(*) AS cnt FROM projects").fetchone()

    quota_cycles = 0
    quota_snapshots = 0
    if _table_exists(conn, "quota_cycles"):
        quota_cycles = int(conn.execute("SELECT COUNT(*) AS cnt FROM quota_cycles").fetchone()["cnt"])
    if _table_exists(conn, "quota_snapshots"):
        quota_snapshots = int(conn.execute("SELECT COUNT(*) AS cnt FROM quota_snapshots").fetchone()["cnt"])
    quota_poll_status = load_quota_poll_status(conn)
    remote_sync_status = load_remote_sync_status(conn) if _table_exists(conn, "schema_meta") else RemoteSyncStatus()

    return DbInfo(
        db_path=db_path,
        db_exists=db_exists,
        db_size_bytes=db_size,
        invocations=int(inv_row["cnt"]),
        root_conversations=int(conv_row["roots"]),
        subagents=int(conv_row["subs"]),
        projects=int(proj_row["cnt"]),
        earliest_at=str(inv_row["earliest"]) if inv_row["earliest"] else None,
        latest_at=str(inv_row["latest"]) if inv_row["latest"] else None,
        hooks_file=effective_hooks_file,
        hook_configured=hook_ok,
        hook_warning=hook_warning,
        quota_cycles=quota_cycles,
        quota_snapshots=quota_snapshots,
        quota_poll_status=quota_poll_status,
        remote_sync_status=remote_sync_status,
    )


@dataclass(frozen=True, slots=True)
class _CycleSegment:
    """Internal autonomous cycle segment derived from a `quota_cycles` row and its snapshots."""

    window_start: str
    reset_time: str
    scheduled_reset_time: str
    first_sampled_at: str
    last_sampled_at: str
    first_remaining_fraction: float
    last_remaining_fraction: float
    min_remaining_fraction: float
    exhausted_at: str | None
    sample_count: int
    reset_early: bool
    points: tuple[QuotaBurndownPoint, ...]


def _find_unscheduled_reset_boundary(
    *,
    prev_sampled_at: str,
    curr_sampled_at: str,
    curr_remaining_fraction: float,
    group_inv_timestamps: Sequence[str],
) -> str:
    """Choose the split boundary in `(prev_sampled_at, curr_sampled_at]` for an unscheduled reset jump."""
    if curr_remaining_fraction >= _QUOTA_EXACT_FULL_THRESHOLD:
        return curr_sampled_at

    in_gap = [ts for ts in group_inv_timestamps if prev_sampled_at < ts <= curr_sampled_at]
    if not in_gap:
        return curr_sampled_at

    # Place the split at the first invocation after the largest inactivity gap.
    anchors = [prev_sampled_at, *in_gap]
    best_idx = 0
    best_gap = -1.0
    prev_dt = parse_utc_timestamp(anchors[0])
    for idx in range(1, len(anchors)):
        cur_dt = parse_utc_timestamp(anchors[idx])
        gap = (cur_dt - prev_dt).total_seconds()
        if gap >= best_gap:
            best_gap = gap
            best_idx = idx - 1
        prev_dt = cur_dt
    return in_gap[best_idx]


def _find_reset_jump_indices(
    snapshots: Sequence[QuotaBurndownPoint],
    *,
    scheduled_reset: str,
) -> list[int]:
    """Return indices where consecutive snapshots show an unscheduled mid-cycle reset jump."""
    indices: list[int] = []
    for idx in range(1, len(snapshots)):
        prev_pt = snapshots[idx - 1]
        curr_pt = snapshots[idx]
        if prev_pt.sampled_at < curr_pt.sampled_at < scheduled_reset and is_unscheduled_quota_reset_jump(
            prev_pt.remaining_fraction, curr_pt.remaining_fraction
        ):
            indices.append(idx)
    return indices


def _segment_quota_cycle(
    cycle_row: sqlite3.Row,
    snapshots: Sequence[QuotaBurndownPoint],
    *,
    group_inv_timestamps: Sequence[str],
) -> list[_CycleSegment]:
    """Split a raw `quota_cycles` row into autonomous segments on unscheduled mid-cycle resets."""
    orig_start = str(cycle_row["window_start"])
    scheduled_reset = str(cycle_row["reset_time"])
    row_last_at = str(cycle_row["last_sampled_at"])
    row_last_rem = float(cycle_row["last_remaining_fraction"])

    split_indices = _find_reset_jump_indices(snapshots, scheduled_reset=scheduled_reset)
    if not split_indices:
        return [
            _CycleSegment(
                window_start=orig_start,
                reset_time=scheduled_reset,
                scheduled_reset_time=scheduled_reset,
                first_sampled_at=str(cycle_row["first_sampled_at"]),
                last_sampled_at=row_last_at,
                first_remaining_fraction=float(cycle_row["first_remaining_fraction"]),
                last_remaining_fraction=row_last_rem,
                min_remaining_fraction=float(cycle_row["min_remaining_fraction"]),
                exhausted_at=str(cycle_row["exhausted_at"]) if cycle_row["exhausted_at"] else None,
                sample_count=int(cycle_row["sample_count"]),
                reset_early=False,
                points=tuple(snapshots),
            ),
        ]

    split_times = [
        _find_unscheduled_reset_boundary(
            prev_sampled_at=snapshots[idx - 1].sampled_at,
            curr_sampled_at=snapshots[idx].sampled_at,
            curr_remaining_fraction=snapshots[idx].remaining_fraction,
            group_inv_timestamps=group_inv_timestamps,
        )
        for idx in split_indices
    ]
    boundaries = [0, *split_indices, len(snapshots)]
    num_segments = len(boundaries) - 1
    segments: list[_CycleSegment] = []
    for seg_idx in range(num_segments):
        seg_pts = tuple(snapshots[boundaries[seg_idx] : boundaries[seg_idx + 1]])
        is_last = seg_idx == num_segments - 1
        seg_start = orig_start if seg_idx == 0 else split_times[seg_idx - 1]
        seg_end = scheduled_reset if is_last else split_times[seg_idx]
        last_at = seg_pts[-1].sampled_at
        last_rem = seg_pts[-1].remaining_fraction
        sample_count = len(seg_pts)
        if is_last and row_last_at > last_at:
            last_at = row_last_at
            last_rem = row_last_rem
            sample_count += 1
        min_rem = min(*(p.remaining_fraction for p in seg_pts), last_rem)
        exhausted_at = next((p.sampled_at for p in seg_pts if p.remaining_fraction <= QUOTA_EXHAUSTED_EPS), None)
        if exhausted_at is None and last_rem <= QUOTA_EXHAUSTED_EPS:
            exhausted_at = last_at
        segments.append(
            _CycleSegment(
                window_start=seg_start,
                reset_time=seg_end,
                scheduled_reset_time=scheduled_reset,
                first_sampled_at=seg_pts[0].sampled_at,
                last_sampled_at=last_at,
                first_remaining_fraction=seg_pts[0].remaining_fraction,
                last_remaining_fraction=last_rem,
                min_remaining_fraction=min_rem,
                exhausted_at=exhausted_at,
                sample_count=sample_count,
                reset_early=not is_last,
                points=seg_pts,
            ),
        )
    return segments


def _load_cycle_snapshots_map(
    conn: sqlite3.Connection,
    cycle_keys: Sequence[tuple[str, str]],
) -> dict[tuple[str, str], list[QuotaBurndownPoint]]:
    """Batch-load ordered `quota_snapshots` grouped by `(bucket_id, reset_time)`."""
    if not cycle_keys or not _table_exists(conn, "quota_snapshots"):
        return {}
    buckets = sorted({bid for bid, _ in cycle_keys})
    resets = sorted({rt for _, rt in cycle_keys})
    b_ph = ",".join("?" for _ in buckets)
    r_ph = ",".join("?" for _ in resets)
    wanted = set(cycle_keys)
    mapping: dict[tuple[str, str], list[QuotaBurndownPoint]] = {}
    for row in conn.execute(
        f"""
        SELECT bucket_id, reset_time, sampled_at, remaining_fraction
        FROM quota_snapshots
        WHERE bucket_id IN ({b_ph}) AND reset_time IN ({r_ph})
        ORDER BY sampled_at ASC, id ASC
        """,  # noqa: S608
        (*buckets, *resets),
    ):
        key = (str(row["bucket_id"]), str(row["reset_time"]))
        if key in wanted:
            mapping.setdefault(key, []).append(
                QuotaBurndownPoint(
                    sampled_at=str(row["sampled_at"]),
                    remaining_fraction=float(row["remaining_fraction"]),
                ),
            )
    return mapping


def _compute_cycle_status(
    *,
    reset_time: str,
    last_remaining_fraction: float,
    min_remaining_fraction: float,
    exhausted_at: str | None,
    last_sampled_at: str,
    now_dt: datetime,
    reset_early: bool = False,
    scheduled_reset_time: str | None = None,
) -> tuple[QuotaCycleStatus, int | None]:
    reset_dt = parse_utc_timestamp(reset_time)
    if reset_early:
        if exhausted_at is not None or min_remaining_fraction <= QUOTA_EXHAUSTED_EPS:
            ex_dt = parse_utc_timestamp(exhausted_at) if exhausted_at else parse_utc_timestamp(last_sampled_at)
            waited = max(0, int((reset_dt - ex_dt).total_seconds()))
            return "ended_exhausted", waited
        sched_dt = parse_utc_timestamp(scheduled_reset_time) if scheduled_reset_time else reset_dt
        saved = max(0, int((sched_dt - reset_dt).total_seconds()))
        return "reset_early", saved

    if now_dt < reset_dt:
        time_left = max(0, int((reset_dt - now_dt).total_seconds()))
        status: QuotaCycleStatus = "active_exhausted" if last_remaining_fraction <= QUOTA_EXHAUSTED_EPS else "active"
        return status, time_left

    if exhausted_at is not None or min_remaining_fraction <= QUOTA_EXHAUSTED_EPS:
        ex_dt = parse_utc_timestamp(exhausted_at) if exhausted_at else parse_utc_timestamp(last_sampled_at)
        waited = max(0, int((reset_dt - ex_dt).total_seconds()))
        return "ended_exhausted", waited
    return "ended", 0


def _estimate_unused_quota(
    *,
    remaining_fraction: float,
    totals: TokenTotals,
    cost: CostBreakdown,
) -> tuple[float | None, int | None, float | None]:
    rem = min(max(remaining_fraction, 0.0), 1.0)
    used = 1.0 - rem
    if rem <= QUOTA_EXHAUSTED_EPS:
        est_unused_usd = 0.0 if cost.has_priced else None
        est_unused_tokens = 0 if totals.total_tokens > 0 else None
        implied_cap = cost.total_usd if cost.has_priced else None
        return est_unused_usd, est_unused_tokens, implied_cap
    if used >= _MIN_USED_FRACTION_FOR_ESTIMATE:
        ratio = rem / used
        implied_cap = (cost.total_usd / used) if cost.has_priced and cost.total_usd > 0 else None
        est_unused_usd = (cost.total_usd * ratio) if cost.has_priced and cost.total_usd > 0 else None
        est_unused_tokens = round(totals.total_tokens * ratio) if totals.total_tokens > 0 else None
        return est_unused_usd, est_unused_tokens, implied_cap
    return None, None, None


def query_quota_live(conn: sqlite3.Connection) -> tuple[QuotaLiveBucket, ...]:
    """Return latest polled quota readings ordered by group and window."""
    if not _table_exists(conn, "quota_latest"):
        return ()
    rows = conn.execute(
        """
        SELECT bucket_id, group_name, bucket_name, window_type,
               models_description, remaining_fraction, reset_time, sampled_at
        FROM quota_latest
        ORDER BY
            CASE WHEN bucket_id LIKE 'gemini-%' THEN 0 WHEN bucket_id LIKE '3p-%' THEN 1 ELSE 2 END,
            CASE WHEN window_type = 'weekly' THEN 0 WHEN window_type = '5h' THEN 1 ELSE 2 END,
            bucket_id
        """,
    ).fetchall()
    return tuple(
        QuotaLiveBucket(
            bucket_id=str(r["bucket_id"]),
            group_key=bucket_quota_group(str(r["bucket_id"]), str(r["group_name"])),
            group_name=str(r["group_name"]),
            bucket_name=str(r["bucket_name"]),
            window_type=str(r["window_type"]),
            models_description=str(r["models_description"]) if r["models_description"] else None,
            remaining_fraction=float(r["remaining_fraction"]),
            reset_time=str(r["reset_time"]) if r["reset_time"] else None,
            sampled_at=str(r["sampled_at"]),
        )
        for r in rows
    )


def _aggregate_cycle_usage(
    rows: list[sqlite3.Row],
    *,
    window_start: str,
    reset_time: str,
    group_key: QuotaGroupKey | None,
    pricing: PricingCatalog,
) -> tuple[TokenTotals, CostBreakdown, TimingTotals, int]:
    by_model: dict[str, list[int]] = {}
    timing_acc = _new_timing_acc()
    durations: list[int] = []
    unattributed = 0
    for inv in rows:
        ts = str(inv["created_at"])
        if ts < window_start or ts >= reset_time:
            continue
        model = str(inv["model"])
        inv_group = classify_model_quota_group(model)
        if inv_group is None:
            unattributed += 1
            continue
        if group_key is None or inv_group != group_key:
            continue
        output = int(inv["output_tokens"])
        acc = by_model.get(model)
        if acc is None:
            acc = [0, 0, 0, 0]
            by_model[model] = acc
        acc[0] += 1
        acc[1] += int(inv["uncached_input_tokens"])
        acc[2] += int(inv["cache_read_tokens"])
        acc[3] += output
        _accumulate_timing_row(timing_acc, inv, output=output, durations=durations)

    calls = 0
    unc = 0
    cache = 0
    out = 0
    costs: list[CostBreakdown] = []
    for model_name, (m_calls, m_unc, m_cache, m_out) in by_model.items():
        calls += m_calls
        unc += m_unc
        cache += m_cache
        out += m_out
        costs.append(
            pricing.estimate_tokens(
                model_name,
                calls=m_calls,
                uncached_input=m_unc,
                cache_read=m_cache,
                output=m_out,
            ),
        )
    totals = TokenTotals(calls=calls, uncached_input=unc, cache_read=cache, output=out)
    return totals, sum_costs(costs), _timing_from_acc(timing_acc, durations=durations), unattributed


def query_quota_cycles(
    conn: sqlite3.Connection,
    *,
    pricing: PricingCatalog,
    window_type: QuotaWindowFilter = "weekly",
    group: QuotaGroupFilter = "all",
    limit: int = 20,
    now_utc: datetime | None = None,
) -> tuple[QuotaCycleRow, ...]:
    """Query recorded quota cycles correlated with matching model-group tokens, cost, and unused estimates."""
    if not _table_exists(conn, "quota_cycles"):
        return ()

    clauses: list[str] = []
    params: list[object] = []
    if window_type != "all":
        clauses.append("window_type = ?")
        params.append(window_type)
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    raw_cycles = conn.execute(
        f"""
        SELECT bucket_id, reset_time, window_start, window_type,
               group_name, bucket_name, models_description,
               first_sampled_at, last_sampled_at,
               first_remaining_fraction, last_remaining_fraction, min_remaining_fraction,
               exhausted_at, sample_count
        FROM quota_cycles
        {where_sql}
        ORDER BY reset_time DESC, bucket_id ASC
        """,  # noqa: S608
        params,
    ).fetchall()

    filtered_cycles: list[tuple[sqlite3.Row, QuotaGroupKey | None]] = []
    for row in raw_cycles:
        gkey = bucket_quota_group(str(row["bucket_id"]), str(row["group_name"]))
        if group not in ("all", gkey):
            continue
        filtered_cycles.append((row, gkey))
        if limit > 0 and len(filtered_cycles) >= limit:
            break

    if not filtered_cycles:
        return ()

    min_start = min(str(r["window_start"]) for r, _ in filtered_cycles)
    max_reset = max(str(r["reset_time"]) for r, _ in filtered_cycles)
    timing_cols = _timing_row_sql(conn, "invocations")
    inv_rows = conn.execute(
        f"""
        SELECT created_at, model, uncached_input_tokens, cache_read_tokens, output_tokens,
               {timing_cols}
        FROM invocations
        WHERE created_at >= ? AND created_at < ?
        ORDER BY created_at ASC
        """,  # noqa: S608
        (min_start, max_reset),
    ).fetchall()

    inv_ts_by_group: dict[QuotaGroupKey, list[str]] = {"gemini": [], "3p": []}
    for inv in inv_rows:
        inv_group = classify_model_quota_group(str(inv["model"]))
        if inv_group is not None:
            inv_ts_by_group[inv_group].append(str(inv["created_at"]))

    snapshots_map = _load_cycle_snapshots_map(
        conn,
        [(str(r["bucket_id"]), str(r["reset_time"])) for r, _ in filtered_cycles],
    )

    now_dt = now_utc.astimezone(UTC) if now_utc is not None else utc_now()
    results: list[QuotaCycleRow] = []
    for row, gkey in filtered_cycles:
        bucket_id = str(row["bucket_id"])
        raw_reset = str(row["reset_time"])
        snaps = snapshots_map.get((bucket_id, raw_reset), ())
        group_ts = inv_ts_by_group[gkey] if gkey is not None else ()
        segments = _segment_quota_cycle(row, snaps, group_inv_timestamps=group_ts)

        for seg in segments:
            totals, cost, timing, unattributed = _aggregate_cycle_usage(
                inv_rows,
                window_start=seg.window_start,
                reset_time=seg.reset_time,
                group_key=gkey,
                pricing=pricing,
            )
            status, time_left_seconds = _compute_cycle_status(
                reset_time=seg.reset_time,
                last_remaining_fraction=seg.last_remaining_fraction,
                min_remaining_fraction=seg.min_remaining_fraction,
                exhausted_at=seg.exhausted_at,
                last_sampled_at=seg.last_sampled_at,
                now_dt=now_dt,
                reset_early=seg.reset_early,
                scheduled_reset_time=seg.scheduled_reset_time,
            )
            est_unused_usd, est_unused_tokens, implied_cap = _estimate_unused_quota(
                remaining_fraction=seg.last_remaining_fraction,
                totals=totals,
                cost=cost,
            )
            results.append(
                QuotaCycleRow(
                    bucket_id=bucket_id,
                    group_key=gkey,
                    group_name=str(row["group_name"]),
                    bucket_name=str(row["bucket_name"]),
                    window_type=str(row["window_type"]),
                    window_start=seg.window_start,
                    reset_time=seg.reset_time,
                    first_sampled_at=seg.first_sampled_at,
                    last_sampled_at=seg.last_sampled_at,
                    first_remaining_fraction=seg.first_remaining_fraction,
                    last_remaining_fraction=seg.last_remaining_fraction,
                    min_remaining_fraction=seg.min_remaining_fraction,
                    exhausted_at=seg.exhausted_at,
                    sample_count=seg.sample_count,
                    status=status,
                    time_left_seconds=time_left_seconds,
                    totals=totals,
                    cost=cost,
                    unattributed_calls=unattributed,
                    est_unused_usd=est_unused_usd,
                    est_unused_tokens=est_unused_tokens,
                    implied_capacity_usd=implied_cap,
                    timing=timing,
                    reset_early=seg.reset_early,
                ),
            )

    results.sort(key=lambda c: c.bucket_id)
    results.sort(key=lambda c: c.reset_time, reverse=True)
    if limit > 0:
        results = results[:limit]
    return tuple(results)


def query_quota_burndown(
    conn: sqlite3.Connection,
    *,
    bucket_id: str,
    reset_time: str,
) -> tuple[str | None, tuple[QuotaBurndownPoint, ...]]:
    """Return `(window_start, ordered_points)` for a single cycle (or split segment) burndown chart."""
    if not _table_exists(conn, "quota_cycles"):
        return None, ()

    cycle = conn.execute(
        """
        SELECT bucket_id, reset_time, window_start, group_name,
               first_sampled_at, last_sampled_at,
               first_remaining_fraction, last_remaining_fraction,
               min_remaining_fraction, exhausted_at, sample_count
        FROM quota_cycles
        WHERE bucket_id = ? AND reset_time = ?
        """,
        (bucket_id, reset_time),
    ).fetchone()
    if cycle is None:
        cycle = conn.execute(
            """
            SELECT bucket_id, reset_time, window_start, group_name,
                   first_sampled_at, last_sampled_at,
                   first_remaining_fraction, last_remaining_fraction,
                   min_remaining_fraction, exhausted_at, sample_count
            FROM quota_cycles
            WHERE bucket_id = ? AND window_start < ? AND reset_time > ?
            ORDER BY reset_time ASC
            LIMIT 1
            """,
            (bucket_id, reset_time, reset_time),
        ).fetchone()
    if cycle is None:
        return None, ()

    raw_reset = str(cycle["reset_time"])
    snaps: list[QuotaBurndownPoint] = []
    if _table_exists(conn, "quota_snapshots"):
        rows = conn.execute(
            """
            SELECT sampled_at, remaining_fraction
            FROM quota_snapshots
            WHERE bucket_id = ? AND reset_time = ?
            ORDER BY sampled_at ASC, id ASC
            """,
            (bucket_id, raw_reset),
        ).fetchall()
        snaps = [
            QuotaBurndownPoint(sampled_at=str(r["sampled_at"]), remaining_fraction=float(r["remaining_fraction"]))
            for r in rows
        ]

    group_inv_ts: list[str] = []
    if _find_reset_jump_indices(snaps, scheduled_reset=raw_reset):
        gkey = bucket_quota_group(bucket_id, str(cycle["group_name"]))
        if gkey is not None and _table_exists(conn, "invocations"):
            inv_rows = conn.execute(
                """
                SELECT created_at, model
                FROM invocations
                WHERE created_at >= ? AND created_at < ?
                ORDER BY created_at ASC
                """,
                (str(cycle["window_start"]), raw_reset),
            ).fetchall()
            group_inv_ts = [
                str(r["created_at"]) for r in inv_rows if classify_model_quota_group(str(r["model"])) == gkey
            ]

    segments = _segment_quota_cycle(cycle, snaps, group_inv_timestamps=group_inv_ts)
    target = next((seg for seg in segments if seg.reset_time == reset_time), None)
    if target is None:
        return None, ()

    points = list(target.points)
    if not points:
        points = [
            QuotaBurndownPoint(sampled_at=target.window_start, remaining_fraction=1.0),
            QuotaBurndownPoint(sampled_at=target.last_sampled_at, remaining_fraction=target.last_remaining_fraction),
        ]
    else:
        if points[0].sampled_at > target.window_start:
            points.insert(0, QuotaBurndownPoint(sampled_at=target.window_start, remaining_fraction=1.0))
        if target.last_sampled_at > points[-1].sampled_at:
            points.append(
                QuotaBurndownPoint(
                    sampled_at=target.last_sampled_at,
                    remaining_fraction=target.last_remaining_fraction,
                ),
            )
    return target.window_start, tuple(points)


def query_quota_overview(
    conn: sqlite3.Connection,
    *,
    pricing: PricingCatalog,
    window_type: QuotaWindowFilter = "weekly",
    group: QuotaGroupFilter = "all",
    limit: int = 20,
    now_utc: datetime | None = None,
) -> QuotaOverview:
    """Return live buckets, correlated cycles, poll status, and default burndown curve."""
    live = query_quota_live(conn)
    cycles = query_quota_cycles(
        conn,
        pricing=pricing,
        window_type=window_type,
        group=group,
        limit=limit,
        now_utc=now_utc,
    )
    poll_status = load_quota_poll_status(conn)

    selected: QuotaCycleRow | None = None
    for c in cycles:
        if c.status in {"active", "active_exhausted"} and c.bucket_id == "gemini-weekly":
            selected = c
            break
    if selected is None:
        for c in cycles:
            if c.status in {"active", "active_exhausted"}:
                selected = c
                break
    if selected is None and cycles:
        selected = cycles[0]

    burndown_key: tuple[str, str] | None = None
    burndown_start: str | None = None
    burndown_points: tuple[QuotaBurndownPoint, ...] = ()
    if selected is not None:
        burndown_key = (selected.bucket_id, selected.reset_time)
        burndown_start, burndown_points = query_quota_burndown(
            conn,
            bucket_id=selected.bucket_id,
            reset_time=selected.reset_time,
        )

    return QuotaOverview(
        live_buckets=live,
        cycles=cycles,
        poll_status=poll_status,
        active_burndown_key=burndown_key,
        active_burndown_window_start=burndown_start,
        active_burndown=burndown_points,
    )
