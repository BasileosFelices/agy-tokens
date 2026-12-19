"""SQLite aggregation queries for daily, model, project, and conversation reports."""

import json
import sqlite3
from dataclasses import dataclass
from datetime import date, tzinfo
from pathlib import Path
from typing import Literal

from agy_tokens.exceptions import NotFoundError, ValidationError
from agy_tokens.projects import NO_PROJECT_ID, NO_PROJECT_NAME
from agy_tokens.time_utils import local_date_bounds_to_utc, to_local_date

UNKNOWN_PROJECT_ID = "__unknown__"
UNKNOWN_PROJECT_NAME = "(unknown)"

SortOrder = Literal["total", "recent", "output", "uncached"]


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

    def to_dict(self) -> dict[str, int | float]:
        return {
            "calls": self.calls,
            "uncached_input": self.uncached_input,
            "cache_read": self.cache_read,
            "total_input": self.total_input,
            "cache_hit_pct": round(self.cache_hit_pct, 2),
            "output": self.output,
            "total_tokens": self.total_tokens,
        }


@dataclass(frozen=True, slots=True)
class QueryFilter:
    """Shared filter options across all report queries."""

    tz: tzinfo
    since: date | None = None
    until: date | None = None
    project: str | None = None
    model: str | None = None


@dataclass(frozen=True, slots=True)
class DayRow:
    """Aggregated metrics for one local calendar day (optionally split by model)."""

    day: str
    weekday: str
    model: str | None
    totals: TokenTotals


@dataclass(frozen=True, slots=True)
class ModelRow:
    """Aggregated metrics for one model."""

    model: str
    totals: TokenTotals


@dataclass(frozen=True, slots=True)
class ProjectRow:
    """Aggregated metrics for one project."""

    project_id: str
    project_name: str
    root_conversations: int
    subagents: int
    totals: TokenTotals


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


def _effective_project_id_expr(conv_alias: str = "c") -> str:
    return f"COALESCE({conv_alias}.project_id, '{UNKNOWN_PROJECT_ID}')"


def _effective_project_name_expr(conv_alias: str = "c", proj_alias: str = "p") -> str:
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
        clauses.append("LOWER(i.model) LIKE ?")
        params.append(f"%{flt.model.strip().lower()}%")
    if flt.project and flt.project.strip():
        needle = flt.project.strip().lower()
        pname_expr = _effective_project_name_expr("c", "p")
        pid_expr = _effective_project_id_expr("c")
        clauses.append(f"(LOWER({pid_expr}) = ? OR LOWER({pname_expr}) LIKE ?)")
        params.extend([needle, f"%{needle}%"])

    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    return where_sql, params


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


def query_by_day(conn: sqlite3.Connection, flt: QueryFilter, *, by_model: bool = False) -> list[DayRow]:
    """Aggregate token usage by local calendar day (and optionally by model)."""
    where_sql, params = _build_where(flt)
    sql = f"""
        SELECT i.created_at, i.model,
               i.uncached_input_tokens, i.cache_read_tokens, i.output_tokens
        FROM invocations i
        JOIN conversations c ON c.conversation_id = i.conversation_id
        LEFT JOIN projects p ON p.project_id = c.project_id
        {where_sql}
    """  # noqa: S608

    buckets: dict[tuple[date, str | None], list[int]] = {}
    for row in conn.execute(sql, params):
        local_day = to_local_date(row["created_at"], flt.tz)
        key = (local_day, str(row["model"]) if by_model else None)
        acc = buckets.get(key)
        if acc is None:
            buckets[key] = [
                1,
                int(row["uncached_input_tokens"]),
                int(row["cache_read_tokens"]),
                int(row["output_tokens"]),
            ]
        else:
            acc[0] += 1
            acc[1] += int(row["uncached_input_tokens"])
            acc[2] += int(row["cache_read_tokens"])
            acc[3] += int(row["output_tokens"])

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
            ),
        )
    return rows


def query_by_model(conn: sqlite3.Connection, flt: QueryFilter) -> list[ModelRow]:
    """Aggregate token usage grouped by model, sorted by total tokens descending."""
    where_sql, params = _build_where(flt)
    sql = f"""
        SELECT i.model AS model,
               COUNT(*) AS calls,
               SUM(i.uncached_input_tokens) AS uncached_input,
               SUM(i.cache_read_tokens) AS cache_read,
               SUM(i.output_tokens) AS output
        FROM invocations i
        JOIN conversations c ON c.conversation_id = i.conversation_id
        LEFT JOIN projects p ON p.project_id = c.project_id
        {where_sql}
        GROUP BY i.model
        ORDER BY (SUM(i.uncached_input_tokens) + SUM(i.cache_read_tokens) + SUM(i.output_tokens)) DESC
    """  # noqa: S608
    return [ModelRow(model=str(row["model"]), totals=_totals_from_row(row)) for row in conn.execute(sql, params)]


def query_by_project(conn: sqlite3.Connection, flt: QueryFilter) -> list[ProjectRow]:
    """Aggregate token usage grouped by Antigravity project."""
    where_sql, params = _build_where(flt)
    pid_expr = _effective_project_id_expr("c")
    pname_expr = _effective_project_name_expr("c", "p")
    sql = f"""
        SELECT {pid_expr} AS project_id,
               {pname_expr} AS project_name,
               COUNT(DISTINCT c.root_conversation_id) AS root_conversations,
               COUNT(DISTINCT CASE WHEN c.conversation_id != c.root_conversation_id
                                   THEN c.conversation_id END) AS subagents,
               COUNT(*) AS calls,
               SUM(i.uncached_input_tokens) AS uncached_input,
               SUM(i.cache_read_tokens) AS cache_read,
               SUM(i.output_tokens) AS output
        FROM invocations i
        JOIN conversations c ON c.conversation_id = i.conversation_id
        LEFT JOIN projects p ON p.project_id = c.project_id
        {where_sql}
        GROUP BY {pid_expr}, {pname_expr}
        ORDER BY (SUM(i.uncached_input_tokens) + SUM(i.cache_read_tokens) + SUM(i.output_tokens)) DESC
    """  # noqa: S608
    return [
        ProjectRow(
            project_id=str(row["project_id"]),
            project_name=str(row["project_name"]),
            root_conversations=int(row["root_conversations"]),
            subagents=int(row["subagents"]),
            totals=_totals_from_row(row),
        )
        for row in conn.execute(sql, params)
    ]


def query_by_conversation(
    conn: sqlite3.Connection,
    flt: QueryFilter,
    *,
    rollup_subagents: bool = True,
    limit: int = 25,
    sort_by: SortOrder = "total",
) -> list[ConversationRow]:
    """Aggregate token usage per conversation (rolling up subagents into root by default)."""
    where_sql, params = _build_where(flt)

    order_expr = {
        "total": "(SUM(i.uncached_input_tokens) + SUM(i.cache_read_tokens) + SUM(i.output_tokens)) DESC",
        "recent": "MAX(i.created_at) DESC",
        "output": "SUM(i.output_tokens) DESC",
        "uncached": "SUM(i.uncached_input_tokens) DESC",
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
                   SUM(i.output_tokens) AS output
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
        pname_expr = _effective_project_name_expr("c", "p")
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
                   SUM(i.output_tokens) AS output
            FROM invocations i
            JOIN conversations c ON c.conversation_id = i.conversation_id
            LEFT JOIN projects p ON p.project_id = c.project_id
            {where_sql}
            GROUP BY c.conversation_id
            ORDER BY {order_expr}
            {limit_sql}
        """  # noqa: S608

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
        )
        for row in conn.execute(sql, query_params)
    ]


def query_summary(conn: sqlite3.Connection, flt: QueryFilter, *, top_n: int = 5) -> SummaryData:
    """Compute top-level dashboard totals alongside top models and projects."""
    where_sql, params = _build_where(flt)
    pid_expr = _effective_project_id_expr("c")
    sql = f"""
        SELECT COUNT(*) AS calls,
               COALESCE(SUM(i.uncached_input_tokens), 0) AS uncached_input,
               COALESCE(SUM(i.cache_read_tokens), 0) AS cache_read,
               COALESCE(SUM(i.output_tokens), 0) AS output,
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
    top_models = tuple(query_by_model(conn, flt)[:top_n])
    top_projects = tuple(query_by_project(conn, flt)[:top_n])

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
    )


def query_conversation_detail(
    conn: sqlite3.Connection,
    id_or_prefix: str,
    *,
    tz: tzinfo,
    rollup_subagents: bool = True,
) -> ConversationDetail:
    """Return full token breakdown for a conversation matched by exact ID or unambiguous prefix."""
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
        WHERE c.conversation_id = ? OR c.conversation_id LIKE ?
        ORDER BY c.last_seen_at DESC
        LIMIT 10
        """,
        (UNKNOWN_PROJECT_ID, NO_PROJECT_ID, NO_PROJECT_NAME, UNKNOWN_PROJECT_NAME, needle, f"{needle}%"),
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

    total_row = conn.execute(
        f"""
        SELECT COUNT(*) AS calls,
               COALESCE(SUM(i.uncached_input_tokens), 0) AS uncached_input,
               COALESCE(SUM(i.cache_read_tokens), 0) AS cache_read,
               COALESCE(SUM(i.output_tokens), 0) AS output
        FROM invocations i
        JOIN conversations c ON c.conversation_id = i.conversation_id
        WHERE {scope_clause}
        """,  # noqa: S608
        (scope_param,),
    ).fetchone()

    model_rows = [
        ModelRow(model=str(r["model"]), totals=_totals_from_row(r))
        for r in conn.execute(
            f"""
            SELECT i.model AS model,
                   COUNT(*) AS calls,
                   SUM(i.uncached_input_tokens) AS uncached_input,
                   SUM(i.cache_read_tokens) AS cache_read,
                   SUM(i.output_tokens) AS output
            FROM invocations i
            JOIN conversations c ON c.conversation_id = i.conversation_id
            WHERE {scope_clause}
            GROUP BY i.model
            ORDER BY (SUM(i.uncached_input_tokens) + SUM(i.cache_read_tokens) + SUM(i.output_tokens)) DESC
            """,  # noqa: S608
            (scope_param,),
        )
    ]

    day_buckets: dict[date, list[int]] = {}
    for r in conn.execute(
        f"""
        SELECT i.created_at, i.uncached_input_tokens, i.cache_read_tokens, i.output_tokens
        FROM invocations i
        JOIN conversations c ON c.conversation_id = i.conversation_id
        WHERE {scope_clause}
        """,  # noqa: S608
        (scope_param,),
    ):
        local_day = to_local_date(r["created_at"], tz)
        acc = day_buckets.setdefault(local_day, [0, 0, 0, 0])
        acc[0] += 1
        acc[1] += int(r["uncached_input_tokens"])
        acc[2] += int(r["cache_read_tokens"])
        acc[3] += int(r["output_tokens"])

    day_rows = [
        DayRow(
            day=d.isoformat(),
            weekday=d.strftime("%a"),
            model=None,
            totals=TokenTotals(calls=acc[0], uncached_input=acc[1], cache_read=acc[2], output=acc[3]),
        )
        for d, acc in sorted(day_buckets.items())
    ]

    subagent_rows: list[ConversationRow] = []
    if include_children:
        subagent_rows = [
            ConversationRow(
                conversation_id=str(r["conversation_id"]),
                root_conversation_id=str(r["root_conversation_id"]),
                is_subagent=True,
                subagent_count=0,
                project_name=str(target["project_name"]),
                title=str(r["title"]),
                last_seen_at=str(r["last_seen_at"]) if r["last_seen_at"] else None,
                totals=_totals_from_row(r),
            )
            for r in conn.execute(
                """
                SELECT c.conversation_id, c.root_conversation_id,
                       COALESCE(c.title, '(subagent)') AS title,
                       MAX(i.created_at) AS last_seen_at,
                       COUNT(*) AS calls,
                       SUM(i.uncached_input_tokens) AS uncached_input,
                       SUM(i.cache_read_tokens) AS cache_read,
                       SUM(i.output_tokens) AS output
                FROM invocations i
                JOIN conversations c ON c.conversation_id = i.conversation_id
                WHERE c.root_conversation_id = ? AND c.conversation_id != ?
                GROUP BY c.conversation_id
                ORDER BY (SUM(i.uncached_input_tokens) + SUM(i.cache_read_tokens) + SUM(i.output_tokens)) DESC
                """,
                (root_id, conv_id),
            )
        ]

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
    )


def _has_agy_stop_hook(hooks_file: Path) -> bool:
    if not hooks_file.is_file():
        return False
    try:
        data = json.loads(hooks_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(data, dict):
        return False
    for hook_cfg in data.values():
        if not isinstance(hook_cfg, dict) or hook_cfg.get("enabled") is False:
            continue
        stop_handlers = hook_cfg.get("Stop")
        if not isinstance(stop_handlers, list):
            continue
        for handler in stop_handlers:
            if isinstance(handler, dict):
                cmd = handler.get("command")
                if isinstance(cmd, str) and ("agy-tokens" in cmd or "run-hook.sh" in cmd):
                    return True
    return False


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


def _find_configured_hook_file(hooks_file: Path) -> Path | None:
    if _has_agy_stop_hook(hooks_file):
        return hooks_file
    for candidate in _discover_plugin_hooks_files(hooks_file.parent):
        if _has_agy_stop_hook(candidate):
            return candidate
    return None


def query_db_info(db_path: Path, hooks_file: Path, conn: sqlite3.Connection | None) -> DbInfo:
    """Inspect database statistics and Stop hook configuration (global or plugin)."""
    db_exists = db_path.is_file()
    db_size = db_path.stat().st_size if db_exists else 0
    matched_hook = _find_configured_hook_file(hooks_file)
    hook_ok = matched_hook is not None
    effective_hooks_file = matched_hook if matched_hook is not None else hooks_file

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
    )
