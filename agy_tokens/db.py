"""SQLite WAL storage, schema initialization, and idempotent upserts."""

import json
import sqlite3
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

from agy_tokens.exceptions import StorageError
from agy_tokens.projects import NO_PROJECT_ID, ProjectInfo
from agy_tokens.time_utils import format_utc_iso, parse_utc_timestamp, utc_now_iso
from agy_tokens.transcript import InvocationRecord

SCHEMA_VERSION = "2"

QUOTA_RESET_MATCH_TOLERANCE_SECONDS = 60
QUOTA_SNAPSHOT_MIN_DELTA = 0.0005
QUOTA_EXHAUSTED_EPS = 0.001
DEFAULT_QUOTA_LEASE_SECONDS = 60
_QUOTA_COOLDOWN_KEY = "quota_refresh_cooldown_until"
_QUOTA_WORKER_LEASE_KEY = "quota_worker_active_until"
_QUOTA_MAX_ERROR_LEN = 300
_WEEKLY_WINDOW = timedelta(days=7)
_FIVE_HOUR_WINDOW = timedelta(hours=5)

_TITLE_PRIORITY: dict[str | None, int] = {
    None: 0,
    "hook": 1,
    "transcript": 2,
    "api_summary": 3,
    "api_title": 4,
}

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS projects (
    project_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    workspace_paths_json TEXT NOT NULL DEFAULT '[]',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    conversation_id TEXT PRIMARY KEY,
    root_conversation_id TEXT NOT NULL,
    parent_conversation_id TEXT,
    is_subagent INTEGER NOT NULL DEFAULT 0,
    project_id TEXT,
    project_name TEXT,
    title TEXT,
    title_source TEXT,
    workspace_paths_json TEXT NOT NULL DEFAULT '[]',
    source_app TEXT NOT NULL DEFAULT 'antigravity',
    transcript_path TEXT,
    first_seen_at TEXT,
    last_seen_at TEXT,
    synced_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS invocations (
    conversation_id TEXT NOT NULL,
    step_index INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    step_type TEXT NOT NULL,
    model TEXT NOT NULL,
    uncached_input_tokens INTEGER NOT NULL,
    cache_read_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    PRIMARY KEY (conversation_id, step_index, created_at),
    FOREIGN KEY (conversation_id) REFERENCES conversations(conversation_id)
);

CREATE TABLE IF NOT EXISTS sync_state (
    transcript_path TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    file_size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    synced_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_invocations_created_at ON invocations(created_at);
CREATE INDEX IF NOT EXISTS idx_invocations_model ON invocations(model);
CREATE INDEX IF NOT EXISTS idx_invocations_conv ON invocations(conversation_id);
CREATE INDEX IF NOT EXISTS idx_conversations_project ON conversations(project_id);
CREATE INDEX IF NOT EXISTS idx_conversations_root ON conversations(root_conversation_id);

CREATE TABLE IF NOT EXISTS quota_latest (
    bucket_id TEXT PRIMARY KEY,
    group_name TEXT NOT NULL,
    bucket_name TEXT NOT NULL,
    window_type TEXT NOT NULL,
    models_description TEXT,
    remaining_fraction REAL NOT NULL,
    reset_time TEXT,
    sampled_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS quota_cycles (
    bucket_id TEXT NOT NULL,
    reset_time TEXT NOT NULL,
    window_start TEXT NOT NULL,
    window_type TEXT NOT NULL,
    group_name TEXT NOT NULL,
    bucket_name TEXT NOT NULL,
    models_description TEXT,
    first_sampled_at TEXT NOT NULL,
    last_sampled_at TEXT NOT NULL,
    first_remaining_fraction REAL NOT NULL,
    last_remaining_fraction REAL NOT NULL,
    min_remaining_fraction REAL NOT NULL,
    exhausted_at TEXT,
    sample_count INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (bucket_id, reset_time)
);

CREATE TABLE IF NOT EXISTS quota_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sampled_at TEXT NOT NULL,
    bucket_id TEXT NOT NULL,
    reset_time TEXT,
    window_type TEXT NOT NULL,
    group_name TEXT NOT NULL,
    remaining_fraction REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_quota_cycles_window_reset ON quota_cycles(window_type, reset_time DESC);
CREATE INDEX IF NOT EXISTS idx_quota_snapshots_bucket_reset_time ON quota_snapshots(bucket_id, reset_time, sampled_at);
"""


@dataclass(frozen=True, slots=True)
class ConversationUpsert:
    """Input payload for inserting or merging a conversation row."""

    conversation_id: str
    root_conversation_id: str | None = None
    parent_conversation_id: str | None = None
    project_id: str | None = None
    project_name: str | None = None
    project_is_authoritative: bool = False
    title: str | None = None
    title_source: str | None = None
    workspace_paths: tuple[str, ...] = ()
    source_app: str = "antigravity"
    transcript_path: str | None = None
    first_seen_at: str | None = None
    last_seen_at: str | None = None


@dataclass(frozen=True, slots=True)
class SyncFileState:
    """Cached mtime/size fingerprint for fast incremental transcript sync."""

    transcript_path: str
    conversation_id: str
    file_size: int
    mtime_ns: int


@dataclass(frozen=True, slots=True)
class QuotaBucketSample:
    """Single quota bucket reading parsed from `agy usage --json`."""

    bucket_id: str
    group_name: str
    bucket_name: str
    window_type: str
    models_description: str | None
    remaining_fraction: float
    reset_time: str | None


@dataclass(frozen=True, slots=True)
class QuotaPollStatus:
    """Persisted status metadata for quota polling (including visible last error)."""

    last_attempt_at: str | None = None
    last_success_at: str | None = None
    last_error: str | None = None
    consecutive_failures: int = 0


def open_db(db_path: Path, *, readonly: bool = False) -> sqlite3.Connection:
    """Open SQLite in WAL mode with explicit transaction control (`isolation_level=None`)."""
    try:
        if readonly:
            uri = f"{db_path.resolve().as_uri()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, timeout=5.0, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout = 5000;")
            conn.execute("PRAGMA foreign_keys = ON;")
            return conn

        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path, timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(_SCHEMA_SQL)
        conn.execute(
            "INSERT OR REPLACE INTO schema_meta (key, value) VALUES ('schema_version', ?)",
            (SCHEMA_VERSION,),
        )
    except sqlite3.Error as exc:
        raise StorageError(f"Failed to open SQLite database at {db_path}: {exc}") from exc
    return conn


@contextmanager
def write_transaction(conn: sqlite3.Connection) -> Generator[sqlite3.Connection]:
    """Run writes inside an explicit `BEGIN IMMEDIATE` transaction safe under concurrent hooks."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")


def _project_priority(project_id: str | None, *, authoritative: bool) -> int:
    if project_id is None or not project_id.strip():
        return 0
    if authoritative:
        return 4
    if project_id == NO_PROJECT_ID:
        return 1
    if project_id.startswith("workspace:"):
        return 2
    return 3


def upsert_projects(conn: sqlite3.Connection, projects: dict[str, ProjectInfo]) -> None:
    """Upsert known Antigravity project definitions."""
    now = utc_now_iso()
    rows = [(p.project_id, p.name, json.dumps(list(p.workspace_paths)), now) for p in projects.values()]
    conn.executemany(
        """
        INSERT INTO projects (project_id, name, workspace_paths_json, updated_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(project_id) DO UPDATE SET
            name = excluded.name,
            workspace_paths_json = CASE
                WHEN excluded.workspace_paths_json != '[]' THEN excluded.workspace_paths_json
                ELSE projects.workspace_paths_json
            END,
            updated_at = excluded.updated_at
        """,
        rows,
    )


def upsert_conversation(conn: sqlite3.Connection, meta: ConversationUpsert) -> None:
    """Insert or merge conversation metadata without downgrading richer existing fields."""
    existing = conn.execute(
        """
        SELECT root_conversation_id, parent_conversation_id, is_subagent,
               project_id, project_name, title, title_source,
               workspace_paths_json, source_app, transcript_path,
               first_seen_at, last_seen_at
        FROM conversations
        WHERE conversation_id = ?
        """,
        (meta.conversation_id,),
    ).fetchone()

    now = utc_now_iso()

    if existing is None:
        root_id = meta.root_conversation_id or meta.parent_conversation_id or meta.conversation_id
        is_subagent = 1 if (meta.parent_conversation_id is not None or root_id != meta.conversation_id) else 0
        ws_json = json.dumps(list(meta.workspace_paths))
        conn.execute(
            """
            INSERT INTO conversations (
                conversation_id, root_conversation_id, parent_conversation_id, is_subagent,
                project_id, project_name, title, title_source,
                workspace_paths_json, source_app, transcript_path,
                first_seen_at, last_seen_at, synced_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                meta.conversation_id,
                root_id,
                meta.parent_conversation_id,
                is_subagent,
                meta.project_id,
                meta.project_name,
                meta.title,
                meta.title_source,
                ws_json,
                meta.source_app,
                meta.transcript_path,
                meta.first_seen_at,
                meta.last_seen_at,
                now,
            ),
        )
        return

    # Merge root/parent/subagent flags (prefer non-self root & non-null parent).
    existing_root: str = existing["root_conversation_id"]
    incoming_root = meta.root_conversation_id
    if incoming_root and (incoming_root != meta.conversation_id or existing_root == meta.conversation_id):
        root_id = incoming_root
    else:
        root_id = existing_root

    parent_id = meta.parent_conversation_id or existing["parent_conversation_id"]
    is_subagent = 1 if (existing["is_subagent"] or parent_id is not None or root_id != meta.conversation_id) else 0

    # Merge project using priority so weaker fallbacks never erase a real project ID.
    existing_pid: str | None = existing["project_id"]
    existing_pname: str | None = existing["project_name"]
    in_prio = _project_priority(meta.project_id, authoritative=meta.project_is_authoritative)
    ex_prio = _project_priority(existing_pid, authoritative=False)
    if meta.project_id is not None and in_prio >= ex_prio:
        project_id = meta.project_id
        project_name = meta.project_name if meta.project_id != existing_pid else (meta.project_name or existing_pname)
    else:
        project_id = existing_pid
        project_name = existing_pname

    # Merge title strictly by source priority (api_title > api_summary > transcript > hook).
    ex_title: str | None = existing["title"]
    ex_tsrc: str | None = existing["title_source"]
    if meta.title and _TITLE_PRIORITY.get(meta.title_source, 0) >= _TITLE_PRIORITY.get(ex_tsrc, 0):
        title = meta.title
        title_source = meta.title_source
    else:
        title = ex_title
        title_source = ex_tsrc

    ws_json = json.dumps(list(meta.workspace_paths)) if meta.workspace_paths else existing["workspace_paths_json"]
    transcript_path = meta.transcript_path or existing["transcript_path"]
    source_app = meta.source_app or existing["source_app"]

    first_candidates = [ts for ts in (existing["first_seen_at"], meta.first_seen_at) if ts]
    last_candidates = [ts for ts in (existing["last_seen_at"], meta.last_seen_at) if ts]
    first_seen_at = min(first_candidates) if first_candidates else None
    last_seen_at = max(last_candidates) if last_candidates else None

    conn.execute(
        """
        UPDATE conversations SET
            root_conversation_id = ?,
            parent_conversation_id = ?,
            is_subagent = ?,
            project_id = ?,
            project_name = ?,
            title = ?,
            title_source = ?,
            workspace_paths_json = ?,
            source_app = ?,
            transcript_path = ?,
            first_seen_at = ?,
            last_seen_at = ?,
            synced_at = ?
        WHERE conversation_id = ?
        """,
        (
            root_id,
            parent_id,
            is_subagent,
            project_id,
            project_name,
            title,
            title_source,
            ws_json,
            source_app,
            transcript_path,
            first_seen_at,
            last_seen_at,
            now,
            meta.conversation_id,
        ),
    )


def upsert_invocations(conn: sqlite3.Connection, records: Sequence[InvocationRecord]) -> tuple[int, int]:
    """Idempotently upsert invocations; returns `(inserted_count, updated_count)`."""
    if not records:
        return (0, 0)

    conv_ids = tuple({r.conversation_id for r in records})
    existing_map: dict[tuple[str, int, str], tuple[int, int, int, str]] = {}
    placeholders = ",".join("?" for _ in conv_ids)
    for row in conn.execute(
        f"""
        SELECT conversation_id, step_index, created_at,
               uncached_input_tokens, cache_read_tokens, output_tokens, model
        FROM invocations
        WHERE conversation_id IN ({placeholders})
        """,  # noqa: S608
        conv_ids,
    ):
        key = (row["conversation_id"], row["step_index"], row["created_at"])
        existing_map[key] = (
            row["uncached_input_tokens"],
            row["cache_read_tokens"],
            row["output_tokens"],
            row["model"],
        )

    inserted = 0
    updated = 0
    to_write: list[tuple[str, int, str, str, str, int, int, int]] = []

    for rec in records:
        key = (rec.conversation_id, rec.step_index, rec.created_at)
        prev = existing_map.get(key)
        if prev is None:
            inserted += 1
            to_write.append(
                (
                    rec.conversation_id,
                    rec.step_index,
                    rec.created_at,
                    rec.step_type,
                    rec.model,
                    rec.uncached_input_tokens,
                    rec.cache_read_tokens,
                    rec.output_tokens,
                ),
            )
            existing_map[key] = (
                rec.uncached_input_tokens,
                rec.cache_read_tokens,
                rec.output_tokens,
                rec.model,
            )
        else:
            effective_model = rec.model if rec.model != "unknown" else prev[3]
            candidate = (rec.uncached_input_tokens, rec.cache_read_tokens, rec.output_tokens, effective_model)
            if candidate != prev:
                updated += 1
                to_write.append(
                    (
                        rec.conversation_id,
                        rec.step_index,
                        rec.created_at,
                        rec.step_type,
                        effective_model,
                        rec.uncached_input_tokens,
                        rec.cache_read_tokens,
                        rec.output_tokens,
                    ),
                )
                existing_map[key] = candidate

    if to_write:
        conn.executemany(
            """
            INSERT INTO invocations (
                conversation_id, step_index, created_at, step_type, model,
                uncached_input_tokens, cache_read_tokens, output_tokens
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(conversation_id, step_index, created_at) DO UPDATE SET
                step_type = excluded.step_type,
                model = excluded.model,
                uncached_input_tokens = excluded.uncached_input_tokens,
                cache_read_tokens = excluded.cache_read_tokens,
                output_tokens = excluded.output_tokens
            """,
            to_write,
        )
    return (inserted, updated)


def inherit_subagent_projects(conn: sqlite3.Connection) -> None:
    """Propagate root conversation's project onto subagents lacking a real project."""
    conn.execute(
        """
        UPDATE conversations
        SET
            project_id = (
                SELECT r.project_id FROM conversations r
                WHERE r.conversation_id = conversations.root_conversation_id
            ),
            project_name = (
                SELECT r.project_name FROM conversations r
                WHERE r.conversation_id = conversations.root_conversation_id
            )
        WHERE root_conversation_id != conversation_id
          AND EXISTS (
              SELECT 1 FROM conversations r
              WHERE r.conversation_id = conversations.root_conversation_id
                AND r.project_id IS NOT NULL
                AND r.project_id != ?
                AND (
                    conversations.project_id IS NULL
                    OR conversations.project_id = ?
                    OR (conversations.project_id LIKE 'workspace:%' AND r.project_id NOT LIKE 'workspace:%')
                )
          )
        """,
        (NO_PROJECT_ID, NO_PROJECT_ID),
    )


def load_sync_state(conn: sqlite3.Connection) -> dict[str, SyncFileState]:
    """Load cached `(file_size, mtime_ns)` per transcript path."""
    result: dict[str, SyncFileState] = {}
    for row in conn.execute("SELECT transcript_path, conversation_id, file_size, mtime_ns FROM sync_state"):
        result[row["transcript_path"]] = SyncFileState(
            transcript_path=row["transcript_path"],
            conversation_id=row["conversation_id"],
            file_size=row["file_size"],
            mtime_ns=row["mtime_ns"],
        )
    return result


def upsert_sync_state(conn: sqlite3.Connection, state: SyncFileState) -> None:
    """Record the synced `(file_size, mtime_ns)` fingerprint for a transcript file."""
    conn.execute(
        """
        INSERT INTO sync_state (transcript_path, conversation_id, file_size, mtime_ns, synced_at)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(transcript_path) DO UPDATE SET
            conversation_id = excluded.conversation_id,
            file_size = excluded.file_size,
            mtime_ns = excluded.mtime_ns,
            synced_at = excluded.synced_at
        """,
        (state.transcript_path, state.conversation_id, state.file_size, state.mtime_ns, utc_now_iso()),
    )


def _compute_window_start(reset_time: str, window_type: str) -> str:
    reset_dt = parse_utc_timestamp(reset_time)
    duration = _WEEKLY_WINDOW if window_type == "weekly" else _FIVE_HOUR_WINDOW
    return format_utc_iso(reset_dt - duration)


def _find_matching_cycle_reset(
    conn: sqlite3.Connection,
    *,
    bucket_id: str,
    reset_time: str,
) -> sqlite3.Row | None:
    exact = conn.execute(
        """
        SELECT reset_time, first_sampled_at, last_sampled_at,
               first_remaining_fraction, last_remaining_fraction,
               min_remaining_fraction, exhausted_at, sample_count
        FROM quota_cycles
        WHERE bucket_id = ? AND reset_time = ?
        """,
        (bucket_id, reset_time),
    ).fetchone()
    if exact is not None:
        return exact

    target_dt = parse_utc_timestamp(reset_time)
    lo = format_utc_iso(target_dt - timedelta(seconds=QUOTA_RESET_MATCH_TOLERANCE_SECONDS))
    hi = format_utc_iso(target_dt + timedelta(seconds=QUOTA_RESET_MATCH_TOLERANCE_SECONDS))
    candidates = conn.execute(
        """
        SELECT reset_time, first_sampled_at, last_sampled_at,
               first_remaining_fraction, last_remaining_fraction,
               min_remaining_fraction, exhausted_at, sample_count
        FROM quota_cycles
        WHERE bucket_id = ? AND reset_time >= ? AND reset_time <= ?
        ORDER BY reset_time DESC
        """,
        (bucket_id, lo, hi),
    ).fetchall()
    if not candidates:
        return None
    return min(candidates, key=lambda r: abs((parse_utc_timestamp(str(r["reset_time"])) - target_dt).total_seconds()))


def _set_schema_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO schema_meta (key, value) VALUES (?, ?)",
        (key, value),
    )


def _get_schema_meta_float(conn: sqlite3.Connection, key: str) -> float | None:
    row = conn.execute("SELECT value FROM schema_meta WHERE key = ?", (key,)).fetchone()
    if row is None:
        return None
    try:
        return float(row["value"])
    except (TypeError, ValueError):
        return None


def claim_quota_refresh_spawn(
    conn: sqlite3.Connection,
    *,
    cooldown_seconds: int,
    now_ts: float | None = None,
) -> bool:
    """Atomically reserve a cooldown window to spawn a background quota refresh worker.

    Must be called inside `write_transaction(conn)`. Returns `True` if the caller may spawn.
    """
    now = time.time() if now_ts is None else now_ts
    if cooldown_seconds > 0:
        cooldown_until = _get_schema_meta_float(conn, _QUOTA_COOLDOWN_KEY)
        if cooldown_until is not None and now < cooldown_until:
            return False
    active_until = _get_schema_meta_float(conn, _QUOTA_WORKER_LEASE_KEY)
    if active_until is not None and now < active_until:
        return False
    _set_schema_meta(conn, _QUOTA_COOLDOWN_KEY, f"{now + max(cooldown_seconds, 0):.6f}")
    return True


def clear_quota_refresh_cooldown(conn: sqlite3.Connection) -> None:
    """Clear a reserved cooldown timestamp (for example, if spawning the worker fails)."""
    conn.execute("DELETE FROM schema_meta WHERE key = ?", (_QUOTA_COOLDOWN_KEY,))


def acquire_quota_worker_lease(
    conn: sqlite3.Connection,
    *,
    now_ts: float | None = None,
    lease_seconds: int = DEFAULT_QUOTA_LEASE_SECONDS,
) -> bool:
    """Atomically acquire a TTL-backed background quota worker lease.

    Must be called inside `write_transaction(conn)`. Expired leases self-heal after crashes.
    """
    now = time.time() if now_ts is None else now_ts
    active_until = _get_schema_meta_float(conn, _QUOTA_WORKER_LEASE_KEY)
    if active_until is not None and now < active_until:
        return False
    _set_schema_meta(conn, _QUOTA_WORKER_LEASE_KEY, f"{now + max(lease_seconds, 1):.6f}")
    return True


def release_quota_worker_lease(
    conn: sqlite3.Connection,
    *,
    cooldown_seconds: int,
    now_ts: float | None = None,
) -> None:
    """Release the worker lease and refresh the spawn cooldown timestamp."""
    now = time.time() if now_ts is None else now_ts
    conn.execute("DELETE FROM schema_meta WHERE key = ?", (_QUOTA_WORKER_LEASE_KEY,))
    _set_schema_meta(conn, _QUOTA_COOLDOWN_KEY, f"{now + max(cooldown_seconds, 0):.6f}")


def load_quota_poll_status(conn: sqlite3.Connection) -> QuotaPollStatus:
    """Load persisted quota poll timestamps, last error, and failure count from `schema_meta`."""
    rows = conn.execute(
        """
        SELECT key, value FROM schema_meta
        WHERE key IN (
            'quota_last_attempt_at',
            'quota_last_success_at',
            'quota_last_error',
            'quota_consecutive_failures'
        )
        """,
    ).fetchall()
    mapping = {str(r["key"]): str(r["value"]) for r in rows}
    raw_failures = mapping.get("quota_consecutive_failures", "0")
    try:
        failures = max(int(raw_failures), 0)
    except ValueError:
        failures = 0
    last_attempt = mapping.get("quota_last_attempt_at") or None
    last_success = mapping.get("quota_last_success_at") or None
    last_error = mapping.get("quota_last_error") or None
    return QuotaPollStatus(
        last_attempt_at=last_attempt,
        last_success_at=last_success,
        last_error=last_error,
        consecutive_failures=failures,
    )


def record_quota_poll_failure(
    conn: sqlite3.Connection,
    *,
    error_message: str,
    attempted_at: str,
) -> QuotaPollStatus:
    """Record a failed quota poll in `schema_meta` while preserving `last_success_at`."""
    prev = load_quota_poll_status(conn)
    next_failures = prev.consecutive_failures + 1
    trimmed = " ".join(error_message.split())[:_QUOTA_MAX_ERROR_LEN] or "Unknown quota poll failure"
    _set_schema_meta(conn, "quota_last_attempt_at", attempted_at)
    _set_schema_meta(conn, "quota_last_error", trimmed)
    _set_schema_meta(conn, "quota_consecutive_failures", str(next_failures))
    return QuotaPollStatus(
        last_attempt_at=attempted_at,
        last_success_at=prev.last_success_at,
        last_error=trimmed,
        consecutive_failures=next_failures,
    )


def record_quota_poll_success(
    conn: sqlite3.Connection,
    samples: Sequence[QuotaBucketSample],
    *,
    sampled_at: str,
) -> tuple[int, int]:
    """Upsert live quota readings, cycles, and deduplicated burndown snapshots.

    Returns `(cycles_touched, snapshots_inserted)`.
    """
    cycles_touched = 0
    snapshots_inserted = 0

    for sample in samples:
        conn.execute(
            """
            INSERT INTO quota_latest (
                bucket_id, group_name, bucket_name, window_type,
                models_description, remaining_fraction, reset_time, sampled_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(bucket_id) DO UPDATE SET
                group_name = excluded.group_name,
                bucket_name = excluded.bucket_name,
                window_type = excluded.window_type,
                models_description = excluded.models_description,
                remaining_fraction = excluded.remaining_fraction,
                reset_time = excluded.reset_time,
                sampled_at = excluded.sampled_at
            """,
            (
                sample.bucket_id,
                sample.group_name,
                sample.bucket_name,
                sample.window_type,
                sample.models_description,
                sample.remaining_fraction,
                sample.reset_time,
                sampled_at,
            ),
        )

        canonical_reset = sample.reset_time
        if sample.reset_time is not None:
            existing_cycle = _find_matching_cycle_reset(
                conn,
                bucket_id=sample.bucket_id,
                reset_time=sample.reset_time,
            )
            if existing_cycle is None:
                window_start = _compute_window_start(sample.reset_time, sample.window_type)
                exhausted_at = sampled_at if sample.remaining_fraction <= QUOTA_EXHAUSTED_EPS else None
                conn.execute(
                    """
                    INSERT INTO quota_cycles (
                        bucket_id, reset_time, window_start, window_type,
                        group_name, bucket_name, models_description,
                        first_sampled_at, last_sampled_at,
                        first_remaining_fraction, last_remaining_fraction, min_remaining_fraction,
                        exhausted_at, sample_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                    """,
                    (
                        sample.bucket_id,
                        sample.reset_time,
                        window_start,
                        sample.window_type,
                        sample.group_name,
                        sample.bucket_name,
                        sample.models_description,
                        sampled_at,
                        sampled_at,
                        sample.remaining_fraction,
                        sample.remaining_fraction,
                        sample.remaining_fraction,
                        exhausted_at,
                    ),
                )
            else:
                canonical_reset = str(existing_cycle["reset_time"])
                ex_first_at = str(existing_cycle["first_sampled_at"])
                ex_last_at = str(existing_cycle["last_sampled_at"])
                ex_first_rem = float(existing_cycle["first_remaining_fraction"])
                ex_last_rem = float(existing_cycle["last_remaining_fraction"])
                ex_min_rem = float(existing_cycle["min_remaining_fraction"])
                ex_exhausted_at = str(existing_cycle["exhausted_at"]) if existing_cycle["exhausted_at"] else None
                ex_count = int(existing_cycle["sample_count"])

                first_at, first_rem = (
                    (sampled_at, sample.remaining_fraction) if sampled_at < ex_first_at else (ex_first_at, ex_first_rem)
                )
                last_at, last_rem = (
                    (sampled_at, sample.remaining_fraction) if sampled_at >= ex_last_at else (ex_last_at, ex_last_rem)
                )
                min_rem = min(ex_min_rem, sample.remaining_fraction)
                if sample.remaining_fraction <= QUOTA_EXHAUSTED_EPS:
                    exhausted_at = (
                        sampled_at if ex_exhausted_at is None or sampled_at < ex_exhausted_at else ex_exhausted_at
                    )
                else:
                    exhausted_at = ex_exhausted_at

                conn.execute(
                    """
                    UPDATE quota_cycles SET
                        group_name = ?,
                        bucket_name = ?,
                        models_description = COALESCE(?, models_description),
                        first_sampled_at = ?,
                        last_sampled_at = ?,
                        first_remaining_fraction = ?,
                        last_remaining_fraction = ?,
                        min_remaining_fraction = ?,
                        exhausted_at = ?,
                        sample_count = ?
                    WHERE bucket_id = ? AND reset_time = ?
                    """,
                    (
                        sample.group_name,
                        sample.bucket_name,
                        sample.models_description,
                        first_at,
                        last_at,
                        first_rem,
                        last_rem,
                        min_rem,
                        exhausted_at,
                        ex_count + 1,
                        sample.bucket_id,
                        canonical_reset,
                    ),
                )
            cycles_touched += 1

        prev_snap = conn.execute(
            """
            SELECT reset_time, remaining_fraction
            FROM quota_snapshots
            WHERE bucket_id = ?
            ORDER BY sampled_at DESC, id DESC
            LIMIT 1
            """,
            (sample.bucket_id,),
        ).fetchone()

        should_insert = False
        if prev_snap is None:
            should_insert = True
        else:
            prev_reset = str(prev_snap["reset_time"]) if prev_snap["reset_time"] is not None else None
            prev_rem = float(prev_snap["remaining_fraction"])
            if prev_reset != canonical_reset or abs(sample.remaining_fraction - prev_rem) >= QUOTA_SNAPSHOT_MIN_DELTA:
                should_insert = True

        if should_insert:
            conn.execute(
                """
                INSERT INTO quota_snapshots (
                    sampled_at, bucket_id, reset_time, window_type, group_name, remaining_fraction
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    sampled_at,
                    sample.bucket_id,
                    canonical_reset,
                    sample.window_type,
                    sample.group_name,
                    sample.remaining_fraction,
                ),
            )
            snapshots_inserted += 1

    _set_schema_meta(conn, "quota_last_attempt_at", sampled_at)
    _set_schema_meta(conn, "quota_last_success_at", sampled_at)
    _set_schema_meta(conn, "quota_last_error", "")
    _set_schema_meta(conn, "quota_consecutive_failures", "0")
    return (cycles_touched, snapshots_inserted)
