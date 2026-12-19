"""SQLite WAL storage, schema initialization, and idempotent upserts."""

import json
import sqlite3
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from agy_tokens.exceptions import StorageError
from agy_tokens.projects import NO_PROJECT_ID, ProjectInfo
from agy_tokens.time_utils import utc_now_iso
from agy_tokens.transcript import InvocationRecord

SCHEMA_VERSION = "1"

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


def open_db(db_path: Path, *, readonly: bool = False) -> sqlite3.Connection:
    """Open SQLite in WAL mode with explicit transaction control (`isolation_level=None`)."""
    try:
        if readonly:
            uri = f"file:{db_path.as_posix()}?mode=ro"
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
        project_name = meta.project_name or existing_pname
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
    """Propagate root conversation's project onto subagents that lack a concrete project."""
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
          AND (project_id IS NULL OR project_id = ?)
          AND EXISTS (
              SELECT 1 FROM conversations r
              WHERE r.conversation_id = conversations.root_conversation_id
                AND r.project_id IS NOT NULL
                AND r.project_id != ?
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
