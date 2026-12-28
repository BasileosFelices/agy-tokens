"""Single-conversation hook sync and full historical backfill engine."""

import os
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from agy_tokens.api import ApiConversationMeta, ConversationApiClient
from agy_tokens.config import AppConfig
from agy_tokens.db import (
    ConversationUpsert,
    SyncFileState,
    inherit_subagent_projects,
    load_sync_state,
    open_db,
    upsert_conversation,
    upsert_invocations,
    upsert_projects,
    upsert_sync_state,
    write_transaction,
)
from agy_tokens.projects import (
    NO_PROJECT_ID,
    NO_PROJECT_NAME,
    ProjectInfo,
    load_projects,
    normalize_fs_path,
    resolve_project_for_workspaces,
)
from agy_tokens.time_utils import parse_utc_timestamp
from agy_tokens.transcript import (
    MAX_SANE_MODEL_SECONDS,
    InvocationRecord,
    ParsedTranscript,
    SpawnedChild,
    clean_prompt_preview,
    infer_conversation_id,
    infer_source_app,
    parse_transcript_file,
)


@dataclass(frozen=True, slots=True)
class SyncReport:
    """Summary counters produced by `sync_all` or `sync_single_transcript`."""

    transcripts_found: int
    transcripts_parsed: int
    transcripts_skipped: int
    invocations_inserted: int
    invocations_updated: int
    api_enriched: int
    bad_lines: int


def _resolve_project_name(project_id: str | None, projects: dict[str, ProjectInfo]) -> str | None:
    if project_id is None:
        return None
    if project_id in projects:
        return projects[project_id].name
    if project_id == NO_PROJECT_ID:
        return NO_PROJECT_NAME
    return project_id


def _resolve_title(
    api_meta: ApiConversationMeta | None,
    parsed: ParsedTranscript,
    last_user_input: str | None,
) -> tuple[str | None, str | None]:
    if api_meta is not None and api_meta.title:
        return api_meta.title, api_meta.title_source
    if parsed.first_user_prompt:
        return parsed.first_user_prompt, "transcript"
    if last_user_input:
        cleaned = clean_prompt_preview(last_user_input)
        if cleaned:
            return cleaned, "hook"
    return None, None


def _resolve_single_project(
    conv_id: str,
    api_meta: ApiConversationMeta | None,
    norm_workspaces: tuple[str, ...],
    projects: dict[str, ProjectInfo],
) -> tuple[str, str | None, bool]:
    if api_meta is not None and api_meta.project_id is not None:
        pid = api_meta.project_id
        return pid, _resolve_project_name(pid, projects), True

    # Only honor ANTIGRAVITY_PROJECT_ID when it belongs to this conversation and names a real project
    # (never let an outer shell's "outside-of-project" override explicit hook workspacePaths).
    env_pid = os.environ.get("ANTIGRAVITY_PROJECT_ID", "").strip()
    env_cid = os.environ.get("ANTIGRAVITY_CONVERSATION_ID", "").strip()
    if env_pid and env_pid != NO_PROJECT_ID and (not env_cid or env_cid == conv_id):
        pid, pname = resolve_project_for_workspaces(norm_workspaces, projects, explicit_project_id=env_pid)
        return pid, pname, True

    pid, pname = resolve_project_for_workspaces(norm_workspaces, projects)
    return pid, pname, False


def _apply_stop_timing(
    parsed: ParsedTranscript,
    stop_completed_at: datetime | None,
) -> tuple[InvocationRecord, ...]:
    if stop_completed_at is None or not parsed.last_step_is_open_planner or not parsed.invocations:
        return parsed.invocations
    last = parsed.invocations[-1]
    if last.model_seconds is not None:
        return parsed.invocations
    try:
        delta = round((stop_completed_at - parse_utc_timestamp(last.created_at)).total_seconds())
    except ValueError:
        return parsed.invocations
    if 0 <= delta <= MAX_SANE_MODEL_SECONDS:
        return (*parsed.invocations[:-1], replace(last, model_seconds=delta))
    return parsed.invocations


def _apply_spawned_children(
    conn: sqlite3.Connection,
    *,
    parent_conversation_id: str,
    root_conversation_id: str,
    source_app: str,
    children: Sequence[SpawnedChild],
) -> None:
    for child in children:
        if child.conversation_id == parent_conversation_id:
            continue
        norm_ws = tuple(dict.fromkeys(normalize_fs_path(p) for p in child.workspace_paths if p and p.strip()))
        upsert_conversation(
            conn,
            ConversationUpsert(
                conversation_id=child.conversation_id,
                root_conversation_id=root_conversation_id,
                parent_conversation_id=parent_conversation_id,
                title=child.agent_name,
                title_source="agent_name" if child.agent_name else None,
                workspace_paths=norm_ws,
                source_app=source_app,
            ),
        )


def sync_single_transcript(
    config: AppConfig,
    *,
    transcript_path: Path,
    conversation_id: str | None = None,
    root_conversation_id: str | None = None,
    workspace_paths: Sequence[str] = (),
    last_user_input: str | None = None,
    use_api: bool = True,
    stop_completed_at: datetime | None = None,
) -> SyncReport:
    """Sync one `transcript.jsonl` into SQLite (fast path used by the `Stop` hook)."""
    expanded_path = transcript_path.expanduser()
    if not expanded_path.is_file():
        return SyncReport(0, 0, 0, 0, 0, 0, 0)

    conv_id = (conversation_id or "").strip() or infer_conversation_id(expanded_path)
    source_app = infer_source_app(expanded_path)
    projects = load_projects(config.projects_dir)
    parsed = parse_transcript_file(expanded_path, conversation_id=conv_id)
    stat = expanded_path.stat()

    api_meta: ApiConversationMeta | None = None
    if use_api:
        client = ConversationApiClient.from_env(timeout=1.0)
        if client is not None:
            api_meta = client.get_conversation(conv_id)

    norm_workspaces = tuple(dict.fromkeys(normalize_fs_path(p) for p in workspace_paths if p and p.strip()))
    project_id, project_name, authoritative = _resolve_single_project(conv_id, api_meta, norm_workspaces, projects)
    title, title_source = _resolve_title(api_meta, parsed, last_user_input)

    effective_root = (
        (api_meta.root_conversation_id if api_meta is not None else None)
        or (root_conversation_id.strip() if root_conversation_id and root_conversation_id.strip() else None)
        or conv_id
    )
    parent_id = api_meta.parent_conversation_id if api_meta is not None else None

    conn = open_db(config.db_path)
    try:
        with write_transaction(conn):
            upsert_projects(conn, projects)
            upsert_conversation(
                conn,
                ConversationUpsert(
                    conversation_id=conv_id,
                    root_conversation_id=effective_root,
                    parent_conversation_id=parent_id,
                    project_id=project_id,
                    project_name=project_name,
                    project_is_authoritative=authoritative,
                    title=title,
                    title_source=title_source,
                    workspace_paths=norm_workspaces,
                    source_app=source_app,
                    transcript_path=str(expanded_path),
                    first_seen_at=parsed.first_seen_at or (api_meta.create_time if api_meta else None),
                    last_seen_at=parsed.last_seen_at or (api_meta.update_time if api_meta else None),
                ),
            )
            invocations = _apply_stop_timing(parsed, stop_completed_at)
            inserted, updated = upsert_invocations(conn, invocations)
            _apply_spawned_children(
                conn,
                parent_conversation_id=conv_id,
                root_conversation_id=effective_root,
                source_app=source_app,
                children=parsed.spawned_children,
            )
            inherit_subagent_projects(conn)
            upsert_sync_state(
                conn,
                SyncFileState(
                    transcript_path=str(expanded_path),
                    conversation_id=conv_id,
                    file_size=stat.st_size,
                    mtime_ns=stat.st_mtime_ns,
                ),
            )
    finally:
        conn.close()

    return SyncReport(
        transcripts_found=1,
        transcripts_parsed=1,
        transcripts_skipped=0,
        invocations_inserted=inserted,
        invocations_updated=updated,
        api_enriched=1 if api_meta is not None else 0,
        bad_lines=parsed.bad_lines,
    )


def _discover_transcripts(brain_dirs: Sequence[tuple[str, Path]]) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    for source_app, brain_dir in brain_dirs:
        if not brain_dir.is_dir():
            continue
        for transcript_path in sorted(brain_dir.glob("*/.system_generated/logs/transcript.jsonl")):
            if transcript_path.is_file() and transcript_path not in seen:
                seen.add(transcript_path)
                found.append((source_app, transcript_path))
    return found


def _fetch_api_metadata(
    api_client: ConversationApiClient | None,
    transcripts: Sequence[tuple[str, Path]],
    *,
    force: bool,
    existing_convs: set[str],
    unenriched_convs: set[str],
    prev_states: dict[str, SyncFileState],
) -> dict[str, ApiConversationMeta]:
    if api_client is None:
        return {}
    api_by_id = api_client.list_conversations(include_archived=True)
    for _source_app, tpath in transcripts:
        cid = infer_conversation_id(tpath)
        if cid in api_by_id:
            continue
        if not force and cid not in unenriched_convs and cid in existing_convs and str(tpath) in prev_states:
            continue
        fetched = api_client.get_conversation(cid)
        if fetched is not None:
            api_by_id[cid] = fetched
    return api_by_id


def _upsert_root_api_metadata(
    conn: sqlite3.Connection,
    api_by_id: dict[str, ApiConversationMeta],
    projects: dict[str, ProjectInfo],
) -> None:
    for api_meta in api_by_id.values():
        if api_meta.root_conversation_id != api_meta.conversation_id:
            continue
        upsert_conversation(
            conn,
            ConversationUpsert(
                conversation_id=api_meta.conversation_id,
                root_conversation_id=api_meta.root_conversation_id,
                parent_conversation_id=api_meta.parent_conversation_id,
                project_id=api_meta.project_id,
                project_name=_resolve_project_name(api_meta.project_id, projects),
                project_is_authoritative=api_meta.project_id is not None,
                title=api_meta.title,
                title_source=api_meta.title_source,
                first_seen_at=api_meta.create_time,
                last_seen_at=api_meta.update_time,
            ),
        )


def _sync_transcript_entry(
    conn: sqlite3.Connection,
    *,
    source_app: str,
    tpath: Path,
    api_meta: ApiConversationMeta | None,
    projects: dict[str, ProjectInfo],
    unchanged: bool,
) -> tuple[bool, int, int, int]:
    """Sync one transcript entry inside an open transaction.

    Returns `(was_parsed, inserted, updated, bad_lines)`.
    """
    conv_id = infer_conversation_id(tpath)
    path_str = str(tpath)

    if unchanged:
        if api_meta is not None:
            upsert_conversation(
                conn,
                ConversationUpsert(
                    conversation_id=conv_id,
                    root_conversation_id=api_meta.root_conversation_id,
                    parent_conversation_id=api_meta.parent_conversation_id,
                    project_id=api_meta.project_id,
                    project_name=_resolve_project_name(api_meta.project_id, projects),
                    project_is_authoritative=api_meta.project_id is not None,
                    title=api_meta.title,
                    title_source=api_meta.title_source,
                    source_app=source_app,
                    transcript_path=path_str,
                    first_seen_at=api_meta.create_time,
                    last_seen_at=api_meta.update_time,
                ),
            )
        return (False, 0, 0, 0)

    stat = tpath.stat()
    parsed = parse_transcript_file(tpath, conversation_id=conv_id)
    project_id = api_meta.project_id if api_meta is not None else None
    project_name = _resolve_project_name(project_id, projects)
    title, title_source = _resolve_title(api_meta, parsed, None)

    effective_root = api_meta.root_conversation_id if api_meta is not None else conv_id
    upsert_conversation(
        conn,
        ConversationUpsert(
            conversation_id=conv_id,
            root_conversation_id=effective_root,
            parent_conversation_id=api_meta.parent_conversation_id if api_meta is not None else None,
            project_id=project_id,
            project_name=project_name,
            project_is_authoritative=project_id is not None,
            title=title,
            title_source=title_source,
            source_app=source_app,
            transcript_path=path_str,
            first_seen_at=parsed.first_seen_at or (api_meta.create_time if api_meta else None),
            last_seen_at=parsed.last_seen_at or (api_meta.update_time if api_meta else None),
        ),
    )
    ins, upd = upsert_invocations(conn, parsed.invocations)
    _apply_spawned_children(
        conn,
        parent_conversation_id=conv_id,
        root_conversation_id=effective_root,
        source_app=source_app,
        children=parsed.spawned_children,
    )
    upsert_sync_state(
        conn,
        SyncFileState(
            transcript_path=path_str,
            conversation_id=conv_id,
            file_size=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
        ),
    )
    return (True, ins, upd, parsed.bad_lines)


def sync_all(config: AppConfig, *, force: bool = False, use_api: bool = True) -> SyncReport:
    """Scan all configured Antigravity brain directories and sync transcripts into SQLite."""
    projects = load_projects(config.projects_dir)
    transcripts = _discover_transcripts(config.brain_dirs)
    api_client = ConversationApiClient.from_env(timeout=5.0) if use_api else None

    conn = open_db(config.db_path)
    try:
        prev_states = {} if force else load_sync_state(conn)
        existing_convs: set[str] = {
            row["conversation_id"] for row in conn.execute("SELECT conversation_id FROM conversations")
        }
        unenriched_convs: set[str] = {
            row["conversation_id"]
            for row in conn.execute(
                """
                SELECT conversation_id FROM conversations
                WHERE project_id IS NULL OR (is_subagent = 1 AND parent_conversation_id IS NULL)
                """,
            )
        }
        api_by_id = _fetch_api_metadata(
            api_client,
            transcripts,
            force=force,
            existing_convs=existing_convs,
            unenriched_convs=unenriched_convs,
            prev_states=prev_states,
        )

        parsed_count = 0
        skipped_count = 0
        inserted_total = 0
        updated_total = 0
        api_enriched = 0
        bad_lines_total = 0

        with write_transaction(conn):
            upsert_projects(conn, projects)
            _upsert_root_api_metadata(conn, api_by_id, projects)

            for source_app, tpath in transcripts:
                conv_id = infer_conversation_id(tpath)
                stat = tpath.stat()
                api_meta = api_by_id.get(conv_id)
                if api_meta is not None:
                    api_enriched += 1

                cached = prev_states.get(str(tpath))
                unchanged = (
                    not force
                    and cached is not None
                    and cached.file_size == stat.st_size
                    and cached.mtime_ns == stat.st_mtime_ns
                    and conv_id in existing_convs
                )
                was_parsed, ins, upd, bad_lines = _sync_transcript_entry(
                    conn,
                    source_app=source_app,
                    tpath=tpath,
                    api_meta=api_meta,
                    projects=projects,
                    unchanged=unchanged,
                )
                if was_parsed:
                    parsed_count += 1
                    inserted_total += ins
                    updated_total += upd
                    bad_lines_total += bad_lines
                else:
                    skipped_count += 1

            inherit_subagent_projects(conn)
    finally:
        conn.close()

    return SyncReport(
        transcripts_found=len(transcripts),
        transcripts_parsed=parsed_count,
        transcripts_skipped=skipped_count,
        invocations_inserted=inserted_total,
        invocations_updated=updated_total,
        api_enriched=api_enriched,
        bad_lines=bad_lines_total,
    )
