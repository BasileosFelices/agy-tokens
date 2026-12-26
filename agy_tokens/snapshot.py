"""Versioned `.json.gz` snapshot serialization, AES-256-GCM encryption, export, and idempotent merge."""

import base64
import gzip
import hashlib
import json
import os
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from agy_tokens.config import AppConfig, SyncConfig
from agy_tokens.db import (
    ConversationUpsert,
    ProjectMergeRow,
    QuotaCycleMergeRow,
    QuotaLatestMergeRow,
    QuotaSnapshotMergeRow,
    has_heavy_media_column,
    has_invocation_timing_columns,
    inherit_subagent_projects,
    merge_conversation,
    merge_projects,
    merge_quota_cycles,
    merge_quota_latest,
    merge_quota_snapshots,
    open_db,
    open_memory_db,
    record_remote_export,
    record_remote_import,
    upsert_invocations,
    write_transaction,
)
from agy_tokens.exceptions import SnapshotError, ValidationError
from agy_tokens.storage import (
    LocalDirStore,
    SnapshotStore,
    open_snapshot_store,
    snapshot_filename,
    write_bytes_atomic,
)
from agy_tokens.time_utils import utc_now_iso
from agy_tokens.transcript import InvocationRecord

SNAPSHOT_FORMAT_VERSION = 1
ENCRYPTED_MAGIC = b"AGYS1"
_KDF_RAW = 0
_KDF_SCRYPT = 1
_AES_KEY_BYTES = 32
_NONCE_BYTES = 12
_SALT_BYTES = 16
_GCM_TAG_BYTES = 16
_SCRYPT_N = 16_384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_MAXMEM = 64 * 1024 * 1024
_BASE64_KEY_PREFIX = "base64:"


@dataclass(frozen=True, slots=True)
class SnapshotPayload:
    """In-memory representation of a version-1 agy-tokens snapshot."""

    format_version: int
    device_id: str
    exported_at: str
    redacted_titles: bool
    projects: tuple[ProjectMergeRow, ...]
    conversations: tuple[ConversationUpsert, ...]
    invocations: tuple[InvocationRecord, ...]
    quota_latest: tuple[QuotaLatestMergeRow, ...]
    quota_cycles: tuple[QuotaCycleMergeRow, ...]
    quota_snapshots: tuple[QuotaSnapshotMergeRow, ...]


@dataclass(frozen=True, slots=True)
class ExportReport:
    """Summary counters produced by `export_snapshot`."""

    device_id: str
    destination: str
    exported_at: str
    encrypted: bool
    redacted_titles: bool
    bytes_written: int
    projects: int
    conversations: int
    invocations: int
    quota_latest: int
    quota_cycles: int
    quota_snapshots: int
    removed_counterpart: str | None = None
    cleanup_warning: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "device_id": self.device_id,
            "destination": self.destination,
            "exported_at": self.exported_at,
            "encrypted": self.encrypted,
            "redacted_titles": self.redacted_titles,
            "bytes_written": self.bytes_written,
            "projects": self.projects,
            "conversations": self.conversations,
            "invocations": self.invocations,
            "quota_latest": self.quota_latest,
            "quota_cycles": self.quota_cycles,
            "quota_snapshots": self.quota_snapshots,
            "removed_counterpart": self.removed_counterpart,
            "cleanup_warning": self.cleanup_warning,
        }


@dataclass(frozen=True, slots=True)
class MergeSourceReport:
    """Per-snapshot counts recorded during a merge operation."""

    source: str
    device_id: str
    exported_at: str
    encrypted: bool
    projects_inserted: int = 0
    projects_updated: int = 0
    conversations_inserted: int = 0
    conversations_updated: int = 0
    invocations_inserted: int = 0
    invocations_updated: int = 0
    quota_latest_inserted: int = 0
    quota_latest_updated: int = 0
    quota_cycles_inserted: int = 0
    quota_cycles_updated: int = 0
    quota_snapshots_inserted: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "source": self.source,
            "device_id": self.device_id,
            "exported_at": self.exported_at,
            "encrypted": self.encrypted,
            "projects_inserted": self.projects_inserted,
            "projects_updated": self.projects_updated,
            "conversations_inserted": self.conversations_inserted,
            "conversations_updated": self.conversations_updated,
            "invocations_inserted": self.invocations_inserted,
            "invocations_updated": self.invocations_updated,
            "quota_latest_inserted": self.quota_latest_inserted,
            "quota_latest_updated": self.quota_latest_updated,
            "quota_cycles_inserted": self.quota_cycles_inserted,
            "quota_cycles_updated": self.quota_cycles_updated,
            "quota_snapshots_inserted": self.quota_snapshots_inserted,
        }


@dataclass(frozen=True, slots=True)
class MergeReport:
    """Aggregated summary returned by `merge_snapshots`."""

    dry_run: bool
    sources_merged: tuple[MergeSourceReport, ...]
    sources_skipped_self: int = 0

    @property
    def projects_inserted(self) -> int:
        return sum(s.projects_inserted for s in self.sources_merged)

    @property
    def projects_updated(self) -> int:
        return sum(s.projects_updated for s in self.sources_merged)

    @property
    def conversations_inserted(self) -> int:
        return sum(s.conversations_inserted for s in self.sources_merged)

    @property
    def conversations_updated(self) -> int:
        return sum(s.conversations_updated for s in self.sources_merged)

    @property
    def invocations_inserted(self) -> int:
        return sum(s.invocations_inserted for s in self.sources_merged)

    @property
    def invocations_updated(self) -> int:
        return sum(s.invocations_updated for s in self.sources_merged)

    @property
    def quota_latest_inserted(self) -> int:
        return sum(s.quota_latest_inserted for s in self.sources_merged)

    @property
    def quota_latest_updated(self) -> int:
        return sum(s.quota_latest_updated for s in self.sources_merged)

    @property
    def quota_cycles_inserted(self) -> int:
        return sum(s.quota_cycles_inserted for s in self.sources_merged)

    @property
    def quota_cycles_updated(self) -> int:
        return sum(s.quota_cycles_updated for s in self.sources_merged)

    @property
    def quota_snapshots_inserted(self) -> int:
        return sum(s.quota_snapshots_inserted for s in self.sources_merged)

    def to_dict(self) -> dict[str, object]:
        return {
            "dry_run": self.dry_run,
            "snapshots_merged": len(self.sources_merged),
            "snapshots_skipped_self": self.sources_skipped_self,
            "totals": {
                "projects_inserted": self.projects_inserted,
                "projects_updated": self.projects_updated,
                "conversations_inserted": self.conversations_inserted,
                "conversations_updated": self.conversations_updated,
                "invocations_inserted": self.invocations_inserted,
                "invocations_updated": self.invocations_updated,
                "quota_latest_inserted": self.quota_latest_inserted,
                "quota_latest_updated": self.quota_latest_updated,
                "quota_cycles_inserted": self.quota_cycles_inserted,
                "quota_cycles_updated": self.quota_cycles_updated,
                "quota_snapshots_inserted": self.quota_snapshots_inserted,
            },
            "sources": [s.to_dict() for s in self.sources_merged],
        }


def generate_encryption_key() -> str:
    """Generate a fresh 256-bit random encryption key formatted as `base64:<...>`."""
    return f"{_BASE64_KEY_PREFIX}{base64.b64encode(os.urandom(_AES_KEY_BYTES)).decode('ascii')}"


def resolve_encryption_key(sync_config: SyncConfig) -> str | None:
    """Load the configured inline encryption key or key file contents."""
    if sync_config.encryption_key is not None:
        cleaned = sync_config.encryption_key.strip()
        return cleaned or None
    if sync_config.encryption_key_file is not None:
        path = sync_config.encryption_key_file
        if not path.is_file():
            raise SnapshotError(f"Encryption key file not found: {path}")
        try:
            text = path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise SnapshotError(f"Failed to read encryption key file {path}: {exc}") from exc
        if not text:
            raise SnapshotError(f"Encryption key file is empty: {path}")
        return text
    return None


def _parse_encryption_key(raw_key: str) -> tuple[int, bytes]:
    cleaned = raw_key.strip()
    if not cleaned:
        raise ValidationError("Encryption key must not be empty.")
    if cleaned.lower().startswith(_BASE64_KEY_PREFIX):
        b64_part = cleaned[len(_BASE64_KEY_PREFIX) :].strip()
        try:
            key_bytes = base64.b64decode(b64_part, validate=True)
        except ValueError as exc:
            raise ValidationError(f"Invalid base64 encryption key: {exc}") from exc
        if len(key_bytes) != _AES_KEY_BYTES:
            raise ValidationError(
                f"Invalid base64 encryption key length: expected {_AES_KEY_BYTES} bytes (256-bit), "
                f"got {len(key_bytes)} bytes.",
            )
        return (_KDF_RAW, key_bytes)
    return (_KDF_SCRYPT, cleaned.encode("utf-8"))


def _derive_scrypt_key(passphrase: bytes, salt: bytes) -> bytes:
    return hashlib.scrypt(
        passphrase,
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        maxmem=_SCRYPT_MAXMEM,
        dklen=_AES_KEY_BYTES,
    )


def encrypt_snapshot_bytes(plaintext_gz: bytes, raw_key: str) -> bytes:
    """Encrypt gzipped snapshot bytes into a self-describing `AGYS1` AES-256-GCM envelope."""
    kdf_mode, secret = _parse_encryption_key(raw_key)
    nonce = os.urandom(_NONCE_BYTES)
    if kdf_mode == _KDF_RAW:
        header = ENCRYPTED_MAGIC + bytes([_KDF_RAW]) + nonce
        aes_key = secret
    else:
        salt = os.urandom(_SALT_BYTES)
        header = ENCRYPTED_MAGIC + bytes([_KDF_SCRYPT]) + salt + nonce
        aes_key = _derive_scrypt_key(secret, salt)
    ciphertext = AESGCM(aes_key).encrypt(nonce, plaintext_gz, header)
    return header + ciphertext


def decrypt_snapshot_bytes(envelope: bytes, raw_key: str) -> bytes:
    """Decrypt an `AGYS1` AES-256-GCM snapshot envelope back into gzipped bytes."""
    min_raw_len = len(ENCRYPTED_MAGIC) + 1 + _NONCE_BYTES + _GCM_TAG_BYTES
    if not envelope.startswith(ENCRYPTED_MAGIC) or len(envelope) < min_raw_len:
        raise SnapshotError("Corrupted encrypted snapshot envelope.")

    kdf_mode = envelope[len(ENCRYPTED_MAGIC)]
    parsed_mode, secret = _parse_encryption_key(raw_key)
    offset = len(ENCRYPTED_MAGIC) + 1

    if kdf_mode == _KDF_RAW:
        if parsed_mode != _KDF_RAW:
            raise SnapshotError(
                "Snapshot was encrypted with a raw `base64:` key, but a passphrase was supplied.",
            )
        nonce = envelope[offset : offset + _NONCE_BYTES]
        header = envelope[: offset + _NONCE_BYTES]
        ciphertext = envelope[offset + _NONCE_BYTES :]
        aes_key = secret
    elif kdf_mode == _KDF_SCRYPT:
        min_scrypt_len = offset + _SALT_BYTES + _NONCE_BYTES + _GCM_TAG_BYTES
        if len(envelope) < min_scrypt_len:
            raise SnapshotError("Corrupted encrypted snapshot envelope (truncated scrypt header).")
        if parsed_mode != _KDF_SCRYPT:
            raise SnapshotError(
                "Snapshot was encrypted with a passphrase, but a raw `base64:` key was supplied.",
            )
        salt = envelope[offset : offset + _SALT_BYTES]
        nonce_start = offset + _SALT_BYTES
        nonce = envelope[nonce_start : nonce_start + _NONCE_BYTES]
        header = envelope[: nonce_start + _NONCE_BYTES]
        ciphertext = envelope[nonce_start + _NONCE_BYTES :]
        aes_key = _derive_scrypt_key(secret, salt)
    else:
        raise SnapshotError(f"Unsupported snapshot encryption KDF version: {kdf_mode}.")

    try:
        return AESGCM(aes_key).decrypt(nonce, ciphertext, header)
    except InvalidTag as exc:
        raise SnapshotError("Failed to decrypt snapshot: wrong encryption key or corrupted data.") from exc


def _decode_str_tuple(raw: object) -> tuple[str, ...]:
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return ()
        if isinstance(parsed, list):
            return tuple(item for item in parsed if isinstance(item, str) and item)
        return ()
    if isinstance(raw, list):
        return tuple(item for item in raw if isinstance(item, str) and item)
    return ()


def _opt_str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _opt_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value >= 0:
        return value
    return None


def _req_str(mapping: dict[str, object], key: str, *, context: str) -> str:
    val = mapping.get(key)
    if not isinstance(val, str):
        raise SnapshotError(f"Malformed snapshot {context}: missing string field `{key}`.")
    return val


def _req_int(mapping: dict[str, object], key: str, *, context: str) -> int:
    val = mapping.get(key)
    if isinstance(val, bool) or not isinstance(val, int):
        raise SnapshotError(f"Malformed snapshot {context}: missing integer field `{key}`.")
    return val


def _req_float(mapping: dict[str, object], key: str, *, context: str) -> float:
    val = mapping.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise SnapshotError(f"Malformed snapshot {context}: missing numeric field `{key}`.")
    return float(val)


def read_snapshot_payload(
    conn: sqlite3.Connection,
    *,
    device_id: str,
    redact_titles: bool = False,
    exported_at: str | None = None,
) -> SnapshotPayload:
    """Read all portable usage & quota tables from SQLite into a `SnapshotPayload`."""
    projects = tuple(
        ProjectMergeRow(
            project_id=str(r["project_id"]),
            name=str(r["name"]),
            workspace_paths=_decode_str_tuple(r["workspace_paths_json"]),
            updated_at=str(r["updated_at"]),
        )
        for r in conn.execute(
            "SELECT project_id, name, workspace_paths_json, updated_at FROM projects ORDER BY project_id",
        )
    )

    conversations = tuple(
        ConversationUpsert(
            conversation_id=str(r["conversation_id"]),
            root_conversation_id=str(r["root_conversation_id"]),
            parent_conversation_id=str(r["parent_conversation_id"]) if r["parent_conversation_id"] else None,
            project_id=str(r["project_id"]) if r["project_id"] else None,
            project_name=str(r["project_name"]) if r["project_name"] else None,
            title=None if redact_titles else (str(r["title"]) if r["title"] else None),
            title_source=None if redact_titles else (str(r["title_source"]) if r["title_source"] else None),
            workspace_paths=_decode_str_tuple(r["workspace_paths_json"]),
            source_app=str(r["source_app"]),
            transcript_path=None,
            first_seen_at=str(r["first_seen_at"]) if r["first_seen_at"] else None,
            last_seen_at=str(r["last_seen_at"]) if r["last_seen_at"] else None,
        )
        for r in conn.execute(
            """
            SELECT conversation_id, root_conversation_id, parent_conversation_id,
                   project_id, project_name, title, title_source,
                   workspace_paths_json, source_app, first_seen_at, last_seen_at
            FROM conversations
            ORDER BY conversation_id
            """,
        )
    )

    has_timings = has_invocation_timing_columns(conn)
    has_heavy = has_heavy_media_column(conn)
    timing_select = (
        "model_seconds, tool_seconds, user_wait_seconds"
        if has_timings
        else "NULL AS model_seconds, NULL AS tool_seconds, NULL AS user_wait_seconds"
    )
    heavy_select = "has_heavy_media" if has_heavy else "0 AS has_heavy_media"
    invocations = tuple(
        InvocationRecord(
            conversation_id=str(r["conversation_id"]),
            step_index=int(r["step_index"]),
            created_at=str(r["created_at"]),
            step_type=str(r["step_type"]),
            model=str(r["model"]),
            uncached_input_tokens=int(r["uncached_input_tokens"]),
            cache_read_tokens=int(r["cache_read_tokens"]),
            output_tokens=int(r["output_tokens"]),
            model_seconds=int(r["model_seconds"]) if r["model_seconds"] is not None else None,
            tool_seconds=int(r["tool_seconds"]) if r["tool_seconds"] is not None else None,
            user_wait_seconds=int(r["user_wait_seconds"]) if r["user_wait_seconds"] is not None else None,
            has_heavy_media=bool(r["has_heavy_media"]),
        )
        for r in conn.execute(
            f"""
            SELECT conversation_id, step_index, created_at, step_type, model,
                   uncached_input_tokens, cache_read_tokens, output_tokens,
                   {timing_select}, {heavy_select}
            FROM invocations
            ORDER BY conversation_id, step_index, created_at
            """,  # noqa: S608
        )
    )

    quota_latest = tuple(
        QuotaLatestMergeRow(
            bucket_id=str(r["bucket_id"]),
            group_name=str(r["group_name"]),
            bucket_name=str(r["bucket_name"]),
            window_type=str(r["window_type"]),
            models_description=str(r["models_description"]) if r["models_description"] else None,
            remaining_fraction=float(r["remaining_fraction"]),
            reset_time=str(r["reset_time"]) if r["reset_time"] else None,
            sampled_at=str(r["sampled_at"]),
        )
        for r in conn.execute(
            """
            SELECT bucket_id, group_name, bucket_name, window_type,
                   models_description, remaining_fraction, reset_time, sampled_at
            FROM quota_latest
            ORDER BY bucket_id
            """,
        )
    )

    quota_cycles = tuple(
        QuotaCycleMergeRow(
            bucket_id=str(r["bucket_id"]),
            reset_time=str(r["reset_time"]),
            window_start=str(r["window_start"]),
            window_type=str(r["window_type"]),
            group_name=str(r["group_name"]),
            bucket_name=str(r["bucket_name"]),
            models_description=str(r["models_description"]) if r["models_description"] else None,
            first_sampled_at=str(r["first_sampled_at"]),
            last_sampled_at=str(r["last_sampled_at"]),
            first_remaining_fraction=float(r["first_remaining_fraction"]),
            last_remaining_fraction=float(r["last_remaining_fraction"]),
            min_remaining_fraction=float(r["min_remaining_fraction"]),
            exhausted_at=str(r["exhausted_at"]) if r["exhausted_at"] else None,
            sample_count=int(r["sample_count"]),
        )
        for r in conn.execute(
            """
            SELECT bucket_id, reset_time, window_start, window_type,
                   group_name, bucket_name, models_description,
                   first_sampled_at, last_sampled_at,
                   first_remaining_fraction, last_remaining_fraction, min_remaining_fraction,
                   exhausted_at, sample_count
            FROM quota_cycles
            ORDER BY bucket_id, reset_time
            """,
        )
    )

    quota_snapshots = tuple(
        QuotaSnapshotMergeRow(
            sampled_at=str(r["sampled_at"]),
            bucket_id=str(r["bucket_id"]),
            reset_time=str(r["reset_time"]) if r["reset_time"] else None,
            window_type=str(r["window_type"]),
            group_name=str(r["group_name"]),
            remaining_fraction=float(r["remaining_fraction"]),
        )
        for r in conn.execute(
            """
            SELECT sampled_at, bucket_id, reset_time, window_type, group_name, remaining_fraction
            FROM quota_snapshots
            ORDER BY bucket_id, sampled_at
            """,
        )
    )

    return SnapshotPayload(
        format_version=SNAPSHOT_FORMAT_VERSION,
        device_id=device_id,
        exported_at=exported_at or utc_now_iso(),
        redacted_titles=redact_titles,
        projects=projects,
        conversations=conversations,
        invocations=invocations,
        quota_latest=quota_latest,
        quota_cycles=quota_cycles,
        quota_snapshots=quota_snapshots,
    )


def encode_snapshot_bytes(payload: SnapshotPayload, *, encryption_key: str | None = None) -> bytes:
    """Serialize a `SnapshotPayload` to gzipped JSON (optionally wrapped in AES-256-GCM)."""
    doc = {
        "format_version": payload.format_version,
        "device_id": payload.device_id,
        "exported_at": payload.exported_at,
        "redacted_titles": payload.redacted_titles,
        "projects": [
            {
                "project_id": p.project_id,
                "name": p.name,
                "workspace_paths": list(p.workspace_paths),
                "updated_at": p.updated_at,
            }
            for p in payload.projects
        ],
        "conversations": [
            {
                "conversation_id": c.conversation_id,
                "root_conversation_id": c.root_conversation_id,
                "parent_conversation_id": c.parent_conversation_id,
                "project_id": c.project_id,
                "project_name": c.project_name,
                "title": c.title,
                "title_source": c.title_source,
                "workspace_paths": list(c.workspace_paths),
                "source_app": c.source_app,
                "first_seen_at": c.first_seen_at,
                "last_seen_at": c.last_seen_at,
            }
            for c in payload.conversations
        ],
        "invocations": [
            {
                "conversation_id": inv.conversation_id,
                "step_index": inv.step_index,
                "created_at": inv.created_at,
                "step_type": inv.step_type,
                "model": inv.model,
                "uncached_input_tokens": inv.uncached_input_tokens,
                "cache_read_tokens": inv.cache_read_tokens,
                "output_tokens": inv.output_tokens,
                **({"model_seconds": inv.model_seconds} if inv.model_seconds is not None else {}),
                **({"tool_seconds": inv.tool_seconds} if inv.tool_seconds is not None else {}),
                **({"user_wait_seconds": inv.user_wait_seconds} if inv.user_wait_seconds is not None else {}),
                **({"has_heavy_media": True} if inv.has_heavy_media else {}),
            }
            for inv in payload.invocations
        ],
        "quota_latest": [
            {
                "bucket_id": ql.bucket_id,
                "group_name": ql.group_name,
                "bucket_name": ql.bucket_name,
                "window_type": ql.window_type,
                "models_description": ql.models_description,
                "remaining_fraction": ql.remaining_fraction,
                "reset_time": ql.reset_time,
                "sampled_at": ql.sampled_at,
            }
            for ql in payload.quota_latest
        ],
        "quota_cycles": [
            {
                "bucket_id": qc.bucket_id,
                "reset_time": qc.reset_time,
                "window_start": qc.window_start,
                "window_type": qc.window_type,
                "group_name": qc.group_name,
                "bucket_name": qc.bucket_name,
                "models_description": qc.models_description,
                "first_sampled_at": qc.first_sampled_at,
                "last_sampled_at": qc.last_sampled_at,
                "first_remaining_fraction": qc.first_remaining_fraction,
                "last_remaining_fraction": qc.last_remaining_fraction,
                "min_remaining_fraction": qc.min_remaining_fraction,
                "exhausted_at": qc.exhausted_at,
                "sample_count": qc.sample_count,
            }
            for qc in payload.quota_cycles
        ],
        "quota_snapshots": [
            {
                "sampled_at": qs.sampled_at,
                "bucket_id": qs.bucket_id,
                "reset_time": qs.reset_time,
                "window_type": qs.window_type,
                "group_name": qs.group_name,
                "remaining_fraction": qs.remaining_fraction,
            }
            for qs in payload.quota_snapshots
        ],
    }
    raw_json = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    compressed = gzip.compress(raw_json, compresslevel=6)
    if encryption_key is not None:
        return encrypt_snapshot_bytes(compressed, encryption_key)
    return compressed


def _parse_list_of_dicts(doc: dict[str, object], key: str) -> list[dict[str, object]]:
    raw = doc.get(key, [])
    if not isinstance(raw, list) or not all(isinstance(item, dict) for item in raw):
        raise SnapshotError(f"Malformed snapshot: `{key}` must be a JSON array of objects.")
    return raw


def decode_snapshot_bytes(data: bytes, *, encryption_key: str | None = None) -> tuple[SnapshotPayload, bool]:
    """Decode plaintext `.json.gz` or encrypted `AGYS1` bytes into `(SnapshotPayload, was_encrypted)`."""
    encrypted = data.startswith(ENCRYPTED_MAGIC)
    if encrypted:
        if not encryption_key:
            raise SnapshotError(
                "Snapshot is encrypted. Configure `encryption_key` / `encryption_key_file` in sync.json "
                "or set `AGY_TOKENS_SYNC_KEY` / `AGY_TOKENS_SYNC_KEY_FILE`.",
            )
        gz_bytes = decrypt_snapshot_bytes(data, encryption_key)
    else:
        gz_bytes = data

    try:
        json_bytes = gzip.decompress(gz_bytes)
    except (OSError, EOFError) as exc:
        raise SnapshotError(f"Failed to decompress snapshot gzip stream: {exc}") from exc

    try:
        doc = json.loads(json_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SnapshotError(f"Failed to parse snapshot JSON: {exc}") from exc

    if not isinstance(doc, dict):
        raise SnapshotError("Malformed snapshot: top-level JSON must be an object.")

    version = doc.get("format_version")
    if version != SNAPSHOT_FORMAT_VERSION:
        raise SnapshotError(
            f"Unsupported snapshot format_version {version!r} (expected {SNAPSHOT_FORMAT_VERSION}).",
        )

    device_id = _req_str(doc, "device_id", context="header")
    exported_at = _req_str(doc, "exported_at", context="header")
    redacted_titles = bool(doc.get("redacted_titles", False))

    projects = tuple(
        ProjectMergeRow(
            project_id=_req_str(p, "project_id", context="project"),
            name=_req_str(p, "name", context="project"),
            workspace_paths=_decode_str_tuple(p.get("workspace_paths")),
            updated_at=_req_str(p, "updated_at", context="project"),
        )
        for p in _parse_list_of_dicts(doc, "projects")
    )

    conversations = tuple(
        ConversationUpsert(
            conversation_id=_req_str(c, "conversation_id", context="conversation"),
            root_conversation_id=_opt_str(c.get("root_conversation_id")),
            parent_conversation_id=_opt_str(c.get("parent_conversation_id")),
            project_id=_opt_str(c.get("project_id")),
            project_name=_opt_str(c.get("project_name")),
            title=_opt_str(c.get("title")),
            title_source=_opt_str(c.get("title_source")),
            workspace_paths=_decode_str_tuple(c.get("workspace_paths")),
            source_app=_opt_str(c.get("source_app")) or "antigravity",
            transcript_path=None,
            first_seen_at=_opt_str(c.get("first_seen_at")),
            last_seen_at=_opt_str(c.get("last_seen_at")),
        )
        for c in _parse_list_of_dicts(doc, "conversations")
    )

    invocations = tuple(
        InvocationRecord(
            conversation_id=_req_str(inv, "conversation_id", context="invocation"),
            step_index=_req_int(inv, "step_index", context="invocation"),
            created_at=_req_str(inv, "created_at", context="invocation"),
            step_type=_req_str(inv, "step_type", context="invocation"),
            model=_req_str(inv, "model", context="invocation"),
            uncached_input_tokens=_req_int(inv, "uncached_input_tokens", context="invocation"),
            cache_read_tokens=_req_int(inv, "cache_read_tokens", context="invocation"),
            output_tokens=_req_int(inv, "output_tokens", context="invocation"),
            model_seconds=_opt_int(inv.get("model_seconds")),
            tool_seconds=_opt_int(inv.get("tool_seconds")),
            user_wait_seconds=_opt_int(inv.get("user_wait_seconds")),
            has_heavy_media=bool(inv.get("has_heavy_media", False)),
        )
        for inv in _parse_list_of_dicts(doc, "invocations")
    )

    quota_latest = tuple(
        QuotaLatestMergeRow(
            bucket_id=_req_str(ql, "bucket_id", context="quota_latest"),
            group_name=_req_str(ql, "group_name", context="quota_latest"),
            bucket_name=_req_str(ql, "bucket_name", context="quota_latest"),
            window_type=_req_str(ql, "window_type", context="quota_latest"),
            models_description=_opt_str(ql.get("models_description")),
            remaining_fraction=_req_float(ql, "remaining_fraction", context="quota_latest"),
            reset_time=_opt_str(ql.get("reset_time")),
            sampled_at=_req_str(ql, "sampled_at", context="quota_latest"),
        )
        for ql in _parse_list_of_dicts(doc, "quota_latest")
    )

    quota_cycles = tuple(
        QuotaCycleMergeRow(
            bucket_id=_req_str(qc, "bucket_id", context="quota_cycle"),
            reset_time=_req_str(qc, "reset_time", context="quota_cycle"),
            window_start=_req_str(qc, "window_start", context="quota_cycle"),
            window_type=_req_str(qc, "window_type", context="quota_cycle"),
            group_name=_req_str(qc, "group_name", context="quota_cycle"),
            bucket_name=_req_str(qc, "bucket_name", context="quota_cycle"),
            models_description=_opt_str(qc.get("models_description")),
            first_sampled_at=_req_str(qc, "first_sampled_at", context="quota_cycle"),
            last_sampled_at=_req_str(qc, "last_sampled_at", context="quota_cycle"),
            first_remaining_fraction=_req_float(qc, "first_remaining_fraction", context="quota_cycle"),
            last_remaining_fraction=_req_float(qc, "last_remaining_fraction", context="quota_cycle"),
            min_remaining_fraction=_req_float(qc, "min_remaining_fraction", context="quota_cycle"),
            exhausted_at=_opt_str(qc.get("exhausted_at")),
            sample_count=_req_int(qc, "sample_count", context="quota_cycle"),
        )
        for qc in _parse_list_of_dicts(doc, "quota_cycles")
    )

    quota_snapshots = tuple(
        QuotaSnapshotMergeRow(
            sampled_at=_req_str(qs, "sampled_at", context="quota_snapshot"),
            bucket_id=_req_str(qs, "bucket_id", context="quota_snapshot"),
            reset_time=_opt_str(qs.get("reset_time")),
            window_type=_req_str(qs, "window_type", context="quota_snapshot"),
            group_name=_req_str(qs, "group_name", context="quota_snapshot"),
            remaining_fraction=_req_float(qs, "remaining_fraction", context="quota_snapshot"),
        )
        for qs in _parse_list_of_dicts(doc, "quota_snapshots")
    )

    payload = SnapshotPayload(
        format_version=SNAPSHOT_FORMAT_VERSION,
        device_id=device_id,
        exported_at=exported_at,
        redacted_titles=redacted_titles,
        projects=projects,
        conversations=conversations,
        invocations=invocations,
        quota_latest=quota_latest,
        quota_cycles=quota_cycles,
        quota_snapshots=quota_snapshots,
    )
    return (payload, encrypted)


def apply_snapshot_payload(
    conn: sqlite3.Connection,
    payload: SnapshotPayload,
    *,
    source_label: str,
    encrypted: bool,
) -> MergeSourceReport:
    """Merge a decoded `SnapshotPayload` into an open SQLite transaction."""
    proj_ins, proj_upd = merge_projects(conn, payload.projects)

    conv_ins = 0
    conv_upd = 0
    for conv in payload.conversations:
        outcome = merge_conversation(conn, conv)
        if outcome == "inserted":
            conv_ins += 1
        elif outcome == "updated":
            conv_upd += 1

    inv_ins, inv_upd = upsert_invocations(conn, payload.invocations)
    inherit_subagent_projects(conn)

    ql_ins, ql_upd = merge_quota_latest(conn, payload.quota_latest)
    qc_ins, qc_upd = merge_quota_cycles(conn, payload.quota_cycles)
    qs_ins = merge_quota_snapshots(conn, payload.quota_snapshots)

    return MergeSourceReport(
        source=source_label,
        device_id=payload.device_id,
        exported_at=payload.exported_at,
        encrypted=encrypted,
        projects_inserted=proj_ins,
        projects_updated=proj_upd,
        conversations_inserted=conv_ins,
        conversations_updated=conv_upd,
        invocations_inserted=inv_ins,
        invocations_updated=inv_upd,
        quota_latest_inserted=ql_ins,
        quota_latest_updated=ql_upd,
        quota_cycles_inserted=qc_ins,
        quota_cycles_updated=qc_upd,
        quota_snapshots_inserted=qs_ins,
    )


def export_snapshot(
    config: AppConfig,
    sync_config: SyncConfig,
    *,
    output_path: Path | None = None,
    target_override: str | None = None,
    encrypt: bool | None = None,
    store: SnapshotStore | None = None,
) -> ExportReport:
    """Export the local SQLite database into a snapshot file or remote/local store."""
    if not sync_config.mode.allows_export:
        raise ValidationError(
            f"Snapshot export is disabled because sync mode is `{sync_config.mode.value}`. "
            "Update `mode` in sync.json or override once with `AGY_TOKENS_SYNC_MODE=bidirectional`.",
        )

    if output_path is not None and (target_override is not None or store is not None):
        raise ValidationError("Use either --output or --target, not both.")

    if not config.db_path.is_file():
        raise ValidationError(
            f"Database not found at {config.db_path}. Run `agy-tokens sync` first.",
        )

    key_text = resolve_encryption_key(sync_config) if encrypt is not False else None
    if encrypt is True and not key_text:
        raise ValidationError(
            "Encryption requested (--encrypt), but no encryption key is configured. "
            "Set `encryption_key` / `encryption_key_file` in sync.json or `AGY_TOKENS_SYNC_KEY`.",
        )
    should_encrypt = bool(key_text) if encrypt is None else encrypt

    conn = open_db(config.db_path, readonly=True)
    try:
        payload = read_snapshot_payload(
            conn,
            device_id=sync_config.device_id,
            redact_titles=sync_config.redact_titles,
        )
    finally:
        conn.close()

    blob = encode_snapshot_bytes(payload, encryption_key=key_text if should_encrypt else None)

    removed_counterpart: str | None = None
    cleanup_warning: str | None = None
    if output_path is not None:
        resolved_out = output_path.expanduser()
        write_bytes_atomic(resolved_out, blob)
        destination = str(resolved_out)
    else:
        resolved_store = store or open_snapshot_store(sync_config, target_override=target_override)
        filename = snapshot_filename(sync_config.device_id, encrypted=should_encrypt)
        destination = resolved_store.put(filename, blob)
        counterpart = snapshot_filename(sync_config.device_id, encrypted=not should_encrypt)
        try:
            if resolved_store.delete_if_exists(counterpart):
                removed_counterpart = counterpart
        except SnapshotError as exc:
            cleanup_warning = f"Could not remove old counterpart snapshot {counterpart}: {exc.detail}"

    meta_conn = open_db(config.db_path)
    try:
        with write_transaction(meta_conn):
            record_remote_export(meta_conn, exported_at=payload.exported_at, target=destination)
    finally:
        meta_conn.close()

    return ExportReport(
        device_id=payload.device_id,
        destination=destination,
        exported_at=payload.exported_at,
        encrypted=should_encrypt,
        redacted_titles=payload.redacted_titles,
        bytes_written=len(blob),
        projects=len(payload.projects),
        conversations=len(payload.conversations),
        invocations=len(payload.invocations),
        quota_latest=len(payload.quota_latest),
        quota_cycles=len(payload.quota_cycles),
        quota_snapshots=len(payload.quota_snapshots),
        removed_counterpart=removed_counterpart,
        cleanup_warning=cleanup_warning,
    )


def _open_merge_connection(db_path: Path, *, dry_run: bool) -> sqlite3.Connection:
    if not dry_run:
        return open_db(db_path)
    mem = open_memory_db()
    if db_path.is_file():
        src = open_db(db_path, readonly=True)
        try:
            src.backup(mem)
        finally:
            src.close()
        mem.execute("PRAGMA foreign_keys = ON;")
    return mem


def _collect_local_source_blobs(
    sources: Sequence[Path],
    *,
    self_device_id: str,
    include_self: bool,
) -> tuple[list[tuple[str, bytes]], int]:
    blobs: list[tuple[str, bytes]] = []
    skipped_self = 0
    for raw_path in sources:
        path = raw_path.expanduser()
        if not path.exists():
            raise ValidationError(f"Snapshot source not found: {path}")
        if path.is_dir():
            dir_store = LocalDirStore(path)
            for obj in dir_store.list_snapshots():
                if not include_self and obj.device_id == self_device_id:
                    skipped_self += 1
                    continue
                blobs.append((str(path / obj.key), dir_store.get(obj.key)))
        elif path.is_file():
            try:
                blobs.append((str(path), path.read_bytes()))
            except OSError as exc:
                raise SnapshotError(f"Failed to read snapshot file {path}: {exc}") from exc
        else:
            raise ValidationError(f"Snapshot source is neither a file nor a directory: {path}")
    return (blobs, skipped_self)


def _collect_store_blobs(
    store: SnapshotStore,
    *,
    self_device_id: str,
    include_self: bool,
) -> tuple[list[tuple[str, bytes]], int]:
    blobs: list[tuple[str, bytes]] = []
    skipped_self = 0
    for obj in store.list_snapshots():
        if not include_self and obj.device_id == self_device_id:
            skipped_self += 1
            continue
        blobs.append((f"{store.display_target}/{obj.name}", store.get(obj.key)))
    return (blobs, skipped_self)


def merge_snapshots(
    config: AppConfig,
    sync_config: SyncConfig,
    *,
    sources: Sequence[Path] = (),
    target_override: str | None = None,
    include_self: bool = False,
    dry_run: bool = False,
    store: SnapshotStore | None = None,
) -> MergeReport:
    """Load and idempotently merge one or more snapshots from local files/dirs or a store."""
    if not sync_config.mode.allows_import:
        raise ValidationError(
            f"Snapshot merge is disabled because sync mode is `{sync_config.mode.value}`. "
            "Update `mode` in sync.json or override once with `AGY_TOKENS_SYNC_MODE=bidirectional`.",
        )

    if sources and (target_override is not None or store is not None):
        raise ValidationError("Pass either explicit snapshot paths or --target, not both.")

    if sources:
        import_target = ", ".join(str(p.expanduser()) for p in sources)
        blobs, skipped_self = _collect_local_source_blobs(
            sources,
            self_device_id=sync_config.device_id,
            include_self=include_self,
        )
    else:
        resolved_store = store or open_snapshot_store(sync_config, target_override=target_override)
        import_target = resolved_store.display_target
        blobs, skipped_self = _collect_store_blobs(
            resolved_store,
            self_device_id=sync_config.device_id,
            include_self=include_self,
        )

    if not blobs:
        if not dry_run:
            conn = open_db(config.db_path)
            try:
                with write_transaction(conn):
                    record_remote_import(
                        conn,
                        imported_at=utc_now_iso(),
                        target=import_target,
                        snapshots_merged=0,
                    )
            finally:
                conn.close()
        return MergeReport(dry_run=dry_run, sources_merged=(), sources_skipped_self=skipped_self)

    needs_key = any(raw.startswith(ENCRYPTED_MAGIC) for _, raw in blobs)
    key_text = resolve_encryption_key(sync_config) if (needs_key and sync_config.has_encryption_key) else None
    decoded: list[tuple[str, SnapshotPayload, bool]] = []
    for label, raw in blobs:
        payload, was_encrypted = decode_snapshot_bytes(raw, encryption_key=key_text)
        decoded.append((label, payload, was_encrypted))

    conn = _open_merge_connection(config.db_path, dry_run=dry_run)
    source_reports: list[MergeSourceReport] = []
    try:
        with write_transaction(conn):
            for label, payload, was_encrypted in decoded:
                source_reports.append(
                    apply_snapshot_payload(
                        conn,
                        payload,
                        source_label=label,
                        encrypted=was_encrypted,
                    ),
                )
            if not dry_run:
                record_remote_import(
                    conn,
                    imported_at=utc_now_iso(),
                    target=import_target,
                    snapshots_merged=len(source_reports),
                )
    finally:
        conn.close()

    return MergeReport(
        dry_run=dry_run,
        sources_merged=tuple(source_reports),
        sources_skipped_self=skipped_self,
    )
