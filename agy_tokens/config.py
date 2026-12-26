"""Lightweight runtime configuration for CLI and hooks."""

import json
import os
import re
import socket
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from platformdirs import user_data_path

from agy_tokens.exceptions import ValidationError

APP_NAME = "agy-tokens"
DEFAULT_DB_FILENAME = "usage.db"
DEFAULT_PRICING_FILENAME = "pricing.json"
DEFAULT_SYNC_CONFIG_FILENAME = "sync.json"
DEFAULT_S3_REGION = "auto"
DEFAULT_PROJECTS_REL = Path(".gemini/config/projects")
DEFAULT_HOOKS_REL = Path(".gemini/config/hooks.json")

_DEVICE_ID_UNSAFE_RE = re.compile(r"[^a-z0-9._-]+")

DEFAULT_BRAIN_SOURCES: tuple[tuple[str, str], ...] = (
    ("antigravity", ".gemini/antigravity/brain"),
    ("antigravity-cli", ".gemini/antigravity-cli/brain"),
    ("antigravity-ide", ".gemini/antigravity-ide/brain"),
)


DEFAULT_QUOTA_COOLDOWN_SECONDS = 300
_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes", "on"})


def _env_path(var_name: str, default: Path) -> Path:
    raw = os.environ.get(var_name)
    if raw is None or not raw.strip():
        return default
    return Path(raw.strip()).expanduser()


def _env_str(var_name: str) -> str | None:
    raw = os.environ.get(var_name)
    if raw is None or not raw.strip():
        return None
    return raw.strip()


def _env_non_negative_int(var_name: str, default: int) -> int:
    raw = os.environ.get(var_name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = int(raw.strip())
    except ValueError:
        return default
    return max(parsed, 0)


def _env_bool(var_name: str) -> bool:
    raw = os.environ.get(var_name)
    if raw is None:
        return False
    return raw.strip().lower() in _TRUTHY_ENV_VALUES


def _env_optional_bool(var_name: str) -> bool | None:
    raw = os.environ.get(var_name)
    if raw is None or not raw.strip():
        return None
    cleaned = raw.strip().lower()
    if cleaned in _TRUTHY_ENV_VALUES:
        return True
    if cleaned in {"0", "false", "no", "off"}:
        return False
    return None


def sanitize_device_id(raw: str) -> str:
    """Normalize a hostname or user-supplied device name into a safe filename slug."""
    cleaned = _DEVICE_ID_UNSAFE_RE.sub("-", raw.strip().lower()).strip("-._")
    if not cleaned or cleaned in {".", ".."}:
        return "unknown-device"
    return cleaned


def default_device_id() -> str:
    """Return a stable, filename-safe identifier derived from the local hostname."""
    return sanitize_device_id(socket.gethostname())


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Resolved filesystem paths and timezone preferences."""

    db_path: Path
    projects_dir: Path
    hooks_file: Path
    brain_dirs: tuple[tuple[str, Path], ...]
    timezone_name: str | None = None
    pricing_path: Path | None = None
    agy_bin: str | None = None
    quota_cooldown_seconds: int = DEFAULT_QUOTA_COOLDOWN_SECONDS
    disable_quota_hook: bool = False


@dataclass(frozen=True, slots=True)
class S3Config:
    """S3-compatible object storage configuration (Cloudflare R2, AWS S3, MinIO, etc.)."""

    endpoint: str | None = None
    region: str = DEFAULT_S3_REGION
    access_key_id: str | None = None
    secret_access_key: str | None = None
    session_token: str | None = None


class SyncMode(StrEnum):
    """Allowed snapshot sync direction for this machine."""

    BIDIRECTIONAL = "bidirectional"
    EXPORT_ONLY = "export-only"
    IMPORT_ONLY = "import-only"

    @property
    def allows_export(self) -> bool:
        """Return True when exporting snapshots is permitted."""
        return self is not SyncMode.IMPORT_ONLY

    @property
    def allows_import(self) -> bool:
        """Return True when importing/merging snapshots is permitted."""
        return self is not SyncMode.EXPORT_ONLY


_VALID_SYNC_MODES = ", ".join(m.value for m in SyncMode)


@dataclass(frozen=True, slots=True)
class SyncConfig:
    """Resolved remote/local snapshot sync configuration (`sync.json` + env + CLI overrides)."""

    config_path: Path
    config_exists: bool
    device_id: str
    target: str | None = None
    mode: SyncMode = SyncMode.BIDIRECTIONAL
    s3: S3Config = field(default_factory=S3Config)
    encryption_key: str | None = None
    encryption_key_file: Path | None = None
    redact_titles: bool = False

    @property
    def has_encryption_key(self) -> bool:
        """Return True when either an inline encryption key or a key file path is configured."""
        return bool(self.encryption_key or self.encryption_key_file)


def default_data_dir() -> Path:
    """Return the OS-standard persistent user data directory for agy-tokens."""
    return user_data_path(APP_NAME, appauthor=False)


def resolve_pricing_path(config: AppConfig) -> Path:
    """Return the configured pricing JSON path, defaulting to `<db_path.parent>/pricing.json`."""
    return config.pricing_path if config.pricing_path is not None else config.db_path.parent / DEFAULT_PRICING_FILENAME


def resolve_sync_config_path(config: AppConfig, *, sync_config_override: Path | None = None) -> Path:
    """Return the `sync.json` path, defaulting to `<db_path.parent>/sync.json`."""
    if sync_config_override is not None:
        return sync_config_override.expanduser()
    return _env_path("AGY_TOKENS_SYNC_CONFIG", config.db_path.parent / DEFAULT_SYNC_CONFIG_FILENAME)


def _env_brain_dirs(home: Path) -> tuple[tuple[str, Path], ...]:
    raw = os.environ.get("AGY_BRAIN_DIRS")
    if raw is None or not raw.strip():
        return tuple((source, home / rel) for source, rel in DEFAULT_BRAIN_SOURCES)

    entries: list[tuple[str, Path]] = []
    for item in raw.split(os.pathsep):
        cleaned = item.strip()
        if not cleaned:
            continue
        path = Path(cleaned).expanduser()
        source = path.parent.name if path.name == "brain" and path.parent.name else "antigravity"
        entries.append((source, path))
    return tuple(entries)


def load_config(
    *,
    db_override: Path | None = None,
    tz_override: str | None = None,
    pricing_override: Path | None = None,
) -> AppConfig:
    """Resolve configuration from explicit overrides, environment variables, and defaults."""
    home = Path.home()
    data_dir = default_data_dir()
    db_path = (
        db_override.expanduser()
        if db_override is not None
        else _env_path("AGY_TOKENS_DB", data_dir / DEFAULT_DB_FILENAME)
    )
    pricing_path = (
        pricing_override.expanduser()
        if pricing_override is not None
        else _env_path("AGY_TOKENS_PRICING", db_path.parent / DEFAULT_PRICING_FILENAME)
    )
    projects_dir = _env_path("AGY_PROJECTS_DIR", home / DEFAULT_PROJECTS_REL)
    hooks_file = _env_path("AGY_HOOKS_FILE", home / DEFAULT_HOOKS_REL)
    brain_dirs = _env_brain_dirs(home)

    env_tz = os.environ.get("AGY_TOKENS_TZ")
    tz_name = tz_override if tz_override is not None else (env_tz.strip() if env_tz and env_tz.strip() else None)
    agy_bin = _env_str("AGY_BIN")
    quota_cooldown = _env_non_negative_int("AGY_TOKENS_QUOTA_COOLDOWN", DEFAULT_QUOTA_COOLDOWN_SECONDS)
    disable_quota_hook = _env_bool("AGY_TOKENS_DISABLE_QUOTA_HOOK")

    return AppConfig(
        db_path=db_path,
        projects_dir=projects_dir,
        hooks_file=hooks_file,
        brain_dirs=brain_dirs,
        timezone_name=tz_name,
        pricing_path=pricing_path,
        agy_bin=agy_bin,
        quota_cooldown_seconds=quota_cooldown,
        disable_quota_hook=disable_quota_hook,
    )


def _json_str(mapping: dict[str, object], key: str, *, source: Path) -> str | None:
    value = mapping.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValidationError(f"Invalid `{key}` in {source}: expected a string.")
    cleaned = value.strip()
    return cleaned or None


def _json_bool(mapping: dict[str, object], key: str, *, source: Path) -> bool | None:
    value = mapping.get(key)
    if value is None:
        return None
    if not isinstance(value, bool):
        raise ValidationError(f"Invalid `{key}` in {source}: expected a boolean.")
    return value


def _read_sync_config_file(path: Path, *, required: bool) -> tuple[bool, dict[str, object]]:
    if not path.exists():
        if required:
            raise ValidationError(f"Sync config file not found: {path}")
        return (False, {})
    if not path.is_file():
        raise ValidationError(f"Sync config path is not a file: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValidationError(f"Failed to parse sync config at {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValidationError(f"Invalid sync config at {path}: expected a JSON object.")
    return (True, raw)


def _parse_sync_mode(raw: str, *, source: str) -> SyncMode:
    cleaned = raw.strip().lower()
    try:
        return SyncMode(cleaned)
    except ValueError:
        raise ValidationError(
            f"Invalid sync mode {raw!r} in {source}: expected one of {_VALID_SYNC_MODES}.",
        ) from None


def _resolve_sync_mode(file_data: dict[str, object], *, source: Path) -> SyncMode:
    file_mode_raw = _json_str(file_data, "mode", source=source)
    file_mode = _parse_sync_mode(file_mode_raw, source=str(source)) if file_mode_raw is not None else None
    env_mode_raw = _env_str("AGY_TOKENS_SYNC_MODE")
    env_mode = _parse_sync_mode(env_mode_raw, source="AGY_TOKENS_SYNC_MODE") if env_mode_raw is not None else None
    return env_mode if env_mode is not None else (file_mode if file_mode is not None else SyncMode.BIDIRECTIONAL)


def _resolve_key_file(raw_path: str | None, *, base_dir: Path | None) -> Path | None:
    if raw_path is None:
        return None
    path = Path(raw_path).expanduser()
    if not path.is_absolute() and base_dir is not None:
        return (base_dir / path).resolve()
    return path


def load_sync_config(
    config: AppConfig,
    *,
    sync_config_override: Path | None = None,
    target_override: str | None = None,
    device_override: str | None = None,
    redact_titles_override: bool | None = None,
) -> SyncConfig:
    """Load sync settings with precedence: CLI overrides > env vars > `sync.json` > defaults."""
    cfg_path = resolve_sync_config_path(config, sync_config_override=sync_config_override)
    exists, file_data = _read_sync_config_file(cfg_path, required=sync_config_override is not None)

    raw_s3 = file_data.get("s3")
    if raw_s3 is not None and not isinstance(raw_s3, dict):
        raise ValidationError(f"Invalid `s3` section in {cfg_path}: expected a JSON object.")
    s3_data: dict[str, object] = raw_s3 if isinstance(raw_s3, dict) else {}

    file_device = _json_str(file_data, "device_id", source=cfg_path)
    raw_device = (
        device_override.strip()
        if device_override is not None and device_override.strip()
        else (_env_str("AGY_TOKENS_DEVICE_ID") or file_device)
    )
    device_id = sanitize_device_id(raw_device) if raw_device is not None else default_device_id()

    file_target = _json_str(file_data, "target", source=cfg_path)
    target = (
        target_override.strip()
        if target_override is not None and target_override.strip()
        else (_env_str("AGY_TOKENS_SYNC_TARGET") or file_target)
    )

    mode = _resolve_sync_mode(file_data, source=cfg_path)

    s3_endpoint = _env_str("AGY_TOKENS_S3_ENDPOINT") or _json_str(s3_data, "endpoint", source=cfg_path)
    s3_region = _env_str("AGY_TOKENS_S3_REGION") or _json_str(s3_data, "region", source=cfg_path) or DEFAULT_S3_REGION
    s3_access_key = _env_str("AGY_TOKENS_S3_ACCESS_KEY_ID") or _json_str(s3_data, "access_key_id", source=cfg_path)
    s3_secret_key = _env_str("AGY_TOKENS_S3_SECRET_ACCESS_KEY") or _json_str(
        s3_data, "secret_access_key", source=cfg_path
    )
    s3_session_token = _env_str("AGY_TOKENS_S3_SESSION_TOKEN") or _json_str(s3_data, "session_token", source=cfg_path)

    env_key = _env_str("AGY_TOKENS_SYNC_KEY")
    env_key_file = _env_str("AGY_TOKENS_SYNC_KEY_FILE")
    file_key = _json_str(file_data, "encryption_key", source=cfg_path)
    file_key_file = _json_str(file_data, "encryption_key_file", source=cfg_path)

    # Env vars win cleanly over file settings (even across inline key vs key_file).
    if env_key is not None:
        encryption_key: str | None = env_key
        encryption_key_file: Path | None = None
    elif env_key_file is not None:
        encryption_key = None
        encryption_key_file = _resolve_key_file(env_key_file, base_dir=None)
    elif file_key is not None:
        encryption_key = file_key
        encryption_key_file = None
    elif file_key_file is not None:
        encryption_key = None
        encryption_key_file = _resolve_key_file(file_key_file, base_dir=cfg_path.parent)
    else:
        encryption_key = None
        encryption_key_file = None

    env_redact = _env_optional_bool("AGY_TOKENS_REDACT_TITLES")
    file_redact = _json_bool(file_data, "redact_titles", source=cfg_path)
    if redact_titles_override is not None:
        redact_titles = redact_titles_override
    elif env_redact is not None:
        redact_titles = env_redact
    elif file_redact is not None:
        redact_titles = file_redact
    else:
        redact_titles = False

    return SyncConfig(
        config_path=cfg_path,
        config_exists=exists,
        device_id=device_id,
        target=target,
        mode=mode,
        s3=S3Config(
            endpoint=s3_endpoint,
            region=s3_region,
            access_key_id=s3_access_key,
            secret_access_key=s3_secret_key,
            session_token=s3_session_token,
        ),
        encryption_key=encryption_key,
        encryption_key_file=encryption_key_file,
        redact_titles=redact_titles,
    )
