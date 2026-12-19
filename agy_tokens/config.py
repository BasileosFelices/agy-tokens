"""Lightweight runtime configuration for CLI and hooks."""

import os
from dataclasses import dataclass
from pathlib import Path

from platformdirs import user_data_path

APP_NAME = "agy-tokens"
DEFAULT_DB_FILENAME = "usage.db"
DEFAULT_PRICING_FILENAME = "pricing.json"
DEFAULT_PROJECTS_REL = Path(".gemini/config/projects")
DEFAULT_HOOKS_REL = Path(".gemini/config/hooks.json")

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


def default_data_dir() -> Path:
    """Return the OS-standard persistent user data directory for agy-tokens."""
    return user_data_path(APP_NAME, appauthor=False)


def resolve_pricing_path(config: AppConfig) -> Path:
    """Return the configured pricing JSON path, defaulting to `<db_path.parent>/pricing.json`."""
    return config.pricing_path if config.pricing_path is not None else config.db_path.parent / DEFAULT_PRICING_FILENAME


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
