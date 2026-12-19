"""Lightweight stdlib-only runtime configuration for CLI and hooks."""

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DB_REL = Path(".local/share/agy-tokens/usage.db")
DEFAULT_PRICING_REL = Path(".local/share/agy-tokens/pricing.json")
DEFAULT_PROJECTS_REL = Path(".gemini/config/projects")
DEFAULT_HOOKS_REL = Path(".gemini/config/hooks.json")

DEFAULT_BRAIN_SOURCES: tuple[tuple[str, str], ...] = (
    ("antigravity", ".gemini/antigravity/brain"),
    ("antigravity-cli", ".gemini/antigravity-cli/brain"),
    ("antigravity-ide", ".gemini/antigravity-ide/brain"),
)


def _env_path(var_name: str, default: Path) -> Path:
    raw = os.environ.get(var_name)
    if raw is None or not raw.strip():
        return default
    return Path(raw.strip()).expanduser()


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


def resolve_pricing_path(config: AppConfig) -> Path:
    """Return the configured pricing JSON path, defaulting to `~/.local/share/agy-tokens/pricing.json`."""
    return config.pricing_path if config.pricing_path is not None else Path.home() / DEFAULT_PRICING_REL


def load_config(
    *,
    db_override: Path | None = None,
    tz_override: str | None = None,
    pricing_override: Path | None = None,
) -> AppConfig:
    """Resolve configuration from explicit overrides, environment variables, and defaults."""
    home = Path.home()
    db_path = db_override.expanduser() if db_override is not None else _env_path("AGY_TOKENS_DB", home / DEFAULT_DB_REL)
    pricing_path = (
        pricing_override.expanduser()
        if pricing_override is not None
        else _env_path("AGY_TOKENS_PRICING", home / DEFAULT_PRICING_REL)
    )
    projects_dir = _env_path("AGY_PROJECTS_DIR", home / DEFAULT_PROJECTS_REL)
    hooks_file = _env_path("AGY_HOOKS_FILE", home / DEFAULT_HOOKS_REL)
    brain_dirs = _env_brain_dirs(home)

    env_tz = os.environ.get("AGY_TOKENS_TZ")
    tz_name = tz_override if tz_override is not None else (env_tz.strip() if env_tz and env_tz.strip() else None)

    return AppConfig(
        db_path=db_path,
        projects_dir=projects_dir,
        hooks_file=hooks_file,
        brain_dirs=brain_dirs,
        timezone_name=tz_name,
        pricing_path=pricing_path,
    )
