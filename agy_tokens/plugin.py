"""Install and uninstall the Antigravity plugin bundle cleanly across platforms."""

import json
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from agy_tokens.config import AppConfig, resolve_pricing_path
from agy_tokens.exceptions import ValidationError

PLUGIN_DIR_NAME = "agy-tokens"
_PLUGIN_FILES: tuple[str, ...] = ("plugin.json", "hooks.json", "mcp_config.json", "README.md")
_PLUGIN_DIRS: tuple[str, ...] = ("assets", "scripts", "skills")

_WINDOWS_HOOKS_CONFIG: dict[str, object] = {
    "agy-token-tracker": {
        "Stop": [
            {
                "type": "command",
                "command": r"scripts\run-hook.cmd",
                "timeout": 10,
            },
        ],
    },
}

_WINDOWS_MCP_CONFIG: dict[str, object] = {
    "mcpServers": {
        "tracker": {
            "command": "cmd",
            "args": ["/c", r"${PLUGIN_ROOT}\scripts\run-mcp.cmd"],
        },
    },
}


@dataclass(frozen=True, slots=True)
class PluginInstallResult:
    """Result summary returned by `install_plugin`."""

    source_dir: Path
    target_dir: Path
    replaced: bool
    platform_mode: str


@dataclass(frozen=True, slots=True)
class PluginUninstallResult:
    """Result summary returned by `uninstall_plugin`."""

    target_dir: Path
    removed_plugin: bool
    removed_data_paths: tuple[Path, ...]
    kept_data_paths: tuple[Path, ...]


def default_plugin_target(config: AppConfig) -> Path:
    """Return the default user plugin install directory (`~/.gemini/config/plugins/agy-tokens`)."""
    return config.hooks_file.parent / "plugins" / PLUGIN_DIR_NAME


def detect_plugin_source() -> Path | None:
    """Return the repository root when running from a source checkout / editable install."""
    candidate = Path(__file__).resolve().parent.parent
    if (candidate / "plugin.json").is_file() and (candidate / "scripts").is_dir():
        return candidate
    return None


def _validate_source_dir(source_dir: Path) -> Path:
    resolved = source_dir.expanduser().resolve()
    if not resolved.is_dir():
        raise ValidationError(f"Plugin source directory does not exist: {resolved}")
    manifest = resolved / "plugin.json"
    if not manifest.is_file():
        raise ValidationError(f"Not a valid agy-tokens plugin directory (missing plugin.json): {resolved}")
    return resolved


def _copy_plugin_tree(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for rel_file in _PLUGIN_FILES:
        src_file = src / rel_file
        if src_file.is_file():
            shutil.copy2(src_file, dst / rel_file)

    for rel_dir in _PLUGIN_DIRS:
        src_dir = src / rel_dir
        if not src_dir.is_dir():
            continue
        shutil.copytree(
            src_dir,
            dst / rel_dir,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"),
        )

    if os.name != "nt":
        scripts_dir = dst / "scripts"
        if scripts_dir.is_dir():
            for sh_file in scripts_dir.glob("*.sh"):
                sh_file.chmod(sh_file.stat().st_mode | 0o111)


def _apply_windows_manifests(target_dir: Path) -> None:
    (target_dir / "hooks.json").write_text(json.dumps(_WINDOWS_HOOKS_CONFIG, indent=2) + "\n", encoding="utf-8")
    (target_dir / "mcp_config.json").write_text(json.dumps(_WINDOWS_MCP_CONFIG, indent=2) + "\n", encoding="utf-8")


def install_plugin(
    config: AppConfig,
    *,
    source_dir: Path | None = None,
    target_dir: Path | None = None,
    platform_override: str | None = None,
) -> PluginInstallResult:
    """Copy-install the agy-tokens plugin bundle without touching `config.json` or the git checkout."""
    if source_dir is None:
        detected = detect_plugin_source()
        if detected is None:
            raise ValidationError(
                "Could not locate plugin files automatically (not running from a source/editable checkout). "
                "Pass `--source <path-to-agy-tokens-repo>`.",
            )
        resolved_source = _validate_source_dir(detected)
    else:
        resolved_source = _validate_source_dir(source_dir)

    target = (target_dir.expanduser() if target_dir is not None else default_plugin_target(config)).resolve()
    if resolved_source == target:
        raise ValidationError(f"Plugin source and target directories are the same: {target}")

    platform_name = platform_override if platform_override is not None else sys.platform
    use_windows = platform_name == "win32"

    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.staging-", dir=target.parent))
    backup: Path | None = None
    replaced = target.exists()

    try:
        _copy_plugin_tree(resolved_source, staging)
        if use_windows:
            _apply_windows_manifests(staging)

        if replaced:
            backup = Path(tempfile.mkdtemp(prefix=f".{target.name}.backup-", dir=target.parent))
            backup.rmdir()
            target.rename(backup)
        try:
            staging.rename(target)
        except OSError:
            if backup is not None and backup.exists() and not target.exists():
                backup.rename(target)
            raise
    except OSError as exc:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise ValidationError(f"Failed to install plugin to {target}: {exc}") from exc
    finally:
        if backup is not None and backup.exists():
            shutil.rmtree(backup, ignore_errors=True)

    return PluginInstallResult(
        source_dir=resolved_source,
        target_dir=target,
        replaced=replaced,
        platform_mode="windows (.cmd)" if use_windows else "posix (.sh)",
    )


def uninstall_plugin(
    config: AppConfig,
    *,
    target_dir: Path | None = None,
    purge_data: bool = False,
) -> PluginUninstallResult:
    """Remove the installed plugin directory; keep DB/pricing data unless `purge_data=True`."""
    target = (target_dir.expanduser() if target_dir is not None else default_plugin_target(config)).resolve()
    removed_plugin = False
    if target.is_dir():
        shutil.rmtree(target)
        removed_plugin = True
    elif target.exists() or target.is_symlink():
        target.unlink()
        removed_plugin = True

    pricing_path = resolve_pricing_path(config)
    primary_data = tuple(dict.fromkeys(p for p in (config.db_path, pricing_path) if p.exists()))
    purge_targets = tuple(
        dict.fromkeys(
            p
            for p in (
                config.db_path,
                config.db_path.with_name(f"{config.db_path.name}-wal"),
                config.db_path.with_name(f"{config.db_path.name}-shm"),
                pricing_path,
            )
            if p.exists()
        ),
    )

    removed_data: list[Path] = []
    kept_data: list[Path] = []
    if purge_data:
        for path in purge_targets:
            if path.is_file() or path.is_symlink():
                path.unlink()
                removed_data.append(path)
    else:
        kept_data.extend(primary_data)

    return PluginUninstallResult(
        target_dir=target,
        removed_plugin=removed_plugin,
        removed_data_paths=tuple(removed_data),
        kept_data_paths=tuple(kept_data),
    )
