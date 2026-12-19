"""Tests for plugin install/uninstall helpers and Stop hook diagnostics."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agy_tokens.cli import app
from agy_tokens.config import load_config
from agy_tokens.plugin import install_plugin, uninstall_plugin
from agy_tokens.queries import _inspect_hook_warning, query_db_info

runner = CliRunner()


def _make_source_bundle(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "plugin.json").write_text(json.dumps({"name": "agy-tokens"}), encoding="utf-8")
    (root / "hooks.json").write_text(
        json.dumps({"agy-token-tracker": {"Stop": [{"type": "command", "command": "./scripts/run-hook.sh"}]}}),
        encoding="utf-8",
    )
    (root / "mcp_config.json").write_text(
        json.dumps({"mcpServers": {"tracker": {"command": "bash", "args": ["${PLUGIN_ROOT}/scripts/run-mcp.sh"]}}}),
        encoding="utf-8",
    )
    (root / "README.md").write_text("# agy-tokens\n", encoding="utf-8")
    scripts = root / "scripts"
    scripts.mkdir()
    (scripts / "run-hook.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
    (scripts / "run-mcp.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
    (scripts / "run-hook.cmd").write_text("@echo off\r\n", encoding="utf-8")
    (scripts / "run-mcp.cmd").write_text("@echo off\r\n", encoding="utf-8")
    skills = root / "skills" / "agy-tokens"
    skills.mkdir(parents=True)
    (skills / "SKILL.md").write_text("---\nname: agy-tokens\ndescription: test\n---\n", encoding="utf-8")
    # Noise directories must never be copied into the installed plugin.
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("", encoding="utf-8")
    return root


def test_install_and_uninstall_plugin_posix_and_windows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _make_source_bundle(tmp_path / "repo")
    target = tmp_path / "plugins" / "agy-tokens"
    db_path = tmp_path / "data" / "usage.db"
    pricing_path = tmp_path / "data" / "pricing.json"
    db_path.parent.mkdir(parents=True)
    db_path.write_bytes(b"sqlite")
    db_path.with_name("usage.db-wal").write_bytes(b"wal")
    pricing_path.write_text("{}", encoding="utf-8")

    monkeypatch.setenv("AGY_TOKENS_DB", str(db_path))
    cfg = load_config()

    win_res = install_plugin(cfg, source_dir=source, target_dir=target, platform_override="win32")
    assert win_res.replaced is False
    assert win_res.platform_mode == "windows (.cmd)"
    assert not (target / ".git").exists()
    assert (target / "skills" / "agy-tokens" / "SKILL.md").is_file()
    win_hooks = json.loads((target / "hooks.json").read_text(encoding="utf-8"))
    assert win_hooks["agy-token-tracker"]["Stop"][0]["command"] == r"scripts\run-hook.cmd"
    win_mcp = json.loads((target / "mcp_config.json").read_text(encoding="utf-8"))
    assert win_mcp["mcpServers"]["tracker"]["command"] == "cmd"
    # Source checkout must stay untouched.
    src_hooks = json.loads((source / "hooks.json").read_text(encoding="utf-8"))
    assert src_hooks["agy-token-tracker"]["Stop"][0]["command"] == "./scripts/run-hook.sh"

    posix_res = install_plugin(cfg, source_dir=source, target_dir=target, platform_override="linux")
    assert posix_res.replaced is True
    assert json.loads((target / "hooks.json").read_text(encoding="utf-8")) == src_hooks

    keep_res = uninstall_plugin(cfg, target_dir=target, purge_data=False)
    assert keep_res.removed_plugin is True
    assert not target.exists()
    assert db_path.exists()
    assert pricing_path.exists()

    purge_res = uninstall_plugin(cfg, target_dir=target, purge_data=True)
    assert purge_res.removed_plugin is False
    assert not db_path.exists()
    assert not db_path.with_name("usage.db-wal").exists()
    assert not pricing_path.exists()


def test_cli_plugin_install_and_uninstall(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _make_source_bundle(tmp_path / "repo")
    target = tmp_path / "plugins" / "agy-tokens"
    db_path = tmp_path / "data" / "usage.db"
    db_path.parent.mkdir(parents=True)
    db_path.write_bytes(b"sqlite")
    monkeypatch.setenv("AGY_TOKENS_DB", str(db_path))

    res_in = runner.invoke(app, ["plugin", "install", "--source", str(source), "--target", str(target)])
    assert res_in.exit_code == 0
    assert target.is_dir()

    res_un = runner.invoke(app, ["plugin", "uninstall", "--target", str(target)])
    assert res_un.exit_code == 0
    assert not target.exists()
    assert db_path.exists()

    res_purge = runner.invoke(app, ["plugin", "uninstall", "--target", str(target), "--purge-data"])
    assert res_purge.exit_code == 0
    assert not db_path.exists()


def test_hook_warning_detects_windows_sh_and_missing_script(tmp_path: Path) -> None:
    hooks_file = tmp_path / "hooks.json"
    hooks_file.write_text(
        json.dumps({"agy-token-tracker": {"Stop": [{"type": "command", "command": "./scripts/run-hook.sh"}]}}),
        encoding="utf-8",
    )

    win_warn = _inspect_hook_warning(hooks_file, "./scripts/run-hook.sh", platform_name="win32")
    assert win_warn is not None
    assert "Windows" in win_warn

    missing_warn = _inspect_hook_warning(hooks_file, "./scripts/run-hook.sh", platform_name="linux")
    assert missing_warn is not None
    assert "not found" in missing_warn

    info = query_db_info(tmp_path / "usage.db", hooks_file, None)
    assert info.hook_configured is True
    assert info.hook_warning is not None
