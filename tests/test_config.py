"""Tests for platformdirs-backed default data paths and env overrides."""

from pathlib import Path

import pytest

from agy_tokens import config as config_mod
from agy_tokens.config import (
    DEFAULT_DB_FILENAME,
    DEFAULT_PRICING_FILENAME,
    default_data_dir,
    load_config,
    resolve_pricing_path,
)


def test_default_data_dir_uses_platformdirs_without_appauthor(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[tuple[str, bool]] = []

    def _fake_user_data_path(appname: str, *, appauthor: bool = True) -> Path:
        calls.append((appname, appauthor))
        return tmp_path / "os-data" / appname

    monkeypatch.setattr(config_mod, "user_data_path", _fake_user_data_path)

    result = default_data_dir()
    assert result == tmp_path / "os-data" / "agy-tokens"
    assert calls == [("agy-tokens", False)]


def test_load_config_defaults_and_env_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_data_dir = tmp_path / "app-data"
    monkeypatch.setattr(config_mod, "default_data_dir", lambda: fake_data_dir)
    monkeypatch.delenv("AGY_TOKENS_DB", raising=False)
    monkeypatch.delenv("AGY_TOKENS_PRICING", raising=False)

    cfg = load_config()
    assert cfg.db_path == fake_data_dir / DEFAULT_DB_FILENAME
    assert cfg.pricing_path == fake_data_dir / DEFAULT_PRICING_FILENAME
    assert resolve_pricing_path(cfg) == fake_data_dir / DEFAULT_PRICING_FILENAME

    custom_dir = tmp_path / "custom-dir"
    custom_db = custom_dir / "custom.db"
    monkeypatch.setenv("AGY_TOKENS_DB", str(custom_db))
    monkeypatch.delenv("AGY_TOKENS_PRICING", raising=False)
    db_only = load_config()
    assert db_only.db_path == custom_db
    assert db_only.pricing_path == custom_dir / DEFAULT_PRICING_FILENAME
    assert resolve_pricing_path(db_only) == custom_dir / DEFAULT_PRICING_FILENAME

    custom_pricing = tmp_path / "custom-pricing.json"
    monkeypatch.setenv("AGY_TOKENS_PRICING", str(custom_pricing))

    overridden = load_config()
    assert overridden.db_path == custom_db
    assert overridden.pricing_path == custom_pricing
    assert resolve_pricing_path(overridden) == custom_pricing
