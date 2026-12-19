"""Shared pytest fixtures ensuring tests never touch user data dirs or ambient env."""

from pathlib import Path

import pytest

_AMBIENT_ENV_VARS = (
    "AGY_TOKENS_DB",
    "AGY_TOKENS_PRICING",
    "AGY_TOKENS_TZ",
    "AGY_BRAIN_DIRS",
    "AGY_PROJECTS_DIR",
    "AGY_HOOKS_FILE",
    "AGY_TOKENS_APP_HTML",
    "AGY_BIN",
    "AGY_TOKENS_QUOTA_COOLDOWN",
    "AGY_TOKENS_DISABLE_QUOTA_HOOK",
    "ANTIGRAVITY_LS_ADDRESS",
    "ANTIGRAVITY_CSRF_TOKEN",
    "ANTIGRAVITY_PROJECT_ID",
    "ANTIGRAVITY_CONVERSATION_ID",
)


@pytest.fixture(autouse=True)
def _isolate_runtime_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for var in _AMBIENT_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(
        "agy_tokens.config.user_data_path",
        lambda appname, **_kwargs: tmp_path / "os-data" / appname,
    )
