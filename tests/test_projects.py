"""Tests for Antigravity project config loading and workspace matching."""

import json
from pathlib import Path

from agy_tokens.projects import (
    _WIN_ENCODED_DRIVE_RE,
    NO_PROJECT_ID,
    NO_PROJECT_NAME,
    _is_same_or_child,
    load_projects,
    normalize_fs_path,
    resolve_project_for_workspaces,
)


def _write_project(projects_dir: Path, pid: str, name: str, resources: list[dict[str, object]]) -> None:
    payload = {
        "id": pid,
        "name": name,
        "projectResources": {"resources": resources},
    }
    (projects_dir / f"{pid}.json").write_text(json.dumps(payload), encoding="utf-8")


def test_disambiguates_single_vs_multi_folder_projects(tmp_path: Path) -> None:
    proj_cfg_dir = tmp_path / "cfg"
    proj_cfg_dir.mkdir()
    jpz = tmp_path / "projects" / "jpz"
    matika = tmp_path / "projects" / "matika-idea"
    subpkg = jpz / "subpkg"

    _write_project(
        proj_cfg_dir,
        "p-jpz",
        "jpz",
        [{"gitFolder": {"folderUri": jpz.as_uri()}}],
    )
    _write_project(
        proj_cfg_dir,
        "p-matika",
        "matika-idea",
        [
            {"folderUri": matika.as_uri()},
            {"gitFolder": {"folderUri": jpz.as_uri()}},
        ],
    )

    projects = load_projects(proj_cfg_dir)

    assert resolve_project_for_workspaces([str(jpz)], projects) == ("p-jpz", "jpz")
    assert resolve_project_for_workspaces([str(jpz), str(matika)], projects) == ("p-matika", "matika-idea")
    assert resolve_project_for_workspaces([str(subpkg)], projects) == ("p-jpz", "jpz")


def test_standalone_worktree_and_unknown_workspace(tmp_path: Path) -> None:
    proj_cfg_dir = tmp_path / "cfg"
    proj_cfg_dir.mkdir()
    alpha = tmp_path / "repos" / "alpha"
    worktree_alpha = tmp_path / ".gemini" / "worktrees" / "1234" / "alpha"
    scratch = tmp_path / "scratch" / "other"

    _write_project(
        proj_cfg_dir,
        "p-alpha",
        "alpha-app",
        [{"gitFolder": {"folderUri": alpha.as_uri()}}],
    )
    projects = load_projects(proj_cfg_dir)

    assert resolve_project_for_workspaces([], projects) == (NO_PROJECT_ID, NO_PROJECT_NAME)
    # Worktree with matching repo basename resolves cleanly to alpha-app
    assert resolve_project_for_workspaces([str(worktree_alpha)], projects) == ("p-alpha", "alpha-app")
    # Ad-hoc folder falls back to workspace:<path>
    assert resolve_project_for_workspaces([str(scratch)], projects) == (f"workspace:{scratch}", "other")


def test_normalize_fs_path_handles_spaces_percent_encoding_and_win_drive_regex(tmp_path: Path) -> None:
    spaced = tmp_path / "my app #1"
    assert normalize_fs_path(spaced.as_uri()) == str(spaced)
    assert _WIN_ENCODED_DRIVE_RE.sub(r"\1:", "file:///c%3A/Users/dev/app") == "file:///c:/Users/dev/app"
    assert _WIN_ENCODED_DRIVE_RE.sub(r"\1:", "file:///D%3a/code") == "file:///D:/code"
    assert _is_same_or_child(str(spaced / "sub"), str(spaced))
    assert not _is_same_or_child(str(tmp_path / "my app #10"), str(spaced))
