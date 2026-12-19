"""Tests for Antigravity project config loading and workspace matching."""

import json
from pathlib import Path

from agy_tokens.projects import (
    NO_PROJECT_ID,
    NO_PROJECT_NAME,
    load_projects,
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
    _write_project(
        tmp_path,
        "p-jpz",
        "jpz",
        [{"gitFolder": {"folderUri": "file:///Users/dev/projects/jpz"}}],
    )
    _write_project(
        tmp_path,
        "p-matika",
        "matika-idea",
        [
            {"folderUri": "file:///Users/dev/projects/matika-idea"},
            {"gitFolder": {"folderUri": "file:///Users/dev/projects/jpz"}},
        ],
    )

    projects = load_projects(tmp_path)

    assert resolve_project_for_workspaces(["/Users/dev/projects/jpz"], projects) == ("p-jpz", "jpz")
    assert resolve_project_for_workspaces(
        ["/Users/dev/projects/jpz", "/Users/dev/projects/matika-idea"],
        projects,
    ) == ("p-matika", "matika-idea")
    assert resolve_project_for_workspaces(["/Users/dev/projects/jpz/subpkg"], projects) == ("p-jpz", "jpz")


def test_standalone_worktree_and_unknown_workspace(tmp_path: Path) -> None:
    _write_project(
        tmp_path,
        "p-alpha",
        "alpha-app",
        [{"gitFolder": {"folderUri": "file:///Users/dev/repos/alpha"}}],
    )
    projects = load_projects(tmp_path)

    assert resolve_project_for_workspaces([], projects) == (NO_PROJECT_ID, NO_PROJECT_NAME)
    # Worktree with matching repo basename resolves cleanly to alpha-app
    assert resolve_project_for_workspaces(["/Users/dev/.gemini/worktrees/1234/alpha"], projects) == (
        "p-alpha",
        "alpha-app",
    )
    # Ad-hoc folder falls back to workspace:<path>
    assert resolve_project_for_workspaces(["/Users/dev/scratch/other"], projects) == (
        "workspace:/Users/dev/scratch/other",
        "other",
    )
