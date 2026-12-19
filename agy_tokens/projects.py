"""Load Antigravity project configs and match workspace paths to projects."""

import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse

NO_PROJECT_ID = "outside-of-project"
NO_PROJECT_NAME = "(no project)"
_WIN_ENCODED_DRIVE_RE = re.compile(r"^(file:///[A-Za-z])%3[Aa](?=/|$)")


@dataclass(frozen=True, slots=True)
class ProjectInfo:
    """Metadata for a configured Antigravity project."""

    project_id: str
    name: str
    workspace_paths: tuple[str, ...]


def _path_key(path_str: str) -> str:
    return os.path.normcase(path_str)


def normalize_fs_path(raw_path: str) -> str:
    """Normalize a local path or `file://` URI into a clean absolute path string."""
    value = raw_path.strip()
    if value.startswith("file://"):
        normalized_uri = _WIN_ENCODED_DRIVE_RE.sub(r"\1:", value)
        try:
            value = str(Path.from_uri(normalized_uri))
        except ValueError:
            parsed = urlparse(value)
            value = unquote(parsed.path)
    expanded = str(Path(value).expanduser())
    return os.path.normpath(expanded)


def _extract_resource_paths(payload: dict[str, object]) -> tuple[str, ...]:
    resources_wrapper = payload.get("projectResources")
    if not isinstance(resources_wrapper, dict):
        return ()
    resources = resources_wrapper.get("resources")
    if not isinstance(resources, list):
        return ()

    paths: list[str] = []
    seen: set[str] = set()
    for item in resources:
        if not isinstance(item, dict):
            continue
        uri = item.get("folderUri")
        if not isinstance(uri, str):
            git_folder = item.get("gitFolder")
            if isinstance(git_folder, dict):
                git_uri = git_folder.get("folderUri")
                if isinstance(git_uri, str):
                    uri = git_uri
        if isinstance(uri, str) and uri.strip():
            norm = normalize_fs_path(uri)
            if norm not in seen:
                seen.add(norm)
                paths.append(norm)
    return tuple(paths)


def load_projects(projects_dir: Path) -> dict[str, ProjectInfo]:
    """Load all Antigravity project JSON configs from `projects_dir`."""
    projects: dict[str, ProjectInfo] = {
        NO_PROJECT_ID: ProjectInfo(
            project_id=NO_PROJECT_ID,
            name=NO_PROJECT_NAME,
            workspace_paths=(),
        ),
    }
    if not projects_dir.is_dir():
        return projects

    for path in sorted(projects_dir.glob("*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(raw, dict):
            continue
        pid = raw.get("id")
        project_id = pid.strip() if isinstance(pid, str) and pid.strip() else path.stem
        raw_name = raw.get("name")
        name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else project_id
        workspace_paths = _extract_resource_paths(raw)
        projects[project_id] = ProjectInfo(
            project_id=project_id,
            name=name,
            workspace_paths=workspace_paths,
        )
    return projects


def _is_same_or_child(candidate: str, root: str) -> bool:
    cand_key = _path_key(candidate)
    root_key = _path_key(root)
    if cand_key == root_key:
        return True
    prefix = root_key.rstrip(os.sep) + os.sep
    return cand_key.startswith(prefix)


def _match_workspace_project(normalized: tuple[str, ...], projects: dict[str, ProjectInfo]) -> ProjectInfo | None:
    ws_set = {_path_key(ws) for ws in normalized}

    # 1. Exact workspace set match (distinguishes single-folder vs multi-folder projects sharing a repo).
    for proj in projects.values():
        if proj.workspace_paths and {_path_key(p) for p in proj.workspace_paths} == ws_set:
            return proj

    # 2. All workspaces fall inside a project's configured roots (prefer tightest match).
    best_match: tuple[int, int, ProjectInfo] | None = None
    for proj in projects.values():
        if not proj.workspace_paths:
            continue
        if all(any(_is_same_or_child(ws, root) for root in proj.workspace_paths) for ws in normalized):
            extra_roots = len(proj.workspace_paths) - len(normalized)
            matched_depth = sum(
                max(len(root) for root in proj.workspace_paths if _is_same_or_child(ws, root)) for ws in normalized
            )
            score = (-abs(extra_roots), matched_depth)
            if best_match is None or score > (best_match[0], best_match[1]):
                best_match = (score[0], score[1], proj)
    if best_match is not None:
        return best_match[2]

    # 3. Unambiguous basename match (e.g. git worktree directory named after repo).
    basenames = {_path_key(Path(ws).name) for ws in normalized if Path(ws).name}
    if basenames:
        basename_matches = [
            proj
            for proj in projects.values()
            if proj.workspace_paths and basenames == {_path_key(Path(root).name) for root in proj.workspace_paths}
        ]
        if len(basename_matches) == 1:
            return basename_matches[0]

    return None


def resolve_project_for_workspaces(
    workspace_paths: Sequence[str],
    projects: dict[str, ProjectInfo],
    *,
    explicit_project_id: str | None = None,
) -> tuple[str, str]:
    """Resolve `(project_id, project_name)` from an explicit ID or hook `workspacePaths`."""
    if explicit_project_id and explicit_project_id.strip():
        pid = explicit_project_id.strip()
        if pid in projects:
            return pid, projects[pid].name
        return pid, NO_PROJECT_NAME if pid == NO_PROJECT_ID else pid

    normalized = tuple(dict.fromkeys(normalize_fs_path(p) for p in workspace_paths if p and p.strip()))
    if not normalized:
        return NO_PROJECT_ID, NO_PROJECT_NAME

    matched = _match_workspace_project(normalized, projects)
    if matched is not None:
        return matched.project_id, matched.name

    primary = normalized[0]
    folder_name = Path(primary).name or primary
    return f"workspace:{primary}", folder_name
