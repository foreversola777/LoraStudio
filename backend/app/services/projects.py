from __future__ import annotations

import re
import uuid
from pathlib import Path

from ..schemas import CreateProjectRequest, ProjectRecord, UpdateProjectRequest
from ..storage import list_projects, load_settings, save_project


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return cleaned or "lora_project"


def _trigger(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", value.strip().lower()).strip("_")
    return cleaned or "concept_token"


def _make_unique_slug(base_slug: str, projects_root: Path) -> str:
    slug = base_slug
    suffix = 2
    while (projects_root / slug).exists():
        slug = f"{base_slug}_{suffix}"
        suffix += 1
    return slug


def create_project(request: CreateProjectRequest) -> ProjectRecord:
    settings = load_settings()
    projects_root = Path(settings.projects_root)
    projects_root.mkdir(parents=True, exist_ok=True)

    slug = _make_unique_slug(_slugify(request.name), projects_root)
    project_root = projects_root / slug
    paths = {
        "project_root": str(project_root),
        "references_dir": str(project_root / "references"),
        "ref_outputs_dir": str(project_root / "ref_outputs"),
        "generated_dir": str(project_root / "generated"),
        "dataset_dir": str(project_root / "dataset"),
        "training_dir": str(project_root / "training"),
        "exports_dir": str(project_root / "exports"),
        "logs_dir": str(project_root / "logs"),
    }
    for path_value in paths.values():
        Path(path_value).mkdir(parents=True, exist_ok=True)

    record = ProjectRecord(
        id=uuid.uuid4().hex,
        name=request.name.strip(),
        slug=slug,
        trigger_word=_trigger(request.trigger_word),
        summary=request.summary.strip(),
        notes=request.notes.strip(),
        target_image_count=max(6, request.target_image_count),
        paths=paths,
    )
    return save_project(record)


def all_projects() -> list[ProjectRecord]:
    return list_projects()


def get_project(project_id: str) -> ProjectRecord:
    for project in list_projects():
        if project.id == project_id:
            return project
    raise FileNotFoundError(project_id)


def update_project(project_id: str, request: UpdateProjectRequest) -> ProjectRecord:
    project = get_project(project_id)
    if request.summary is not None:
        project.summary = request.summary.strip()
    if request.notes is not None:
        project.notes = request.notes.strip()
    return save_project(project)


def delete_project(project_id: str) -> None:
    import shutil

    project = get_project(project_id)
    project_root = Path(project.paths["project_root"])
    if project_root.exists():
        shutil.rmtree(project_root)
