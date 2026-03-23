from __future__ import annotations

import json
from pathlib import Path

from . import config
from .schemas import ProjectRecord, StudioSettings, utc_now


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_settings() -> StudioSettings:
    config.ensure_layout()
    payload = _load_json(config.SETTINGS_FILE)
    if payload is None:
        settings = StudioSettings()
        save_settings(settings)
        return settings
    if payload.get("generator_backend") == "qwen_image_edit_2511":
        payload["generator_backend"] = "local_image_pipelines"
    if payload.get("qwen_caption_model_id") == "Qwen/Qwen2.5-VL-7B-Instruct":
        payload["qwen_caption_model_id"] = "Qwen/Qwen3.5-4B"
    return StudioSettings(**payload)


def save_settings(settings: StudioSettings) -> StudioSettings:
    config.ensure_layout()
    payload = settings.model_dump(mode="json")
    payload["updated_at"] = utc_now()
    saved = StudioSettings(**payload)
    for path_value in (
        saved.projects_root,
        saved.models_root,
        saved.txt2img_models_root,
        saved.loras_root,
        saved.embeddings_root,
        saved.qwen_edit_models_root,
        saved.qwen_caption_models_root,
        saved.training_output_root,
        saved.cache_root,
        saved.logs_root,
        saved.huggingface_cache_root,
        saved.torch_cache_root,
        saved.llama_cpp_root,
    ):
        Path(path_value).mkdir(parents=True, exist_ok=True)
    _write_json(config.SETTINGS_FILE, saved.model_dump(mode="json"))
    return saved


def _project_file(project_root: Path) -> Path:
    return project_root / "project.json"


def save_project(project: ProjectRecord) -> ProjectRecord:
    project_root = Path(project.paths["project_root"])
    payload = project.model_dump(mode="json")
    payload["updated_at"] = utc_now()
    saved = ProjectRecord(**payload)
    _write_json(_project_file(project_root), saved.model_dump(mode="json"))
    return saved


def list_projects() -> list[ProjectRecord]:
    config.ensure_layout()
    projects: list[ProjectRecord] = []
    for path in sorted(config.PROJECTS_ROOT.iterdir(), key=lambda item: item.name):
        if not path.is_dir():
            continue
        payload = _load_json(_project_file(path))
        if payload is not None:
            projects.append(ProjectRecord(**payload))
    return sorted(projects, key=lambda item: item.updated_at, reverse=True)
