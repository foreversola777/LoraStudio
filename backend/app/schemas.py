from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

from . import config


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class StudioSettings(BaseModel):
    studio_root: str = str(config.STUDIO_ROOT)
    runtime_root: str = str(config.RUNTIME_ROOT)
    local_python_path: str = str(config.LOCAL_PYTHON_EXE)
    local_venv_python_path: str = str(config.LOCAL_VENV_PYTHON)
    projects_root: str = str(config.PROJECTS_ROOT)
    models_root: str = str(config.MODELS_ROOT)
    cache_root: str = str(config.CACHE_ROOT)
    logs_root: str = str(config.LOGS_ROOT)
    sd_scripts_root: str = str(config.SD_SCRIPTS_ROOT)
    huggingface_cache_root: str = str(config.HF_CACHE_ROOT)
    torch_cache_root: str = str(config.TORCH_CACHE_ROOT)
    qwen_image_model_id: str = "Qwen/Qwen-Image-Edit-2511"
    qwen_caption_model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    txt2img_model_id: str = "OnomaAIResearch/Illustrious-xl-early-release-v0"
    generator_backend: Literal["qwen_image_edit_2511"] = "qwen_image_edit_2511"
    created_at: str = Field(default_factory=utc_now)
    updated_at: str = Field(default_factory=utc_now)


class SetupCheck(BaseModel):
    key: str
    label: str
    status: Literal["ok", "warning", "missing"]
    message: str
    path: str | None = None
    action: str | None = None


class SetupStatus(BaseModel):
    checked_at: str = Field(default_factory=utc_now)
    summary: str
    dependency_policy: str = "Everything should resolve inside .studio/ rather than the system drive."
    checks: list[SetupCheck]
    gpu_name: str | None = None
    gpu_memory: str | None = None


class DatasetGuidance(BaseModel):
    minimum_experiment: int = 6
    practical_minimum: int = 12
    recommended_target: int = 20
    preferred_target: int = 28
    rationale: str
    source_notes: list[str]


class ViewTemplate(BaseModel):
    id: str
    label: str
    category: Literal["core", "pose", "close_up", "expression", "detail"]
    shot_type: Literal["full_body", "upper_body", "close_up", "detail"]
    prompt: str


class CreateProjectRequest(BaseModel):
    name: str
    trigger_word: str
    summary: str = ""
    notes: str = ""
    target_image_count: int = 20


class ProjectRecord(BaseModel):
    id: str
    name: str
    slug: str
    trigger_word: str
    summary: str = ""
    notes: str = ""
    target_image_count: int = 20
    status: Literal["draft", "dataset", "training", "completed"] = "draft"
    paths: dict[str, str]
    created_at: str = Field(default_factory=utc_now)
    updated_at: str = Field(default_factory=utc_now)


class MediaItem(BaseModel):
    name: str
    bucket: Literal["references", "generated", "dataset"]
    url: str
    size_bytes: int
    modified_at: str
    caption: str = ""


class ProjectAssetCounts(BaseModel):
    references: int = 0
    generated: int = 0
    dataset: int = 0


class ProjectWorkspace(BaseModel):
    project: ProjectRecord
    counts: ProjectAssetCounts
    references: list[MediaItem]
    generated: list[MediaItem]
    dataset: list[MediaItem]


class GenerateViewsRequest(BaseModel):
    negative_prompt: str = (
        "busy background, gradient background, props, scenery, extra people, text, watermark, "
        "logo, floor shadow, cropped feet, cropped head"
    )
    num_inference_steps: int = 36
    guidance_scale: float = 1.0
    true_cfg_scale: float = 4.0
    template_ids: list[str] | None = None


class ImportGeneratedRequest(BaseModel):
    file_names: list[str]


class UpdateCaptionRequest(BaseModel):
    caption: str = ""


class GenerateReferenceRequest(BaseModel):
    prompt: str
    negative_prompt: str = (
        "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, "
        "fewer digits, cropped, worst quality, low quality, jpeg artifacts, signature, "
        "watermark, username, blurry"
    )
    width: int = 1024
    height: int = 1024
    num_inference_steps: int = 28
    guidance_scale: float = 7.0
    seed: int = -1


class BatchCaptionRequest(BaseModel):
    image_names: list[str]
    caption: str
    mode: Literal["replace", "prepend", "append"] = "prepend"
