from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

from . import config
from .caption_defaults import DEFAULT_TRAINING_TAG_SYSTEM_PROMPT, DEFAULT_TRAINING_TAG_USER_PROMPT


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class StudioSettings(BaseModel):
    studio_root: str = str(config.STUDIO_ROOT)
    runtime_root: str = str(config.RUNTIME_ROOT)
    local_python_path: str = str(config.LOCAL_PYTHON_EXE)
    local_venv_python_path: str = str(config.LOCAL_VENV_PYTHON)
    projects_root: str = str(config.PROJECTS_ROOT)
    models_root: str = str(config.MODELS_ROOT)
    txt2img_models_root: str = str(config.TXT2IMG_MODELS_ROOT)
    loras_root: str = str(config.LORAS_ROOT)
    embeddings_root: str = str(config.EMBEDDINGS_ROOT)
    qwen_edit_models_root: str = str(config.QWEN_EDIT_MODELS_ROOT)
    qwen_edit_loras_root: str = str(config.QWEN_EDIT_LORAS_ROOT)
    qwen_caption_models_root: str = str(config.QWEN_CAPTION_MODELS_ROOT)
    training_output_root: str = str(config.TRAINING_OUTPUT_ROOT)
    cache_root: str = str(config.CACHE_ROOT)
    logs_root: str = str(config.LOGS_ROOT)
    sd_scripts_root: str = str(config.SD_SCRIPTS_ROOT)
    llama_cpp_root: str = str(config.LLAMA_CPP_ROOT)
    huggingface_cache_root: str = str(config.HF_CACHE_ROOT)
    torch_cache_root: str = str(config.TORCH_CACHE_ROOT)
    qwen_image_model_id: str = "Qwen/Qwen-Image-Edit-2511"
    qwen_caption_model_id: str = "Qwen/Qwen3.5-4B"
    txt2img_model_id: str = "OnomaAIResearch/Illustrious-xl-early-release-v0"
    generator_backend: str = "local_image_pipelines"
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
    trigger_word: str = ""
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


class UpdateProjectRequest(BaseModel):
    summary: str | None = None
    notes: str | None = None


class MediaItem(BaseModel):
    name: str
    bucket: Literal["references", "generated", "dataset", "ref_outputs"]
    url: str
    size_bytes: int
    modified_at: str
    caption: str = ""


class ProjectAssetCounts(BaseModel):
    references: int = 0
    generated: int = 0
    dataset: int = 0
    ref_outputs: int = 0


class ProjectWorkspace(BaseModel):
    project: ProjectRecord
    counts: ProjectAssetCounts
    references: list[MediaItem]
    generated: list[MediaItem]
    dataset: list[MediaItem]
    ref_outputs: list[MediaItem] = Field(default_factory=list)


class ModelCatalogItem(BaseModel):
    label: str
    path: str
    relative_path: str
    kind: Literal["txt2img", "lora", "embedding", "qwen_edit", "qwen_edit_lora", "qwen_caption"]
    source: Literal["local", "configured"]
    format: str
    token: str | None = None


class ModelCatalogPaths(BaseModel):
    txt2img_models_root: str
    loras_root: str
    embeddings_root: str
    qwen_edit_models_root: str
    qwen_edit_loras_root: str
    qwen_caption_models_root: str
    training_output_root: str


class ModelCatalog(BaseModel):
    paths: ModelCatalogPaths
    txt2img_models: list[ModelCatalogItem]
    loras: list[ModelCatalogItem]
    embeddings: list[ModelCatalogItem]
    qwen_edit_models: list[ModelCatalogItem]
    qwen_edit_loras: list[ModelCatalogItem]
    qwen_caption_models: list[ModelCatalogItem]


class QwenEditLoraConfig(BaseModel):
    path: str
    scale: float = 0.9


class GenerateViewsRequest(BaseModel):
    qwen_model_id: str | None = None
    qwen_edit_loras: list[QwenEditLoraConfig] = Field(default_factory=list)
    qwen_edit_lora_path: str | None = None
    qwen_edit_lora_scale: float = 0.9
    negative_prompt: str = (
        "busy background, gradient background, props, scenery, extra people, text, watermark, "
        "logo, floor shadow, cropped feet, cropped head"
    )
    num_inference_steps: int = 28
    guidance_scale: float = 1.0
    true_cfg_scale: float = 3.5
    seed: int = -1
    template_ids: list[str] | None = None


class LoraConfig(BaseModel):
    path: str
    weight: float = 1.0
    target: Literal["positive", "negative"] = "positive"


class GenerateReferenceRequest(BaseModel):
    model_id: str | None = None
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
    sampling_method: Literal["DPM++ 2M", "Euler", "Euler a", "DDIM"] = "DPM++ 2M"
    clip_skip: int = 2
    seed: int = -1
    num_images: int = 1
    lora_configs: list[LoraConfig] = Field(default_factory=list)
    positive_embedding_paths: list[str] = Field(default_factory=list)
    negative_embedding_paths: list[str] = Field(default_factory=list)


class ImportGeneratedRequest(BaseModel):
    file_names: list[str]


class ImportFolderRequest(BaseModel):
    folder_path: str


class UpdateCaptionRequest(BaseModel):
    caption: str = ""


class BatchCaptionRequest(BaseModel):
    image_names: list[str]
    caption: str = ""
    mode: Literal["replace", "prepend", "append", "search_replace", "delete"] = "prepend"
    search: str = ""


class AutoCaptionRequest(BaseModel):
    image_names: list[str] | None = None
    model_id: str | None = None
    quantization: Literal["none", "4bit", "8bit"] = "none"
    system_prompt: str = DEFAULT_TRAINING_TAG_SYSTEM_PROMPT
    user_prompt: str = DEFAULT_TRAINING_TAG_USER_PROMPT
    temperature: float = 0.0
    top_p: float = 0.0
    max_new_tokens: int = 1024
    image_size: int = 1024
    batch_size: int = 1
    overwrite_existing: bool = True
    use_cpu: bool = False
    use_sdpa: bool = True
    disable_think: bool = True


class TrainingStartRequest(BaseModel):
    base_model: str | None = None
    output_dir: str | None = None
    resolution: int = 1024
    epochs: int = 12
    batch_size: int = 2
    num_repeats: int = 10
    save_every_n_epochs: int = 1
    network_dim: int = 32
    network_alpha: int = 16
    optimizer_type: str = "Prodigy"
    learning_rate: float = 1.0
    lr_scheduler: str = "cosine"
    lr_warmup_steps: int = 0
    mixed_precision: Literal["no", "fp16", "bf16"] = "bf16"
    clip_skip: int = 2
    seed: int = 42
    max_token_length: int = 225
    min_snr_gamma: float = 5.0
    noise_offset: float = 0.0357
    shuffle_caption: bool = True
    keep_tokens: int = 1
    train_unet_only: bool = True
    cache_latents: bool = True
    cache_latents_to_disk: bool = True
    cache_text_encoder_outputs: bool = True
    cache_text_encoder_outputs_to_disk: bool = True
    gradient_checkpointing: bool = True
    sdpa: bool = True


class TrainingStatus(BaseModel):
    project_id: str
    status: Literal["idle", "starting", "running", "succeeded", "failed"]
    message: str | None = None
    command: list[str] = Field(default_factory=list)
    output_dir: str | None = None
    dataset_config_path: str | None = None
    log_path: str | None = None
    produced_files: list[str] = Field(default_factory=list)
    latest_log_lines: list[str] = Field(default_factory=list)
    started_at: str | None = None
    finished_at: str | None = None
    exit_code: int | None = None
