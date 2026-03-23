from __future__ import annotations

import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from fastapi import UploadFile

from ..schemas import AutoCaptionRequest, BatchCaptionRequest, GenerateReferenceRequest, GenerateViewsRequest, MediaItem, ProjectAssetCounts, ProjectRecord, ProjectWorkspace
from ..storage import load_settings, save_project
from .projects import get_project
from .captioning import qwen_caption_service
from .qwen_image_edit import qwen_image_edit_service
from .txt2img import txt2img_service


MediaBucket = Literal["references", "generated", "dataset", "ref_outputs"]

_ALLOWED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
_BUCKET_TO_PATH_KEY: dict[MediaBucket, str] = {
    "references": "references_dir",
    "ref_outputs": "ref_outputs_dir",
    "generated": "generated_dir",
    "dataset": "dataset_dir",
}


def _iso_from_timestamp(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()


def _bucket_dir(project: ProjectRecord, bucket: MediaBucket) -> Path:
    key = _BUCKET_TO_PATH_KEY[bucket]
    if key not in project.paths:
        if bucket == "ref_outputs":
            fallback = Path(project.paths["project_root"]) / "ref_outputs"
            fallback.mkdir(parents=True, exist_ok=True)
            return fallback
        raise KeyError(key)
    return Path(project.paths[key])


def _project_media_url(project_id: str, bucket: MediaBucket, file_name: str) -> str:
    return f"/api/projects/{project_id}/media/{bucket}/{quote(file_name)}"


def _media_item(project: ProjectRecord, bucket: MediaBucket, path: Path) -> MediaItem:
    stat = path.stat()
    caption = ""
    if bucket == "dataset":
        caption_path = path.with_suffix(".txt")
        if caption_path.exists():
            caption = caption_path.read_text(encoding="utf-8").strip()
    return MediaItem(
        name=path.name,
        bucket=bucket,
        url=_project_media_url(project.id, bucket, path.name),
        size_bytes=stat.st_size,
        modified_at=_iso_from_timestamp(stat.st_mtime),
        caption=caption,
    )


def _list_bucket(project: ProjectRecord, bucket: MediaBucket) -> list[MediaItem]:
    directory = _bucket_dir(project, bucket)
    directory.mkdir(parents=True, exist_ok=True)

    items = [
        _media_item(project, bucket, path)
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in _ALLOWED_IMAGE_SUFFIXES
    ]
    return sorted(items, key=lambda item: item.modified_at, reverse=True)


def _bucket_dir_safe(project: ProjectRecord, bucket: MediaBucket) -> Path:
    """Return bucket dir, creating it if needed. For ref_outputs, fall back gracefully."""
    key = _BUCKET_TO_PATH_KEY[bucket]
    if key not in project.paths:
        # Legacy projects without ref_outputs_dir
        if bucket == "ref_outputs":
            fallback = Path(project.paths["project_root"]) / "ref_outputs"
            fallback.mkdir(parents=True, exist_ok=True)
            return fallback
        raise KeyError(key)
    return Path(project.paths[key])


def _workspace(project: ProjectRecord) -> ProjectWorkspace:
    references = _list_bucket(project, "references")
    generated = _list_bucket(project, "generated")
    dataset = _list_bucket(project, "dataset")
    ref_outputs = _list_bucket(project, "ref_outputs")
    return ProjectWorkspace(
        project=project,
        counts=ProjectAssetCounts(
            references=len(references),
            generated=len(generated),
            dataset=len(dataset),
            ref_outputs=len(ref_outputs),
        ),
        references=references,
        generated=generated,
        dataset=dataset,
        ref_outputs=ref_outputs,
    )


def get_project_workspace(project_id: str) -> ProjectWorkspace:
    return _workspace(get_project(project_id))


def _sanitize_file_name(name: str, fallback_stem: str) -> str:
    raw_name = Path(name or "").name
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(raw_name).stem).strip("_") or fallback_stem
    suffix = Path(raw_name).suffix.lower()
    if suffix not in _ALLOWED_IMAGE_SUFFIXES:
        suffix = ".png"
    return f"{stem}{suffix}"


def _ensure_unique_path(directory: Path, file_name: str) -> Path:
    candidate = directory / file_name
    if not candidate.exists():
        return candidate

    stem = candidate.stem
    suffix = candidate.suffix
    index = 2
    while True:
        retry = directory / f"{stem}_{index}{suffix}"
        if not retry.exists():
            return retry
        index += 1


def store_reference_uploads(project_id: str, uploads: list[UploadFile]) -> ProjectWorkspace:
    project = get_project(project_id)
    reference_dir = _bucket_dir(project, "references")
    reference_dir.mkdir(parents=True, exist_ok=True)

    saved_any = False
    for index, upload in enumerate(uploads, start=1):
        if not upload.filename:
            continue

        target = _ensure_unique_path(reference_dir, _sanitize_file_name(upload.filename, f"reference_{index}"))
        with target.open("wb") as handle:
            shutil.copyfileobj(upload.file, handle)
        upload.file.close()
        saved_any = True

    if not saved_any:
        raise ValueError("No image file was uploaded.")

    return _workspace(project)


def store_dataset_uploads(project_id: str, uploads: list[UploadFile]) -> ProjectWorkspace:
    project = get_project(project_id)
    dataset_dir = _bucket_dir(project, "dataset")
    dataset_dir.mkdir(parents=True, exist_ok=True)

    saved_any = False
    for index, upload in enumerate(uploads, start=1):
        if not upload.filename:
            continue

        target = _ensure_unique_path(dataset_dir, _sanitize_file_name(upload.filename, f"dataset_{index}"))
        with target.open("wb") as handle:
            shutil.copyfileobj(upload.file, handle)
        upload.file.close()
        saved_any = True

    if not saved_any:
        raise ValueError("No image file was uploaded.")

    if project.status == "draft":
        project = project.model_copy(update={"status": "dataset"})
        project = save_project(project)

    return _workspace(project)


def import_folder_to_dataset(project_id: str, folder_path: str) -> ProjectWorkspace:
    source_dir = Path(folder_path)
    if not source_dir.is_dir():
        raise ValueError(f"文件夹不存在: {folder_path}")

    project = get_project(project_id)
    dataset_dir = _bucket_dir(project, "dataset")
    dataset_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    for source in sorted(source_dir.iterdir()):
        if not source.is_file() or source.suffix.lower() not in _ALLOWED_IMAGE_SUFFIXES:
            continue
        target = _ensure_unique_path(dataset_dir, source.name)
        shutil.copy2(source, target)
        # copy matching .txt caption file if it exists
        caption_source = source.with_suffix(".txt")
        if caption_source.exists():
            caption_target = target.with_suffix(".txt")
            shutil.copy2(caption_source, caption_target)
        copied += 1

    if copied == 0:
        raise ValueError(f"文件夹中没有找到图片文件: {folder_path}")

    if project.status == "draft":
        project = project.model_copy(update={"status": "dataset"})
        project = save_project(project)

    return _workspace(project)


def run_project_generation(project_id: str, request: GenerateViewsRequest) -> ProjectWorkspace:
    project = get_project(project_id)
    reference_dir = _bucket_dir(project, "references")
    reference_paths = sorted(
        path for path in reference_dir.iterdir() if path.is_file() and path.suffix.lower() in _ALLOWED_IMAGE_SUFFIXES
    )
    if not reference_paths:
        raise ValueError("Upload at least one reference image before generating views.")

    output_dir = _bucket_dir(project, "generated")
    qwen_image_edit_service.generate_views(
        reference_paths,
        output_dir,
        model_id=request.qwen_model_id,
        qwen_edit_loras=request.qwen_edit_loras,
        qwen_edit_lora_path=request.qwen_edit_lora_path,
        qwen_edit_lora_scale=request.qwen_edit_lora_scale,
        true_cfg_scale=request.true_cfg_scale,
        num_inference_steps=request.num_inference_steps,
        guidance_scale=request.guidance_scale,
        seed=request.seed,
        negative_prompt=request.negative_prompt,
        template_ids=request.template_ids,
    )
    return _workspace(project)


def _copy_to_dataset(project: ProjectRecord, source_file_names: list[str]) -> ProjectWorkspace:
    generated_dir = _bucket_dir(project, "generated")
    dataset_dir = _bucket_dir(project, "dataset")
    dataset_dir.mkdir(parents=True, exist_ok=True)

    copied_any = False
    for file_name in source_file_names:
        source = resolve_media_file(project.id, "generated", file_name)
        target = _ensure_unique_path(dataset_dir, source.name)
        shutil.copy2(source, target)
        copied_any = True

    if not copied_any:
        raise ValueError("Choose at least one generated image to add into the dataset.")

    if project.status == "draft":
        project = project.model_copy(update={"status": "dataset"})
        project = save_project(project)

    return _workspace(project)


def import_generated_to_dataset(project_id: str, file_names: list[str]) -> ProjectWorkspace:
    project = get_project(project_id)
    return _copy_to_dataset(project, file_names)


def update_dataset_caption(project_id: str, image_name: str, caption: str) -> ProjectWorkspace:
    project = get_project(project_id)
    image_path = resolve_media_file(project.id, "dataset", image_name)
    caption_path = image_path.with_suffix(".txt")
    normalized = caption.strip()

    if normalized:
        caption_path.write_text(f"{normalized}\n", encoding="utf-8")
    elif caption_path.exists():
        caption_path.unlink()

    return _workspace(project)


def generate_reference_image(project_id: str, request: GenerateReferenceRequest) -> ProjectWorkspace:
    project = get_project(project_id)
    output_dir = _bucket_dir(project, "ref_outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    lora_paths = [lc.path for lc in request.lora_configs]
    lora_weights = [lc.weight for lc in request.lora_configs]

    images = txt2img_service.generate(
        model_id=request.model_id,
        prompt=request.prompt,
        negative_prompt=request.negative_prompt,
        width=request.width,
        height=request.height,
        num_inference_steps=request.num_inference_steps,
        guidance_scale=request.guidance_scale,
        sampling_method=request.sampling_method,
        clip_skip=request.clip_skip,
        seed=request.seed,
        num_images=request.num_images,
        lora_paths=lora_paths,
        lora_weights=lora_weights,
        positive_embedding_paths=request.positive_embedding_paths,
        negative_embedding_paths=request.negative_embedding_paths,
    )

    import random
    seed_tag = request.seed if request.seed >= 0 else random.randint(0, 99999)
    for index, image in enumerate(images, start=1):
        file_name = f"gen_ref_{seed_tag}_{index:02d}.png"
        target = _ensure_unique_path(output_dir, file_name)
        image.save(target)

    return _workspace(project)


def import_ref_outputs_to_references(project_id: str, file_names: list[str]) -> ProjectWorkspace:
    project = get_project(project_id)
    ref_outputs_dir = _bucket_dir(project, "ref_outputs")
    references_dir = _bucket_dir(project, "references")
    references_dir.mkdir(parents=True, exist_ok=True)

    for file_name in file_names:
        source = resolve_media_file(project_id, "ref_outputs", file_name)
        target = _ensure_unique_path(references_dir, source.name)
        shutil.copy2(source, target)

    return _workspace(project)


def delete_ref_output(project_id: str, file_name: str) -> ProjectWorkspace:
    project = get_project(project_id)
    path = resolve_media_file(project_id, "ref_outputs", file_name)
    path.unlink()
    return _workspace(project)


def auto_caption_dataset(project_id: str, request: AutoCaptionRequest) -> ProjectWorkspace:
    project = get_project(project_id)
    dataset_dir = _bucket_dir(project, "dataset")
    dataset_dir.mkdir(parents=True, exist_ok=True)

    if request.image_names:
        image_paths = [resolve_media_file(project_id, "dataset", name) for name in request.image_names]
    else:
        image_paths = sorted(
            path for path in dataset_dir.iterdir() if path.is_file() and path.suffix.lower() in _ALLOWED_IMAGE_SUFFIXES
        )

    pending_paths: list[Path] = []
    for image_path in image_paths:
        caption_path = image_path.with_suffix(".txt")
        if request.overwrite_existing or not caption_path.exists():
            pending_paths.append(image_path)

    if not pending_paths:
        return _workspace(project)

    model_id = request.model_id or load_settings().qwen_caption_model_id
    try:
        captions = qwen_caption_service.caption_paths(pending_paths, request, model_id)
        for image_path, caption in zip(pending_paths, captions):
            image_path.with_suffix(".txt").write_text(f"{caption.strip()}\n", encoding="utf-8")
    finally:
        qwen_caption_service.unload()

    return _workspace(project)


def batch_update_captions(project_id: str, request: BatchCaptionRequest) -> ProjectWorkspace:
    project = get_project(project_id)
    for image_name in request.image_names:
        image_path = resolve_media_file(project_id, "dataset", image_name)
        caption_path = image_path.with_suffix(".txt")

        existing = ""
        if caption_path.exists():
            existing = caption_path.read_text(encoding="utf-8").strip()

        if request.mode == "replace":
            new_caption = request.caption.strip()
        elif request.mode == "prepend":
            new_caption = f"{request.caption.strip()}, {existing}" if existing else request.caption.strip()
        elif request.mode == "append":
            new_caption = f"{existing}, {request.caption.strip()}" if existing else request.caption.strip()
        elif request.mode == "search_replace":
            new_caption = existing.replace(request.search, request.caption)
        elif request.mode == "delete":
            # Remove matching tags (comma-separated), clean up extra commas
            tags = [t.strip() for t in existing.split(",")]
            search_term = request.search.strip() if request.search else request.caption.strip()
            tags = [t for t in tags if t and t != search_term]
            new_caption = ", ".join(tags)
        else:
            new_caption = existing

        if new_caption:
            caption_path.write_text(f"{new_caption}\n", encoding="utf-8")
        elif caption_path.exists():
            caption_path.unlink()

    return _workspace(project)


def delete_reference_image(project_id: str, file_name: str) -> ProjectWorkspace:
    project = get_project(project_id)
    path = resolve_media_file(project_id, "references", file_name)
    path.unlink()
    return _workspace(project)


def delete_dataset_image(project_id: str, file_name: str) -> ProjectWorkspace:
    project = get_project(project_id)
    path = resolve_media_file(project_id, "dataset", file_name)
    path.unlink()
    caption_path = path.with_suffix(".txt")
    if caption_path.exists():
        caption_path.unlink()
    return _workspace(project)


def resolve_media_file(project_id: str, bucket: MediaBucket, file_name: str) -> Path:
    project = get_project(project_id)
    if Path(file_name).name != file_name:
        raise ValueError("Nested file paths are not allowed.")

    root = _bucket_dir(project, bucket).resolve()
    path = (root / file_name).resolve()
    path.relative_to(root)

    if not path.exists() or not path.is_file():
        raise FileNotFoundError(file_name)
    return path
