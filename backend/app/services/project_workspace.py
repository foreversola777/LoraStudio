from __future__ import annotations

import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from fastapi import UploadFile

from ..schemas import BatchCaptionRequest, GenerateReferenceRequest, GenerateViewsRequest, MediaItem, ProjectAssetCounts, ProjectRecord, ProjectWorkspace
from ..storage import save_project
from .projects import get_project
from .qwen_image_edit import qwen_image_edit_service
from .txt2img import txt2img_service


MediaBucket = Literal["references", "generated", "dataset"]

_ALLOWED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
_BUCKET_TO_PATH_KEY: dict[MediaBucket, str] = {
    "references": "references_dir",
    "generated": "generated_dir",
    "dataset": "dataset_dir",
}


def _iso_from_timestamp(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()


def _bucket_dir(project: ProjectRecord, bucket: MediaBucket) -> Path:
    return Path(project.paths[_BUCKET_TO_PATH_KEY[bucket]])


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


def _workspace(project: ProjectRecord) -> ProjectWorkspace:
    references = _list_bucket(project, "references")
    generated = _list_bucket(project, "generated")
    dataset = _list_bucket(project, "dataset")
    return ProjectWorkspace(
        project=project,
        counts=ProjectAssetCounts(
            references=len(references),
            generated=len(generated),
            dataset=len(dataset),
        ),
        references=references,
        generated=generated,
        dataset=dataset,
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
        true_cfg_scale=request.true_cfg_scale,
        num_inference_steps=request.num_inference_steps,
        guidance_scale=request.guidance_scale,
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
    reference_dir = _bucket_dir(project, "references")
    reference_dir.mkdir(parents=True, exist_ok=True)

    image = txt2img_service.generate(
        prompt=request.prompt,
        negative_prompt=request.negative_prompt,
        width=request.width,
        height=request.height,
        num_inference_steps=request.num_inference_steps,
        guidance_scale=request.guidance_scale,
        seed=request.seed,
    )

    import random
    seed_tag = request.seed if request.seed >= 0 else random.randint(0, 99999)
    file_name = f"gen_ref_{seed_tag}.png"
    target = _ensure_unique_path(reference_dir, file_name)
    image.save(target)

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
        else:  # append
            new_caption = f"{existing}, {request.caption.strip()}" if existing else request.caption.strip()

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
