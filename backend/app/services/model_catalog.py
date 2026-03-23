from __future__ import annotations

from pathlib import Path

from ..schemas import ModelCatalog, ModelCatalogItem, ModelCatalogPaths
from ..storage import load_settings
from .llama_cpp import resolve_mmproj_path


_TXT2IMG_FILE_SUFFIXES = {".safetensors", ".ckpt"}
_LORA_FILE_SUFFIXES = {".safetensors", ".bin"}
_EMBEDDING_FILE_SUFFIXES = {".pt", ".bin", ".safetensors", ".ckpt"}
_QWEN_EDIT_FILE_SUFFIXES = {".safetensors", ".gguf"}
_QWEN_EDIT_LORA_FILE_SUFFIXES = {".safetensors", ".bin"}
_QWEN_CAPTION_FILE_SUFFIXES = {".gguf"}


def _sorted_unique_paths(paths: set[Path]) -> list[Path]:
    return sorted(paths, key=lambda item: (len(item.parts), str(item).lower()))


def _relative_label(root: Path, path: Path) -> str:
    try:
        relative = path.relative_to(root)
        return str(relative)
    except ValueError:
        return str(path)


def _embedding_token(path: Path) -> str:
    return path.stem.replace(" ", "_")


def _looks_like_unsupported_qwen_edit_model_file(path: Path) -> bool:
    name = path.name.lower()
    if path.suffix.lower() not in _QWEN_EDIT_FILE_SUFFIXES:
        return False
    if "lightning" in name and "fp8" in name and "scaled" in name:
        return True
    if "lightning" in name and ("qwen-image-edit" in name or "qwen_image_edit" in name):
        return True
    return False


def _configured_item(
    *,
    kind: str,
    value: str,
    token: str | None = None,
) -> ModelCatalogItem:
    return ModelCatalogItem(
        label=f"Current setting ({value})",
        path=value,
        relative_path=value,
        kind=kind,  # type: ignore[arg-type]
        source="configured",
        format="configured",
        token=token,
    )


def _is_transformers_model_dir(path: Path) -> bool:
    if not path.is_dir() or not (path / "config.json").exists():
        return False
    markers = (
        "processor_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "generation_config.json",
        "model.safetensors",
        "model.safetensors.index.json",
        "pytorch_model.bin",
    )
    return any((path / marker).exists() for marker in markers)


def _scan_diffusers_dirs(root: Path, *, kind: str) -> list[ModelCatalogItem]:
    if not root.exists():
        return []

    candidates = _sorted_unique_paths({marker.parent for marker in root.rglob("model_index.json")})
    items: list[ModelCatalogItem] = []
    for path in candidates:
        items.append(
            ModelCatalogItem(
                label=_relative_label(root, path),
                path=str(path.resolve()),
                relative_path=_relative_label(root, path),
                kind=kind,  # type: ignore[arg-type]
                source="local",
                format="diffusers_directory",
            )
        )
    return items


def _scan_transformers_dirs(root: Path, *, kind: str) -> list[ModelCatalogItem]:
    if not root.exists():
        return []

    candidates = _sorted_unique_paths({path.parent for path in root.rglob("config.json") if _is_transformers_model_dir(path.parent)})
    items: list[ModelCatalogItem] = []
    for path in candidates:
        items.append(
            ModelCatalogItem(
                label=_relative_label(root, path),
                path=str(path.resolve()),
                relative_path=_relative_label(root, path),
                kind=kind,  # type: ignore[arg-type]
                source="local",
                format="transformers_directory",
            )
        )
    return items


def _scan_single_files(root: Path, *, kind: str, suffixes: set[str]) -> list[ModelCatalogItem]:
    if not root.exists():
        return []

    items: list[ModelCatalogItem] = []
    for path in sorted((candidate for candidate in root.rglob("*") if candidate.is_file()), key=lambda item: str(item).lower()):
        if path.suffix.lower() not in suffixes:
            continue
        if kind == "qwen_edit" and _looks_like_unsupported_qwen_edit_model_file(path):
            continue
        if kind in ("txt2img", "qwen_edit"):
            ancestor = path.parent
            skip = False
            while ancestor != root and ancestor != ancestor.parent:
                if (ancestor / "model_index.json").exists():
                    skip = True
                    break
                ancestor = ancestor.parent
            if skip:
                continue
        token = _embedding_token(path) if kind == "embedding" else None
        items.append(
            ModelCatalogItem(
                label=_relative_label(root, path),
                path=str(path.resolve()),
                relative_path=_relative_label(root, path),
                kind=kind,  # type: ignore[arg-type]
                source="local",
                format="single_file",
                token=token,
            )
        )
    return items


def _scan_qwen_caption_ggufs(root: Path) -> list[ModelCatalogItem]:
    if not root.exists():
        return []

    items: list[ModelCatalogItem] = []
    for path in sorted((candidate for candidate in root.rglob("*.gguf") if candidate.is_file()), key=lambda item: str(item).lower()):
        if path.suffix.lower() not in _QWEN_CAPTION_FILE_SUFFIXES:
            continue
        if "mmproj" in path.name.lower():
            continue
        if resolve_mmproj_path(path) is None:
            continue
        items.append(
            ModelCatalogItem(
                label=_relative_label(root, path),
                path=str(path.resolve()),
                relative_path=_relative_label(root, path),
                kind="qwen_caption",
                source="local",
                format="llama_cpp_gguf",
            )
        )
    return items


def _with_configured(items: list[ModelCatalogItem], *, kind: str, selected_value: str, token: str | None = None) -> list[ModelCatalogItem]:
    if not selected_value:
        return items
    if any(item.path == selected_value for item in items):
        return items
    return [_configured_item(kind=kind, value=selected_value, token=token), *items]


def build_model_catalog() -> ModelCatalog:
    settings = load_settings()
    txt2img_root = Path(settings.txt2img_models_root)
    loras_root = Path(settings.loras_root)
    embeddings_root = Path(settings.embeddings_root)
    qwen_edit_root = Path(settings.qwen_edit_models_root)
    qwen_edit_loras_root = Path(settings.qwen_edit_loras_root)
    qwen_caption_root = Path(settings.qwen_caption_models_root)
    training_output_root = Path(settings.training_output_root)

    for path in (
        txt2img_root,
        loras_root,
        embeddings_root,
        qwen_edit_root,
        qwen_edit_loras_root,
        qwen_caption_root,
        training_output_root,
    ):
        path.mkdir(parents=True, exist_ok=True)

    txt2img_models = _scan_diffusers_dirs(txt2img_root, kind="txt2img")
    txt2img_models.extend(_scan_single_files(txt2img_root, kind="txt2img", suffixes=_TXT2IMG_FILE_SUFFIXES))

    qwen_edit_models = _scan_diffusers_dirs(qwen_edit_root, kind="qwen_edit")
    qwen_edit_models.extend(_scan_single_files(qwen_edit_root, kind="qwen_edit", suffixes=_QWEN_EDIT_FILE_SUFFIXES))
    qwen_edit_loras = _scan_single_files(
        qwen_edit_loras_root,
        kind="qwen_edit_lora",
        suffixes=_QWEN_EDIT_LORA_FILE_SUFFIXES,
    )
    qwen_caption_models = _scan_transformers_dirs(qwen_caption_root, kind="qwen_caption")
    qwen_caption_models.extend(_scan_qwen_caption_ggufs(qwen_caption_root))
    loras = _scan_single_files(loras_root, kind="lora", suffixes=_LORA_FILE_SUFFIXES)
    embeddings = _scan_single_files(embeddings_root, kind="embedding", suffixes=_EMBEDDING_FILE_SUFFIXES)

    return ModelCatalog(
        paths=ModelCatalogPaths(
            txt2img_models_root=str(txt2img_root.resolve()),
            loras_root=str(loras_root.resolve()),
            embeddings_root=str(embeddings_root.resolve()),
            qwen_edit_models_root=str(qwen_edit_root.resolve()),
            qwen_edit_loras_root=str(qwen_edit_loras_root.resolve()),
            qwen_caption_models_root=str(qwen_caption_root.resolve()),
            training_output_root=str(training_output_root.resolve()),
        ),
        txt2img_models=_with_configured(txt2img_models, kind="txt2img", selected_value=settings.txt2img_model_id),
        loras=loras,
        embeddings=embeddings,
        qwen_edit_models=_with_configured(qwen_edit_models, kind="qwen_edit", selected_value=settings.qwen_image_model_id),
        qwen_edit_loras=qwen_edit_loras,
        qwen_caption_models=_with_configured(
            qwen_caption_models,
            kind="qwen_caption",
            selected_value=settings.qwen_caption_model_id,
        ),
    )


def resolve_model_reference(reference: str) -> str:
    if not reference.strip():
        return reference
    path = Path(reference)
    if path.exists():
        return str(path.resolve())
    return reference
