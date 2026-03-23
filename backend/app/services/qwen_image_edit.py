from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Iterable

from PIL import Image

from ..storage import load_settings
from .guidance import view_templates
from .model_catalog import resolve_model_reference

logger = logging.getLogger(__name__)

_GGUF_SUFFIX = ".gguf"
_SAFETENSORS_SUFFIX = ".safetensors"


def _is_single_file(path_str: str) -> bool:
    p = Path(path_str)
    return p.is_file() and p.suffix.lower() in {_GGUF_SUFFIX, _SAFETENSORS_SUFFIX}


class QwenImageEditService:
    """
    Qwen/Qwen-Image-Edit-2511 pipeline.

    Supports three loading modes:
    1. Standard diffusers directory  → from_pretrained directly
    2. FP8 single .safetensors file  → QwenImageTransformer2DModel.from_single_file
    3. GGUF single .gguf file        → QwenImageTransformer2DModel.from_single_file + GGUFQuantizationConfig

    In all cases uses enable_model_cpu_offload() to stay within 24 GB VRAM.
    """

    def __init__(self) -> None:
        self.pipeline = None
        self.loaded_model_id: str | None = None

    def _load_transformer_from_single_file(self, file_path: str, base_model_id: str, cache_dir: str) -> object:
        """Load transformer weights from a single FP8/GGUF file."""
        import torch
        from diffusers import QwenImageTransformer2DModel

        suffix = Path(file_path).suffix.lower()
        load_kwargs: dict[str, object] = {
            "config": base_model_id,
            "subfolder": "transformer",
            "torch_dtype": torch.bfloat16,
            "cache_dir": cache_dir,
        }

        if suffix == _GGUF_SUFFIX:
            from diffusers import GGUFQuantizationConfig
            load_kwargs["quantization_config"] = GGUFQuantizationConfig(compute_dtype=torch.bfloat16)

        logger.info("Loading Qwen Edit transformer from single file: %s", file_path)
        return QwenImageTransformer2DModel.from_single_file(file_path, **load_kwargs)

    def _ensure_pipeline(self, model_id: str, cache_dir: str) -> None:
        resolved_model = resolve_model_reference(model_id)
        if self.pipeline is not None and self.loaded_model_id == resolved_model:
            return

        os.environ.setdefault("HF_HOME", cache_dir)
        os.environ.setdefault("TRANSFORMERS_CACHE", cache_dir)
        os.environ.setdefault("TORCH_HOME", load_settings().torch_cache_root)

        import torch
        from diffusers import QwenImageEditPlusPipeline

        settings = load_settings()
        base_model_id = settings.qwen_image_model_id

        if _is_single_file(resolved_model):
            # FP8 / GGUF single file: load transformer separately, rest from base model
            transformer = self._load_transformer_from_single_file(resolved_model, base_model_id, cache_dir)
            resolved_base = resolve_model_reference(base_model_id)
            self.pipeline = QwenImageEditPlusPipeline.from_pretrained(
                resolved_base,
                transformer=transformer,
                torch_dtype=torch.bfloat16,
                cache_dir=cache_dir,
                local_files_only=Path(resolved_base).exists(),
            )
        else:
            # Standard diffusers directory or HF model ID
            self.pipeline = QwenImageEditPlusPipeline.from_pretrained(
                resolved_model,
                torch_dtype=torch.bfloat16,
                cache_dir=cache_dir,
                local_files_only=Path(resolved_model).exists(),
            )

        self.pipeline.enable_model_cpu_offload()
        self.pipeline.set_progress_bar_config(disable=None)
        self.loaded_model_id = resolved_model

    def generate_views(
        self,
        reference_paths: Iterable[Path],
        output_dir: Path,
        *,
        model_id: str | None = None,
        true_cfg_scale: float = 4.0,
        num_inference_steps: int = 40,
        guidance_scale: float = 1.0,
        negative_prompt: str = " ",
        template_ids: list[str] | None = None,
    ) -> list[Path]:
        settings = load_settings()
        selected_model = model_id or settings.qwen_image_model_id
        self._ensure_pipeline(selected_model, settings.huggingface_cache_root)

        if self.pipeline is None:
            raise RuntimeError("Qwen image pipeline failed to load.")

        refs = [Image.open(path).convert("RGB") for path in reference_paths]
        if not refs:
            raise ValueError("At least one reference image is required for Qwen Image Edit.")

        output_dir.mkdir(parents=True, exist_ok=True)
        saved: list[Path] = []

        all_templates = view_templates()
        if template_ids:
            id_set = set(template_ids)
            templates = [t for t in all_templates if t.id in id_set]
        else:
            templates = [t for t in all_templates if t.category == "core"]

        import torch

        for index, template in enumerate(templates, start=1):
            output = self.pipeline(
                image=refs if len(refs) > 1 else refs[0],
                prompt=template.prompt,
                negative_prompt=negative_prompt,
                generator=torch.manual_seed(index),
                true_cfg_scale=true_cfg_scale,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                num_images_per_prompt=1,
            )
            image = output.images[0]
            path = output_dir / f"{index:02d}_{template.id}.png"
            image.save(path)
            saved.append(path)

        return saved


qwen_image_edit_service = QwenImageEditService()
