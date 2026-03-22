from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

from PIL import Image

from ..storage import load_settings
from .guidance import view_templates


class QwenImageEditService:
    """
    Real deployment target for Qwen/Qwen-Image-Edit-2511.
    This is prepared for the official Diffusers usage path.
    """

    def __init__(self) -> None:
        self.pipeline = None
        self.loaded_model_id: str | None = None

    def _ensure_pipeline(self, model_id: str, cache_dir: str) -> None:
        if self.pipeline is not None and self.loaded_model_id == model_id:
            return

        os.environ.setdefault("HF_HOME", cache_dir)
        os.environ.setdefault("TRANSFORMERS_CACHE", cache_dir)
        os.environ.setdefault("TORCH_HOME", load_settings().torch_cache_root)

        import torch
        from diffusers import QwenImageEditPlusPipeline

        self.pipeline = QwenImageEditPlusPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            cache_dir=cache_dir,
        )
        self.pipeline.to("cuda")
        self.pipeline.set_progress_bar_config(disable=None)
        self.loaded_model_id = model_id

    def generate_views(
        self,
        reference_paths: Iterable[Path],
        output_dir: Path,
        *,
        true_cfg_scale: float = 4.0,
        num_inference_steps: int = 40,
        guidance_scale: float = 1.0,
        negative_prompt: str = " ",
        template_ids: list[str] | None = None,
    ) -> list[Path]:
        settings = load_settings()
        self._ensure_pipeline(settings.qwen_image_model_id, settings.huggingface_cache_root)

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
