from __future__ import annotations

import os
import random

from PIL import Image

from ..storage import load_settings


class Txt2ImgService:
    """
    Text-to-image generation using SDXL / Illustrious-XL pipelines.
    Used to generate reference images from text prompts.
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
        from diffusers import StableDiffusionXLPipeline

        self.pipeline = StableDiffusionXLPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            use_safetensors=True,
            cache_dir=cache_dir,
        )
        self.pipeline.to("cuda")
        self.pipeline.set_progress_bar_config(disable=None)
        self.loaded_model_id = model_id

    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int = 28,
        guidance_scale: float = 7.0,
        seed: int = -1,
    ) -> Image.Image:
        settings = load_settings()
        self._ensure_pipeline(settings.txt2img_model_id, settings.huggingface_cache_root)

        if self.pipeline is None:
            raise RuntimeError("Text-to-image pipeline failed to load.")

        import torch

        actual_seed = seed if seed >= 0 else random.randint(0, 2**32 - 1)
        generator = torch.manual_seed(actual_seed)

        output = self.pipeline(
            prompt=prompt,
            negative_prompt=negative_prompt or None,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
            num_images_per_prompt=1,
        )
        return output.images[0]


txt2img_service = Txt2ImgService()
