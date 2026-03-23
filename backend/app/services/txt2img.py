from __future__ import annotations

import os
import random
from pathlib import Path

from PIL import Image

from ..storage import load_settings
from .model_catalog import resolve_model_reference


def _append_tokens(text: str, tokens: list[str]) -> str:
    clean_tokens = [token.strip() for token in tokens if token.strip()]
    if not clean_tokens:
        return text.strip()
    parts = [text.strip(), ", ".join(clean_tokens)]
    return ", ".join(part for part in parts if part)


class Txt2ImgService:
    """
    Text-to-image generation using SDXL / Illustrious-compatible pipelines.
    Supports local checkpoint discovery, LoRA loading, textual inversion,
    sampler switching, clip skip, and multi-image output.
    """

    def __init__(self) -> None:
        self.pipeline = None
        self.loaded_model_id: str | None = None
        self.loaded_embedding_tokens: list[str] = []

    def _clear_runtime_adapters(self) -> None:
        if self.pipeline is None:
            return
        if self.loaded_embedding_tokens:
            try:
                self.pipeline.unload_textual_inversion(tokens=self.loaded_embedding_tokens)
            except Exception:
                self.pipeline.unload_textual_inversion()
            self.loaded_embedding_tokens = []
        try:
            self.pipeline.unload_lora_weights()
        except Exception:
            pass

    def _ensure_pipeline(self, model_id: str, cache_dir: str) -> None:
        resolved_model = resolve_model_reference(model_id)
        if self.pipeline is not None and self.loaded_model_id == resolved_model:
            return

        os.environ.setdefault("HF_HOME", cache_dir)
        os.environ.setdefault("TRANSFORMERS_CACHE", cache_dir)
        os.environ.setdefault("TORCH_HOME", load_settings().torch_cache_root)

        import torch
        from diffusers import StableDiffusionXLPipeline

        self.pipeline = None
        self.loaded_embedding_tokens = []

        model_path = Path(resolved_model)
        if model_path.exists() and model_path.is_file():
            self.pipeline = StableDiffusionXLPipeline.from_single_file(
                str(model_path),
                torch_dtype=torch.float16,
                cache_dir=cache_dir,
            )
        else:
            self.pipeline = StableDiffusionXLPipeline.from_pretrained(
                resolved_model,
                torch_dtype=torch.float16,
                cache_dir=cache_dir,
                local_files_only=model_path.exists(),
            )

        self.pipeline.to("cuda")
        self.pipeline.set_progress_bar_config(disable=None)
        self.loaded_model_id = resolved_model

    def _apply_scheduler(self, sampling_method: str) -> None:
        if self.pipeline is None:
            raise RuntimeError("Text-to-image pipeline failed to load.")

        from diffusers import DDIMScheduler, DPMSolverMultistepScheduler, EulerAncestralDiscreteScheduler, EulerDiscreteScheduler

        scheduler_map = {
            "DPM++ 2M": DPMSolverMultistepScheduler,
            "Euler": EulerDiscreteScheduler,
            "Euler a": EulerAncestralDiscreteScheduler,
            "DDIM": DDIMScheduler,
        }
        scheduler_cls = scheduler_map.get(sampling_method, DPMSolverMultistepScheduler)
        self.pipeline.scheduler = scheduler_cls.from_config(self.pipeline.scheduler.config)

    def _load_loras(self, lora_paths: list[str], lora_weights: list[float] | None = None) -> None:
        if self.pipeline is None or not lora_paths:
            return

        weights = lora_weights or [1.0] * len(lora_paths)
        if len(weights) < len(lora_paths):
            weights.extend([1.0] * (len(lora_paths) - len(weights)))

        adapter_names: list[str] = []
        for index, lora_path in enumerate(lora_paths, start=1):
            path = Path(lora_path)
            if not path.exists() or not path.is_file():
                raise ValueError(f"LoRA file was not found: {lora_path}")
            adapter_name = f"lora_{index}"
            self.pipeline.load_lora_weights(str(path), adapter_name=adapter_name)
            adapter_names.append(adapter_name)

        if adapter_names:
            self.pipeline.set_adapters(adapter_names, adapter_weights=weights[:len(adapter_names)])

    def _load_embeddings(self, embedding_paths: list[str]) -> list[str]:
        if self.pipeline is None or not embedding_paths:
            return []

        tokens: list[str] = []
        for embedding_path in embedding_paths:
            path = Path(embedding_path)
            if not path.exists() or not path.is_file():
                raise ValueError(f"Embedding file was not found: {embedding_path}")
            token = path.stem.replace(" ", "_")
            self.pipeline.load_textual_inversion(str(path), token=token)
            tokens.append(token)

        self.loaded_embedding_tokens = [*self.loaded_embedding_tokens, *tokens]
        return tokens

    def generate(
        self,
        *,
        model_id: str | None,
        prompt: str,
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int = 28,
        guidance_scale: float = 7.0,
        sampling_method: str = "DPM++ 2M",
        clip_skip: int = 0,
        seed: int = -1,
        num_images: int = 1,
        lora_paths: list[str] | None = None,
        lora_weights: list[float] | None = None,
        positive_embedding_paths: list[str] | None = None,
        negative_embedding_paths: list[str] | None = None,
    ) -> list[Image.Image]:
        settings = load_settings()
        selected_model = model_id or settings.txt2img_model_id
        self._ensure_pipeline(selected_model, settings.huggingface_cache_root)

        if self.pipeline is None:
            raise RuntimeError("Text-to-image pipeline failed to load.")

        self._clear_runtime_adapters()
        self._apply_scheduler(sampling_method)

        positive_tokens = self._load_embeddings(positive_embedding_paths or [])
        negative_tokens = self._load_embeddings(negative_embedding_paths or [])
        self._load_loras(lora_paths or [], lora_weights)

        import torch

        actual_seed = seed if seed >= 0 else random.randint(0, 2**32 - 1)
        generator = torch.Generator(device="cuda").manual_seed(actual_seed)

        output = self.pipeline(
            prompt=_append_tokens(prompt, positive_tokens),
            negative_prompt=_append_tokens(negative_prompt, negative_tokens) or None,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
            num_images_per_prompt=num_images,
            clip_skip=clip_skip or None,
        )
        return output.images


txt2img_service = Txt2ImgService()
