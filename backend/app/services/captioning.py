from __future__ import annotations

import logging
import os
import re
from pathlib import Path

from PIL import Image

from ..caption_defaults import (
    DEFAULT_TRAINING_TAG_USER_PROMPT,
    normalize_training_caption,
)
from ..schemas import AutoCaptionRequest
from ..storage import load_settings
from .llama_cpp import LlamaCppCaptionServer, is_gguf_model_path, resolve_mmproj_path
from .model_catalog import resolve_model_reference

logger = logging.getLogger(__name__)


def _prepare_image(image_path: Path, target_size: int) -> Image.Image:
    image = Image.open(image_path).convert("RGBA")
    composite = Image.new("RGBA", image.size, "WHITE")
    composite.alpha_composite(image)
    rgb = composite.convert("RGB")

    width, height = rgb.size
    square_size = max(width, height, target_size)
    canvas = Image.new("RGB", (square_size, square_size), "WHITE")
    paste_x = (square_size - width) // 2
    paste_y = (square_size - height) // 2
    canvas.paste(rgb, (paste_x, paste_y))

    if canvas.size != (target_size, target_size):
        resample = Image.Resampling.LANCZOS if square_size < target_size else Image.Resampling.BICUBIC
        canvas = canvas.resize((target_size, target_size), resample=resample)
    return canvas


class QwenCaptionService:
    def __init__(self) -> None:
        self.processor = None
        self.model = None
        self.llama_server: LlamaCppCaptionServer | None = None
        self.loaded_model_id: str | None = None
        self.loaded_quantization: str | None = None
        self.loaded_use_cpu: bool | None = None

    def unload(self) -> None:
        if self.llama_server is not None:
            self.llama_server.stop()
            self.llama_server = None
        self.model = None
        self.processor = None
        self.loaded_model_id = None
        self.loaded_quantization = None
        self.loaded_use_cpu = None

        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _ensure_model(self, *, model_id: str, quantization: str, use_cpu: bool, use_sdpa: bool) -> None:
        resolved_model = resolve_model_reference(model_id)
        if (
            self.model is not None
            and self.processor is not None
            and self.loaded_model_id == resolved_model
            and self.loaded_quantization == quantization
            and self.loaded_use_cpu == use_cpu
        ):
            return

        settings = load_settings()
        os.environ.setdefault("HF_HOME", settings.huggingface_cache_root)
        os.environ.setdefault("TRANSFORMERS_CACHE", settings.huggingface_cache_root)
        os.environ.setdefault("TORCH_HOME", settings.torch_cache_root)

        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        if use_cpu and quantization != "none":
            raise ValueError("4bit/8bit caption quantization requires GPU mode. Disable CPU mode or choose full precision.")

        quant_config = None
        if quantization == "4bit":
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        elif quantization == "8bit":
            quant_config = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_enable_fp32_cpu_offload=True,
            )

        attn_impl = "sdpa" if use_sdpa else None
        local_only = Path(resolved_model).exists()

        load_kwargs: dict[str, object] = {
            "device_map": "cpu" if use_cpu else "auto",
            "trust_remote_code": True,
            "local_files_only": local_only,
        }
        if quant_config is not None:
            load_kwargs["quantization_config"] = quant_config
            load_kwargs["torch_dtype"] = torch.float16
        elif use_cpu:
            load_kwargs["torch_dtype"] = torch.float32
        else:
            load_kwargs["torch_dtype"] = torch.float16

        if attn_impl:
            load_kwargs["attn_implementation"] = attn_impl

        self.model = AutoModelForImageTextToText.from_pretrained(
            resolved_model,
            **load_kwargs,
        )
        self.model.eval()

        processor_local = Path(resolved_model).exists()
        self.processor = AutoProcessor.from_pretrained(
            resolved_model,
            trust_remote_code=True,
            local_files_only=processor_local,
        )
        self.loaded_model_id = resolved_model
        self.loaded_quantization = quantization
        self.loaded_use_cpu = use_cpu

    def _caption_paths_llama_cpp(self, image_paths: list[Path], request: AutoCaptionRequest, model_id: str) -> list[str]:
        model_path = Path(resolve_model_reference(model_id))
        if not model_path.exists():
            raise ValueError(f"GGUF caption model was not found: {model_path}")
        if request.quantization != "none":
            raise ValueError("GGUF caption models already contain their own quantization. Set quantization to 'none'.")

        mmproj_path = resolve_mmproj_path(model_path)
        if mmproj_path is None:
            raise ValueError(
                f"No matching mmproj*.gguf file was found next to {model_path.name}. "
                "Place the projector file in the same folder before running auto-caption."
            )

        self.llama_server = LlamaCppCaptionServer(model_path=model_path, mmproj_path=mmproj_path, request=request)
        self.llama_server.start()

        captions: list[str] = []
        for image_path in image_paths:
            prepared = _prepare_image(image_path, request.image_size)
            caption = self.llama_server.caption_image(prepared)
            if request.disable_think:
                caption = re.sub(r"<think>.*?</think>\s*", "", caption, flags=re.DOTALL).strip()
            captions.append(normalize_training_caption(caption))
        return captions

    def _build_prompt(self, system_prompt: str, user_prompt: str) -> str:
        if self.processor is None:
            raise RuntimeError("Caption processor is not available.")

        messages: list[dict[str, object]] = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": user_prompt.strip() or DEFAULT_TRAINING_TAG_USER_PROMPT},
                ],
            }
        )
        try:
            return self.processor.apply_chat_template(  # type: ignore[no-any-return]
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return self.processor.apply_chat_template(  # type: ignore[no-any-return]
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def caption_paths(self, image_paths: list[Path], request: AutoCaptionRequest, model_id: str) -> list[str]:
        if not image_paths:
            return []

        resolved_model = resolve_model_reference(model_id)
        if is_gguf_model_path(resolved_model):
            return self._caption_paths_llama_cpp(image_paths, request, model_id)

        self._ensure_model(
            model_id=model_id,
            quantization=request.quantization,
            use_cpu=request.use_cpu,
            use_sdpa=request.use_sdpa,
        )

        if self.model is None or self.processor is None:
            raise RuntimeError("Caption model failed to load.")

        import torch

        prompt_text = self._build_prompt(request.system_prompt, request.user_prompt)
        batch_size = max(1, request.batch_size)
        captions: list[str] = []

        for index in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[index : index + batch_size]
            images = [_prepare_image(path, request.image_size) for path in batch_paths]

            inputs = self.processor(
                images=images,
                text=[prompt_text] * len(images),
                padding=True,
                return_tensors="pt",
            )

            input_device = "cpu" if request.use_cpu else next(self.model.parameters()).device
            inputs = {key: value.to(input_device) for key, value in inputs.items()}

            generation_kwargs: dict[str, object] = {}
            if request.max_new_tokens > 0:
                generation_kwargs["max_new_tokens"] = request.max_new_tokens
            if request.temperature > 0:
                generation_kwargs["temperature"] = request.temperature
                generation_kwargs["do_sample"] = True
            if request.top_p > 0:
                generation_kwargs["top_p"] = request.top_p
                generation_kwargs["do_sample"] = True

            with torch.no_grad():
                outputs = self.model.generate(**inputs, **generation_kwargs)
                generated_tokens = outputs[:, inputs["input_ids"].shape[1] :]
                batch_captions = self.processor.batch_decode(
                    generated_tokens,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )

            if request.disable_think:
                batch_captions = [
                    re.sub(r"<think>.*?</think>\s*", "", caption, flags=re.DOTALL).strip()
                    for caption in batch_captions
                ]

            captions.extend(normalize_training_caption(caption) for caption in batch_captions)

        return captions


qwen_caption_service = QwenCaptionService()
