from __future__ import annotations

import contextlib
import gc
import hashlib
import json
import logging
import math
import os
import random
import re
import threading
import time
from pathlib import Path
from typing import Iterable

from PIL import Image

from ..schemas import QwenEditLoraConfig, ViewTemplate
from ..storage import load_settings
from .guidance import view_templates
from .model_catalog import resolve_model_reference

logger = logging.getLogger(__name__)

_GGUF_SUFFIX = ".gguf"
_SAFETENSORS_SUFFIX = ".safetensors"


def _is_single_file(path_str: str) -> bool:
    p = Path(path_str)
    return p.is_file() and p.suffix.lower() in {_GGUF_SUFFIX, _SAFETENSORS_SUFFIX}


def _has_scale_tensors(path_str: str) -> bool:
    """Return True if the safetensors file contains ``*_scale`` auxiliary tensors.

    Scaled FP8 files store per-tensor scale factors (``weight_scale``,
    ``input_scale``) alongside FP8 base weights.  ``from_single_file`` drops
    these because they don't map to model state_dict keys, producing corrupt
    weights.  We detect this by inspecting the safetensors header cheaply
    (no weight data is read).
    """
    import json
    import struct

    p = Path(path_str)
    if not p.is_file() or p.suffix.lower() != _SAFETENSORS_SUFFIX:
        return False
    try:
        with open(p, "rb") as f:
            header_size = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(min(header_size, 2 * 1024 * 1024)))
        return any(k.endswith("_scale") for k in header if k != "__metadata__")
    except Exception:
        return False


def _is_lightning_model(model_reference: str) -> bool:
    return "lightning" in Path(model_reference).name.lower()


def _is_lightning_lora(lora_reference: str | None) -> bool:
    if not lora_reference:
        return False
    name = Path(lora_reference).name.lower()
    if "lightning" not in name:
        return False
    return "qwen-image-edit" in name or "qwen_image_edit" in name


def _lightning_step_count(reference: str | None) -> int | None:
    if not reference:
        return None
    match = re.search(r"(\d+)\s*steps", Path(reference).name.lower())
    if not match:
        return None
    return int(match.group(1))


def _is_fused_scaled_fp8_lightning_model(model_reference: str) -> bool:
    path = Path(model_reference)
    name = path.name.lower()
    if path.suffix.lower() != _SAFETENSORS_SUFFIX:
        return False
    if "lightning" not in name or "fp8" not in name:
        return False
    return "scaled" in name or _has_scale_tensors(model_reference)


def _is_multi_angles_lora(lora_reference: str | None) -> bool:
    if not lora_reference:
        return False
    normalized = Path(lora_reference).name.lower()
    return "multiple-angles" in normalized or "multi-angle" in normalized


def _normalize_qwen_edit_loras(
    qwen_edit_loras: list[QwenEditLoraConfig] | None,
    legacy_lora_path: str | None,
    legacy_lora_scale: float,
) -> list[QwenEditLoraConfig]:
    normalized: list[QwenEditLoraConfig] = []
    seen_paths: set[str] = set()

    if qwen_edit_loras:
        for config in qwen_edit_loras:
            path = config.path.strip()
            if not path or path in seen_paths:
                continue
            normalized.append(QwenEditLoraConfig(path=path, scale=config.scale))
            seen_paths.add(path)
        return normalized
    if legacy_lora_path:
        return [QwenEditLoraConfig(path=legacy_lora_path, scale=legacy_lora_scale)]
    return []


def _selected_lora_paths(qwen_edit_loras: list[QwenEditLoraConfig] | str | None) -> list[str]:
    if not qwen_edit_loras:
        return []
    if isinstance(qwen_edit_loras, str):
        return [qwen_edit_loras] if qwen_edit_loras.strip() else []
    return [cfg.path for cfg in qwen_edit_loras if cfg.path.strip()]

def _has_multi_angles_lora_selection(qwen_edit_loras: list[QwenEditLoraConfig] | str | None) -> bool:
    return any(_is_multi_angles_lora(path) for path in _selected_lora_paths(qwen_edit_loras))


def _uses_lightning_runtime(model_reference: str, qwen_edit_loras: list[QwenEditLoraConfig] | None) -> bool:
    return _is_lightning_model(model_reference) or any(
        _is_lightning_lora(path) for path in _selected_lora_paths(qwen_edit_loras)
    )


def _lightning_step_count_from_loras(qwen_edit_loras: list[QwenEditLoraConfig] | None) -> int | None:
    for path in _selected_lora_paths(qwen_edit_loras):
        steps = _lightning_step_count(path)
        if steps is not None:
            return steps
    return None


_AZIMUTH_BY_TEMPLATE_ID: dict[str, str] = {
    "front_full_body": "front view",
    "left_side_full_body": "left side view",
    "right_side_full_body": "right side view",
    "back_full_body": "back view",
    "front_three_quarter": "front-left quarter view",
    "back_three_quarter": "back-right quarter view",
    "front_upper_body": "front view",
    "three_quarter_upper_body": "front-left quarter view",
    "dynamic_full_body": "front-left quarter view",
    "sitting_full_body": "front view",
    "walking_full_body": "front-left quarter view",
    "action_pose": "front-left quarter view",
    "looking_back": "back-left quarter view",
    "leaning_pose": "front-left quarter view",
    "front_face_close_up": "front view",
    "three_quarter_face": "front-left quarter view",
    "profile_face": "left side view",
    "back_upper_body": "back view",
    "smile_upper_body": "front view",
    "serious_upper_body": "front view",
    "surprised_upper_body": "front view",
    "outfit_detail_front": "front view",
    "hair_accessory_detail": "front view",
    "hand_close_up": "front view",
}

_ELEVATION_BY_TEMPLATE_ID: dict[str, str] = {
    "action_pose": "eye-level shot",
    "hair_accessory_detail": "elevated shot",
}

_DISTANCE_BY_TEMPLATE_ID: dict[str, str] = {
    "front_full_body": "wide shot",
    "left_side_full_body": "wide shot",
    "right_side_full_body": "wide shot",
    "back_full_body": "wide shot",
    "front_three_quarter": "wide shot",
    "back_three_quarter": "wide shot",
    "front_upper_body": "medium shot",
    "three_quarter_upper_body": "medium shot",
    "dynamic_full_body": "wide shot",
    "sitting_full_body": "wide shot",
    "walking_full_body": "wide shot",
    "action_pose": "wide shot",
    "looking_back": "wide shot",
    "leaning_pose": "wide shot",
    "front_face_close_up": "close-up",
    "three_quarter_face": "close-up",
    "profile_face": "close-up",
    "back_upper_body": "medium shot",
    "smile_upper_body": "medium shot",
    "serious_upper_body": "medium shot",
    "surprised_upper_body": "medium shot",
    "outfit_detail_front": "close-up",
    "hair_accessory_detail": "close-up",
    "hand_close_up": "close-up",
}

_ANGLE_SENSITIVE_TEMPLATE_IDS = {
    "left_side_full_body",
    "right_side_full_body",
    "back_full_body",
    "front_three_quarter",
    "back_three_quarter",
    "three_quarter_upper_body",
    "walking_full_body",
    "action_pose",
    "looking_back",
    "leaning_pose",
    "three_quarter_face",
    "profile_face",
    "back_upper_body",
}

_RUNTIME_HINT_BY_TEMPLATE_ID: dict[str, str] = {
    "left_side_full_body": "Strictly rotate the whole body into a left side view. Do not keep a front-facing torso.",
    "right_side_full_body": "Strictly rotate the whole body into a right side view. Do not keep a front-facing torso.",
    "back_full_body": "Turn the character fully away from the viewer so the back of the head and the back of the outfit are visible. Do not keep the full face visible.",
    "front_three_quarter": "Rotate the torso and face into a clear front-left three-quarter view instead of a straight-on pose.",
    "back_three_quarter": "Rotate the body into a clear back-right three-quarter view with the character mostly facing away.",
    "dynamic_full_body": "Change the limb arrangement into a clearly different dynamic pose instead of a near-static standing copy.",
    "walking_full_body": "Create a visible mid-stride walk cycle with one foot forward and natural arm swing instead of a neutral standing pose.",
    "action_pose": "Create a visibly different athletic or combat-ready pose with strong limb repositioning instead of a neutral standing pose.",
    "looking_back": "Keep the body mostly facing away and only turn the head back over the shoulder toward the viewer.",
    "leaning_pose": "Create a visible body tilt and weight shift instead of a neutral upright standing pose.",
    "three_quarter_face": "Turn the head into a clear three-quarter portrait angle instead of a straight-on face.",
    "profile_face": "Turn the head into a strict side profile so the nose bridge, jawline, and ear read clearly.",
    "back_upper_body": "Show the back of the head and upper body instead of a front-facing portrait.",
}

_DEFAULT_RUNTIME_EDIT_HINT = (
    "Treat this as an edit instruction. If the reference pose, camera angle, or framing conflicts with the requested template, "
    "change the pose and camera instead of copying the original composition."
)


def _camera_prompt_for_template(template: ViewTemplate) -> str:
    azimuth = _AZIMUTH_BY_TEMPLATE_ID.get(template.id, "front view")
    elevation = _ELEVATION_BY_TEMPLATE_ID.get(template.id, "eye-level shot")
    distance = _DISTANCE_BY_TEMPLATE_ID.get(template.id, "medium shot")
    return f"{azimuth} {elevation} {distance}"


def _resolve_batch_seed(seed: int) -> int:
    if seed >= 0:
        return seed
    return random.randint(0, 2**32 - 1)


def _template_seed(batch_seed: int, template_id: str) -> int:
    digest = hashlib.sha256(f"{batch_seed}:{template_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def _fp8_layerwise_casting_available(torch_module: object) -> bool:
    """Return True only if diffusers exposes layerwise casting and CUDA is up."""
    torch = torch_module
    try:
        from diffusers.hooks import apply_layerwise_casting  # noqa: F401
    except (ImportError, AttributeError):
        logger.debug("FP8 layerwise casting: diffusers hook not available")
        return False
    if not torch.cuda.is_available():
        return False
    return True


class QwenImageEditService:
    """
    Qwen/Qwen-Image-Edit-2511 pipeline.

    Supports three loading modes:
    1. Standard diffusers directory  → from_pretrained directly
    2. FP8 single .safetensors file  → scaled-FP8 streaming load or from_single_file
    3. GGUF single .gguf file        → QwenImageTransformer2DModel.from_single_file + GGUFQuantizationConfig

    In all cases uses enable_model_cpu_offload() to stay within 24 GB VRAM.
    """

    def __init__(self) -> None:
        self.pipeline = None
        self.loaded_model_id: str | None = None
        self._generation_lock = threading.RLock()
        self._base_scheduler_cls: type | None = None
        self._base_scheduler_config: dict | None = None

    @staticmethod
    def _close_images(images: Iterable[Image.Image]) -> None:
        for image in images:
            close = getattr(image, "close", None)
            if callable(close):
                with contextlib.suppress(Exception):
                    close()

    @staticmethod
    def _release_runtime_memory(torch_module: object | None = None) -> None:
        gc.collect()

        torch = torch_module
        if torch is None:
            try:
                import torch as imported_torch
            except Exception:
                return
            torch = imported_torch

        cuda = getattr(torch, "cuda", None)
        if cuda is None:
            return

        is_available = getattr(cuda, "is_available", None)
        try:
            if callable(is_available) and not is_available():
                return
        except Exception:
            return

        for attr in ("empty_cache", "ipc_collect"):
            func = getattr(cuda, attr, None)
            if callable(func):
                with contextlib.suppress(Exception):
                    func()

    def _unload_pipeline(self) -> None:
        if self.pipeline is None:
            self.loaded_model_id = None
            self._base_scheduler_cls = None
            self._base_scheduler_config = None
            return

        logger.info("Unloading Qwen Edit pipeline: %s", self.loaded_model_id or "<unknown>")
        pipeline = self.pipeline
        self.pipeline = None
        self.loaded_model_id = None
        self._base_scheduler_cls = None
        self._base_scheduler_config = None

        unload_lora = getattr(pipeline, "unload_lora_weights", None)
        if callable(unload_lora):
            with contextlib.suppress(Exception):
                unload_lora()

        free_hooks = getattr(pipeline, "maybe_free_model_hooks", None)
        if callable(free_hooks):
            with contextlib.suppress(Exception):
                free_hooks()

        del pipeline
        self._release_runtime_memory()

    def _clear_runtime_adapters(self) -> None:
        if self.pipeline is None:
            return
        try:
            self.pipeline.unload_lora_weights()
        except Exception:
            logger.warning("Failed to unload Qwen Edit runtime LoRA adapters cleanly.", exc_info=True)

    def _prepare_runtime_lora_for_fp8_layerwise_casting(self) -> None:
        """Keep runtime LoRA weights in BF16 when the base transformer uses FP8 storage.

        Diffusers' layerwise casting is designed to skip PEFT layers, but when a LoRA
        is attached *after* layerwise casting is already active, PEFT initializes the
        adapter linears to the base layer's storage dtype. For FP8 models, this makes
        LoRA run through `F.linear(..., weight=float8)` and can fail on CUDA with:

            RuntimeError: "addmm_cuda" not implemented for 'Float8_e4m3fn'

        We repair that runtime state by recasting adapter layers to BF16 and
        re-registering the PEFT input-autocast compatibility hook from diffusers.
        """
        if self.pipeline is None:
            return

        try:
            import torch
            from diffusers.hooks.layerwise_casting import _disable_peft_input_autocast
        except Exception:
            return

        transformer = getattr(self.pipeline, "transformer", None)
        if transformer is None:
            return

        patched_layers = 0
        for module in transformer.modules():
            lora_a = getattr(module, "lora_A", None)
            lora_b = getattr(module, "lora_B", None)

            if hasattr(lora_a, "values"):
                for adapter in lora_a.values():
                    adapter.to(dtype=torch.bfloat16)
                    patched_layers += 1
            if hasattr(lora_b, "values"):
                for adapter in lora_b.values():
                    adapter.to(dtype=torch.bfloat16)
                    patched_layers += 1

        if patched_layers > 0:
            with contextlib.suppress(Exception):
                _disable_peft_input_autocast(transformer)
            logger.info(
                "Prepared runtime LoRA for FP8 layerwise casting: recast %d adapter sublayers to BF16",
                patched_layers,
            )

    def _load_qwen_edit_lora(self, lora_path: str, adapter_name: str) -> str:
        resolved_lora = resolve_model_reference(lora_path)
        path = Path(resolved_lora)

        if path.exists():
            if path.is_dir():
                self.pipeline.load_lora_weights(str(path), adapter_name=adapter_name)
            else:
                self.pipeline.load_lora_weights(str(path.parent), weight_name=path.name, adapter_name=adapter_name)
        else:
            self.pipeline.load_lora_weights(resolved_lora, adapter_name=adapter_name)

        return resolved_lora

    def _apply_qwen_edit_lora(self, lora_path: str | None, scale: float) -> None:
        if self.pipeline is None or not lora_path or scale <= 0:
            return

        adapter_name = "qwen_edit_runtime_lora"
        resolved_lora = self._load_qwen_edit_lora(lora_path, adapter_name)
        self.pipeline.set_adapters([adapter_name], adapter_weights=[scale])
        self._prepare_runtime_lora_for_fp8_layerwise_casting()
        logger.info("Applied Qwen Edit LoRA: path=%s scale=%.2f", resolved_lora, scale)

    def _apply_qwen_edit_loras(self, qwen_edit_loras: list[QwenEditLoraConfig]) -> None:
        if self.pipeline is None:
            return

        adapter_names: list[str] = []
        adapter_weights: list[float] = []
        applied: list[dict[str, object]] = []

        for index, config in enumerate(qwen_edit_loras):
            if not config.path or config.scale <= 0:
                continue
            adapter_name = f"qwen_edit_runtime_lora_{index}"
            resolved_lora = self._load_qwen_edit_lora(config.path, adapter_name)
            adapter_names.append(adapter_name)
            adapter_weights.append(config.scale)
            applied.append({"path": resolved_lora, "scale": config.scale})

        if not adapter_names:
            return

        self.pipeline.set_adapters(adapter_names, adapter_weights=adapter_weights)
        self._prepare_runtime_lora_for_fp8_layerwise_casting()
        logger.info("Applied Qwen Edit LoRAs: %s", json.dumps(applied, ensure_ascii=False))

    def _build_prompt(self, template: ViewTemplate, qwen_edit_loras: list[QwenEditLoraConfig] | str | None = None) -> str:
        camera_prompt = _camera_prompt_for_template(template)
        runtime_hint = _RUNTIME_HINT_BY_TEMPLATE_ID.get(template.id, _DEFAULT_RUNTIME_EDIT_HINT)
        prompt_body = f"{camera_prompt}, {runtime_hint} {template.prompt}"
        if _has_multi_angles_lora_selection(qwen_edit_loras):
            return f"<sks> {prompt_body}"
        return prompt_body

    def _build_lightning_scheduler(self) -> object:
        from diffusers import FlowMatchEulerDiscreteScheduler

        # LightX2V publishes these scheduler settings for Qwen Image Lightning
        # distilled checkpoints and edit variants.
        scheduler_config = {
            "base_image_seq_len": 256,
            "base_shift": math.log(3),
            "invert_sigmas": False,
            "max_image_seq_len": 8192,
            "max_shift": math.log(3),
            "num_train_timesteps": 1000,
            "shift": 1.0,
            "shift_terminal": None,
            "stochastic_sampling": False,
            "time_shift_type": "exponential",
            "use_beta_sigmas": False,
            "use_dynamic_shifting": True,
            "use_exponential_sigmas": False,
            "use_karras_sigmas": False,
        }
        return FlowMatchEulerDiscreteScheduler.from_config(scheduler_config)

    def _capture_base_scheduler(self) -> None:
        if self.pipeline is None:
            self._base_scheduler_cls = None
            self._base_scheduler_config = None
            return
        scheduler = getattr(self.pipeline, "scheduler", None)
        if scheduler is None or not hasattr(scheduler, "config"):
            self._base_scheduler_cls = None
            self._base_scheduler_config = None
            return
        self._base_scheduler_cls = scheduler.__class__
        self._base_scheduler_config = dict(scheduler.config)

    def _restore_base_scheduler(self) -> None:
        if self.pipeline is None or self._base_scheduler_cls is None or self._base_scheduler_config is None:
            return
        self.pipeline.scheduler = self._base_scheduler_cls.from_config(self._base_scheduler_config)

    def _configure_runtime_scheduler(self, use_lightning: bool) -> None:
        if self.pipeline is None:
            return
        if use_lightning:
            self.pipeline.scheduler = self._build_lightning_scheduler()
            logger.info("Using Qwen Edit Lightning scheduler for current run")
            return
        self._restore_base_scheduler()
        logger.info("Using Qwen Edit base scheduler for current run")

    @staticmethod
    def _iter_dequantized_scaled_fp8_tensors(file_path: str):
        """Yield BF16 tensors from a scaled-FP8 safetensors checkpoint.

        This keeps peak RAM lower than building a full dequantized state dict up
        front, which is important for the 20B Qwen Edit transformer on Windows.
        """
        import torch
        from safetensors import safe_open

        with safe_open(file_path, framework="pt", device="cpu") as raw:
            keys = list(raw.keys())
            key_set = set(keys)

            for key in keys:
                if key in {"__metadata__", "__index_timestep_zero__"}:
                    continue
                if key.endswith("_scale"):
                    continue

                tensor = raw.get_tensor(key)
                scale_key = f"{key}_scale"
                if tensor.dtype == torch.float8_e4m3fn and scale_key in key_set:
                    tensor = tensor.to(torch.bfloat16) * raw.get_tensor(scale_key).to(torch.bfloat16)
                else:
                    tensor = tensor.to(torch.bfloat16)
                yield key, tensor

    @staticmethod
    def _dequantize_scaled_fp8(file_path: str) -> dict:
        """Load a scaled-FP8 safetensors file and return a clean BF16 state dict.

        Scaled-FP8 checkpoints store each quantized weight alongside a
        ``weight_scale`` tensor.  The correct dequantisation is::

            weight_bf16 = weight_fp8.to(bfloat16) * weight_scale

        ``input_scale`` tensors (activation quantisation metadata) and the
        synthetic ``__index_timestep_zero__`` key are discarded.
        """
        logger.info("Dequantizing scaled FP8 checkpoint: %s", file_path)
        return {key: tensor for key, tensor in QwenImageEditService._iter_dequantized_scaled_fp8_tensors(file_path)}

    def _load_scaled_fp8_transformer(self, file_path: str, base_model_id: str, cache_dir: str) -> object:
        """Stream a scaled-FP8 transformer into an empty model to avoid RAM spikes."""
        import torch
        from accelerate import init_empty_weights
        from accelerate.utils import set_module_tensor_to_device
        from diffusers import QwenImageTransformer2DModel

        logger.info("Loading scaled FP8 transformer with streaming dequantization: %s", file_path)
        with init_empty_weights():
            transformer = QwenImageTransformer2DModel.from_config(
                base_model_id,
                subfolder="transformer",
                cache_dir=cache_dir,
            )

        expected_keys = set(transformer.state_dict().keys())
        loaded_keys: set[str] = set()
        unexpected: list[str] = []

        for key, tensor in self._iter_dequantized_scaled_fp8_tensors(file_path):
            if key not in expected_keys:
                unexpected.append(key)
                continue
            set_module_tensor_to_device(
                transformer,
                key,
                device="cpu",
                value=tensor,
                dtype=torch.bfloat16,
                clear_cache=False,
            )
            loaded_keys.add(key)

        missing = sorted(expected_keys - loaded_keys)
        if missing:
            logger.warning("Scaled FP8 load — missing keys: %s", missing[:5])
        if unexpected:
            logger.debug("Scaled FP8 load — unexpected keys (ignored): %d", len(unexpected))

        logger.info("Loaded scaled FP8 transformer via streaming dequantization (%d params)", len(loaded_keys))
        return transformer

    def _load_transformer_from_single_file(self, file_path: str, base_model_id: str, cache_dir: str) -> object:
        """Load transformer weights from a single FP8/GGUF file.

        Supports three sub-formats:
        - Scaled FP8: stream dequantize weight*scale → BF16 into an empty model
        - Plain FP8: from_single_file with torch_dtype=bfloat16
        - GGUF: from_single_file with GGUFQuantizationConfig
        """
        import torch
        from diffusers import QwenImageTransformer2DModel

        suffix = Path(file_path).suffix.lower()
        is_fp8 = suffix == _SAFETENSORS_SUFFIX and "fp8" in Path(file_path).name.lower()
        scaled = is_fp8 and _has_scale_tensors(file_path)

        if scaled:
            transformer = self._load_scaled_fp8_transformer(file_path, base_model_id, cache_dir)
        else:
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
            transformer = QwenImageTransformer2DModel.from_single_file(file_path, **load_kwargs)

        # FP8 models: enable layerwise casting (store FP8, compute BF16) to
        # halve transformer VRAM from ~16 GB to ~8 GB.
        if is_fp8 and _fp8_layerwise_casting_available(torch):
            transformer.enable_layerwise_casting(
                storage_dtype=torch.float8_e4m3fn,
                compute_dtype=torch.bfloat16,
            )
            logger.info("Enabled FP8 layerwise casting for transformer")

        return transformer

    def _ensure_pipeline(self, model_id: str, cache_dir: str) -> None:
        resolved_model = resolve_model_reference(model_id)
        if _is_fused_scaled_fp8_lightning_model(resolved_model):
            logger.error(
                "Rejected unsupported native Diffusers model path: %s",
                resolved_model,
            )
            raise ValueError(
                "当前原生 Diffusers 后端不支持直接加载 fused scaled FP8 Lightning 单文件 Qwen Edit 模型。"
                "请改用基础模型 Qwen/Qwen-Image-Edit-2511 + Lightning LoRA，或改用 LightX2V 运行该模型。"
            )
        if self.pipeline is not None and self.loaded_model_id == resolved_model:
            return
        if self.pipeline is not None and self.loaded_model_id != resolved_model:
            logger.info("Switching Qwen Edit model: %s -> %s", self.loaded_model_id, resolved_model)
            self._unload_pipeline()

        os.environ.setdefault("HF_HOME", cache_dir)
        os.environ.setdefault("TRANSFORMERS_CACHE", cache_dir)
        os.environ.setdefault("TORCH_HOME", load_settings().torch_cache_root)

        import torch
        from diffusers import QwenImageEditPlusPipeline

        settings = load_settings()
        base_model_id = resolve_model_reference(settings.qwen_image_model_id)
        if _is_single_file(base_model_id):
            base_model_id = "Qwen/Qwen-Image-Edit-2511"
        try:
            if _is_single_file(resolved_model):
                # FP8 / GGUF single file: load transformer separately, rest from base model.
                # Use ignore_patterns to skip downloading the huge BF16 transformer weights
                # from the base repo – we already have our own transformer loaded.
                transformer = self._load_transformer_from_single_file(resolved_model, base_model_id, cache_dir)
                load_kwargs: dict[str, object] = {
                    "transformer": transformer,
                    "torch_dtype": torch.bfloat16,
                    "cache_dir": cache_dir,
                    "local_files_only": Path(base_model_id).exists(),
                }
                if not Path(base_model_id).exists():
                    # Downloading from HF hub: skip the base transformer shards (~16 GB)
                    load_kwargs["ignore_patterns"] = ["transformer/*"]
                self.pipeline = QwenImageEditPlusPipeline.from_pretrained(
                    base_model_id,
                    **load_kwargs,
                )
            else:
                # Standard diffusers directory or HF model ID
                load_kwargs = {
                    "torch_dtype": torch.bfloat16,
                    "cache_dir": cache_dir,
                    "local_files_only": Path(resolved_model).exists(),
                }
                self.pipeline = QwenImageEditPlusPipeline.from_pretrained(resolved_model, **load_kwargs)

            self.pipeline.enable_model_cpu_offload()
            self.pipeline.set_progress_bar_config(disable=None)
            self.loaded_model_id = resolved_model
            self._capture_base_scheduler()
            logger.info("Qwen Edit pipeline ready: model=%s", resolved_model)
        except Exception:
            logger.exception(
                "Failed to load Qwen Edit pipeline: model=%s base=%s cache_dir=%s",
                resolved_model,
                base_model_id,
                cache_dir,
            )
            self._unload_pipeline()
            raise

    def generate_views(
        self,
        reference_paths: Iterable[Path],
        output_dir: Path,
        *,
        model_id: str | None = None,
        qwen_edit_loras: list[QwenEditLoraConfig] | None = None,
        qwen_edit_lora_path: str | None = None,
        qwen_edit_lora_scale: float = 0.9,
        true_cfg_scale: float = 3.5,
        num_inference_steps: int = 28,
        guidance_scale: float = 1.0,
        seed: int = -1,
        negative_prompt: str = " ",
        template_ids: list[str] | None = None,
    ) -> list[Path]:
        with self._generation_lock:
            settings = load_settings()
            selected_model = model_id or settings.qwen_image_model_id
            self._ensure_pipeline(selected_model, settings.huggingface_cache_root)

            if self.pipeline is None:
                raise RuntimeError("Qwen image pipeline failed to load.")

            selected_loras = _normalize_qwen_edit_loras(qwen_edit_loras, qwen_edit_lora_path, qwen_edit_lora_scale)
            self._clear_runtime_adapters()
            if len(selected_loras) > 1:
                self._apply_qwen_edit_loras(selected_loras)
            elif selected_loras:
                self._apply_qwen_edit_lora(selected_loras[0].path, selected_loras[0].scale)

            is_lightning = _uses_lightning_runtime(selected_model, selected_loras)
            self._configure_runtime_scheduler(is_lightning)

            has_multi_angles_lora = _has_multi_angles_lora_selection(selected_loras)
            if has_multi_angles_lora and is_lightning:
                logger.info(
                    "Qwen Edit Multiple Angles LoRA is being used together with a Lightning runtime. "
                    "The prompt will be converted to the official <sks> [azimuth] [elevation] [distance] format."
                )

            recommended_steps = _lightning_step_count_from_loras(selected_loras) or _lightning_step_count(selected_model)
            if is_lightning and recommended_steps and num_inference_steps != recommended_steps:
                logger.info(
                    "Lightning runtime detected: overriding num_inference_steps %d -> %d",
                    num_inference_steps,
                    recommended_steps,
                )
                num_inference_steps = recommended_steps

            # Lightning distilled models must not use true CFG (doubles forward passes
            # per step for no benefit – the model was distilled without CFG).
            if is_lightning and true_cfg_scale > 1.0:
                logger.info(
                    "Lightning model detected: overriding true_cfg_scale %.1f → 1.0 "
                    "(CFG is unnecessary for distilled models)",
                    true_cfg_scale,
                )
                true_cfg_scale = 1.0
            if is_lightning and guidance_scale != 1.0:
                logger.info(
                    "Lightning runtime detected: overriding guidance_scale %.1f -> 1.0",
                    guidance_scale,
                )
                guidance_scale = 1.0

            reference_path_list = [Path(path) for path in reference_paths]
            refs = [Image.open(path).convert("RGB") for path in reference_path_list]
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

            if not templates:
                raise ValueError("No matching view templates were selected for generation.")

            batch_seed = _resolve_batch_seed(seed)
            angle_sensitive_templates = [template.id for template in templates if template.id in _ANGLE_SENSITIVE_TEMPLATE_IDS]
            if angle_sensitive_templates and not has_multi_angles_lora:
                logger.warning(
                    "Angle-sensitive Qwen Edit templates are running without Multiple-Angles LoRA: templates=%s. "
                    "On Lightning this often keeps outputs close to the reference composition.",
                    ",".join(angle_sensitive_templates),
                )

            lora_entries = [
                {
                    "path": config.path,
                    "resolved_path": resolve_model_reference(config.path),
                    "scale": config.scale,
                    "is_lightning": _is_lightning_lora(config.path),
                    "is_multi_angles": _is_multi_angles_lora(config.path),
                }
                for config in selected_loras
            ]
            lora_summary = json.dumps(lora_entries, ensure_ascii=False) if lora_entries else "<none>"
            estimated_passes = len(templates) * num_inference_steps * (2 if true_cfg_scale > 1.0 else 1)
            logger.info(
                "Starting Qwen Edit generation: model=%s refs=%d templates=%d steps=%d guidance=%.2f true_cfg=%.2f loras=%s output_dir=%s",
                selected_model,
                len(refs),
                len(templates),
                num_inference_steps,
                guidance_scale,
                true_cfg_scale,
                lora_summary,
                output_dir,
            )
            logger.info(
                "Qwen Edit batch config: %s",
                json.dumps(
                    {
                        "model": selected_model,
                        "resolved_model": resolve_model_reference(selected_model),
                        "loras": lora_entries,
                        "is_lightning": is_lightning,
                        "has_multi_angles_lora": has_multi_angles_lora,
                        "reference_images": [str(path) for path in reference_path_list],
                        "template_ids": [template.id for template in templates],
                        "num_inference_steps": num_inference_steps,
                        "guidance_scale": guidance_scale,
                        "true_cfg_scale": true_cfg_scale,
                        "requested_seed": seed,
                        "batch_seed": batch_seed,
                        "negative_prompt": negative_prompt,
                        "output_dir": str(output_dir),
                    },
                    ensure_ascii=False,
                ),
            )
            if len(refs) > 3 or len(templates) > 8 or estimated_passes > 450:
                logger.warning(
                    "High-cost Qwen Edit request detected: refs=%d templates=%d estimated_passes=%d",
                    len(refs),
                    len(templates),
                    estimated_passes,
                )

            import torch

            batch_started_at = time.perf_counter()
            try:
                for index, template in enumerate(templates, start=1):
                    template_started_at = time.perf_counter()
                    output = None
                    image = None
                    prompt_text = self._build_prompt(template, selected_loras)
                    template_seed = _template_seed(batch_seed, template.id)
                    logger.info("Generating Qwen Edit template %d/%d: %s", index, len(templates), template.id)
                    logger.info(
                        "Qwen Edit template request: %s",
                        json.dumps(
                            {
                                "template_id": template.id,
                                "camera_prompt": _camera_prompt_for_template(template),
                                "batch_seed": batch_seed,
                                "seed": template_seed,
                                "prompt": prompt_text,
                                "negative_prompt": negative_prompt,
                                "num_inference_steps": num_inference_steps,
                                "guidance_scale": guidance_scale,
                                "true_cfg_scale": true_cfg_scale,
                                "qwen_edit_loras": lora_entries,
                            },
                            ensure_ascii=False,
                        ),
                    )
                    try:
                        output = self.pipeline(
                            image=refs if len(refs) > 1 else refs[0],
                            prompt=prompt_text,
                            negative_prompt=negative_prompt,
                            generator=torch.manual_seed(template_seed),
                            true_cfg_scale=true_cfg_scale,
                            num_inference_steps=num_inference_steps,
                            guidance_scale=guidance_scale,
                            num_images_per_prompt=1,
                        )
                        image = output.images[0]
                        path = output_dir / f"{index:02d}_{template.id}.png"
                        image.save(path)
                        saved.append(path)
                        logger.info(
                            "Saved Qwen Edit template %s to %s in %.2fs",
                            template.id,
                            path,
                            time.perf_counter() - template_started_at,
                        )
                    except Exception:
                        logger.exception(
                            "Qwen Edit generation failed for template=%s model=%s output_dir=%s seed=%d",
                            template.id,
                            selected_model,
                            output_dir,
                            template_seed,
                        )
                        raise
                    finally:
                        if output is not None:
                            del output
                        self._release_runtime_memory(torch)

                logger.info(
                    "Finished Qwen Edit generation: saved=%d elapsed=%.2fs output_dir=%s",
                    len(saved),
                    time.perf_counter() - batch_started_at,
                    output_dir,
                )
                return saved
            except Exception:
                logger.exception(
                    "Qwen Edit batch generation failed: model=%s refs=%d templates=%d output_dir=%s",
                    selected_model,
                    len(refs),
                    len(templates),
                    output_dir,
                )
                raise
            finally:
                self._close_images(refs)
                self._release_runtime_memory(torch)


qwen_image_edit_service = QwenImageEditService()
