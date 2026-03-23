"""Tests for qwen_image_edit.py – pipeline logic, parameter handling, and
model loading decisions.

All tests mock the diffusers / torch layer so they run on CPU-only CI.
"""

from __future__ import annotations

import logging
import types
from pathlib import Path
from unittest.mock import MagicMock, patch, call

import pytest


# ---------------------------------------------------------------------------
# Helpers to import the module under test with controlled mocks
# ---------------------------------------------------------------------------

def _import_module():
    """Import qwen_image_edit with mocked heavy deps already in sys.modules."""
    from backend.app.services import qwen_image_edit as mod
    return mod


# ---------------------------------------------------------------------------
# _is_lightning_model
# ---------------------------------------------------------------------------

class TestIsLightningModel:
    def test_lightning_in_filename(self):
        mod = _import_module()
        assert mod._is_lightning_model(
            r"D:\models\qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_8steps_v1.0.safetensors"
        ) is True

    def test_plain_fp8_not_lightning(self):
        mod = _import_module()
        assert mod._is_lightning_model(
            r"D:\models\Qwen-Image-Edit-2511-FP8.safetensors"
        ) is False

    def test_hf_id_not_lightning(self):
        mod = _import_module()
        assert mod._is_lightning_model("Qwen/Qwen-Image-Edit-2511") is False

    def test_lightning_case_insensitive(self):
        mod = _import_module()
        assert mod._is_lightning_model("some_LIGHTNING_model.safetensors") is True


class TestIsFusedScaledFp8LightningModel:
    def test_detects_scaled_lightning_fp8_filename(self):
        mod = _import_module()
        assert mod._is_fused_scaled_fp8_lightning_model(
            r"D:\models\qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_8steps_v1.0.safetensors"
        ) is True

    def test_non_lightning_fp8_file_is_not_flagged(self):
        mod = _import_module()
        assert mod._is_fused_scaled_fp8_lightning_model(
            r"D:\models\Qwen-Image-Edit-2511-FP8.safetensors"
        ) is False

    def test_official_scaled_fp8_base_is_not_flagged(self):
        mod = _import_module()
        assert mod._is_fused_scaled_fp8_lightning_model(
            r"D:\models\qwen_image_edit_2511_fp8_e4m3fn_scaled.safetensors"
        ) is False


class TestIsLightningLora:
    def test_detects_official_lightning_lora(self):
        mod = _import_module()
        assert mod._is_lightning_lora(
            r"D:\models\Qwen-Image-Edit-2511-Lightning-8steps-V1.0-fp32.safetensors"
        ) is True

    def test_non_lightning_lora_returns_false(self):
        mod = _import_module()
        assert mod._is_lightning_lora(
            r"D:\models\qwen-image-edit-2511-multiple-angles-lora.safetensors"
        ) is False


# ---------------------------------------------------------------------------
# _is_multi_angles_lora
# ---------------------------------------------------------------------------

class TestIsMultiAnglesLora:
    def test_none_returns_false(self):
        mod = _import_module()
        assert mod._is_multi_angles_lora(None) is False

    def test_empty_returns_false(self):
        mod = _import_module()
        assert mod._is_multi_angles_lora("") is False

    def test_multiple_angles_detected(self):
        mod = _import_module()
        assert mod._is_multi_angles_lora(
            r"D:\models\Qwen-Image-Edit-2511-Multiple-Angles-LoRA.safetensors"
        ) is True

    def test_multi_angle_detected(self):
        mod = _import_module()
        assert mod._is_multi_angles_lora("multi-angle-lora.safetensors") is True

    def test_unrelated_lora(self):
        mod = _import_module()
        assert mod._is_multi_angles_lora("style-lora-v2.safetensors") is False


# ---------------------------------------------------------------------------
# Lightning model: true_cfg_scale override
# ---------------------------------------------------------------------------

class TestLightningCfgOverride:
    """Verify that generate_views forces true_cfg_scale=1.0 for Lightning."""

    def test_lightning_overrides_cfg(self, tmp_path):
        mod = _import_module()
        service = mod.QwenImageEditService()

        # Create a fake reference image
        from PIL import Image
        ref = tmp_path / "ref.png"
        Image.new("RGB", (64, 64), "red").save(ref)

        output_dir = tmp_path / "output"

        # Mock the pipeline
        mock_pipeline = MagicMock()
        mock_image = MagicMock()
        mock_pipeline.return_value.images = [mock_image]
        service.pipeline = mock_pipeline
        service.loaded_model_id = "already_loaded"

        # Patch _ensure_pipeline to be a no-op (pipeline already set)
        # Patch _is_lightning_model to return True for our model
        with patch.object(mod, '_is_lightning_model', return_value=True), \
             patch.object(service, '_ensure_pipeline'), \
             patch.object(service, '_clear_runtime_adapters'), \
             patch.object(service, '_apply_qwen_edit_lora'), \
             patch.object(mod, 'view_templates') as mock_templates, \
             patch.object(mod, 'load_settings') as mock_settings:

            mock_settings.return_value = MagicMock(
                qwen_image_model_id="some-lightning.safetensors",
                huggingface_cache_root=str(tmp_path / "cache"),
            )
            # Provide one template
            mock_template = MagicMock()
            mock_template.id = "front_full_body"
            mock_template.category = "core"
            mock_template.prompt = "front full body"
            mock_templates.return_value = [mock_template]

            service.generate_views(
                [ref],
                output_dir,
                model_id="lightning-model.safetensors",
                true_cfg_scale=4.0,  # should be overridden to 1.0
                num_inference_steps=8,
            )

            # Verify pipeline was called with true_cfg_scale=1.0
            pipeline_call = mock_pipeline.call_args
            assert pipeline_call.kwargs["true_cfg_scale"] == 1.0

    def test_non_lightning_keeps_cfg(self, tmp_path):
        mod = _import_module()
        service = mod.QwenImageEditService()

        from PIL import Image
        ref = tmp_path / "ref.png"
        Image.new("RGB", (64, 64), "red").save(ref)
        output_dir = tmp_path / "output"

        mock_pipeline = MagicMock()
        mock_pipeline.return_value.images = [MagicMock()]
        service.pipeline = mock_pipeline
        service.loaded_model_id = "already_loaded"

        with patch.object(mod, '_is_lightning_model', return_value=False), \
             patch.object(service, '_ensure_pipeline'), \
             patch.object(service, '_clear_runtime_adapters'), \
             patch.object(service, '_apply_qwen_edit_lora'), \
             patch.object(mod, 'view_templates') as mock_templates, \
             patch.object(mod, 'load_settings') as mock_settings:

            mock_settings.return_value = MagicMock(
                qwen_image_model_id="base-model",
                huggingface_cache_root=str(tmp_path / "cache"),
            )
            mock_template = MagicMock()
            mock_template.id = "front_full_body"
            mock_template.category = "core"
            mock_template.prompt = "front full body"
            mock_templates.return_value = [mock_template]

            service.generate_views(
                [ref],
                output_dir,
                model_id="base-model",
                true_cfg_scale=3.5,
                num_inference_steps=28,
            )

            pipeline_call = mock_pipeline.call_args
            assert pipeline_call.kwargs["true_cfg_scale"] == 3.5

    def test_lightning_lora_overrides_steps_and_cfg(self, tmp_path):
        mod = _import_module()
        service = mod.QwenImageEditService()

        from PIL import Image
        ref = tmp_path / "ref.png"
        Image.new("RGB", (64, 64), "red").save(ref)
        output_dir = tmp_path / "output"

        mock_pipeline = MagicMock()
        mock_pipeline.return_value.images = [MagicMock()]
        service.pipeline = mock_pipeline
        service.loaded_model_id = "already_loaded"

        with patch.object(service, "_ensure_pipeline"), \
             patch.object(service, "_configure_runtime_scheduler") as mock_scheduler, \
             patch.object(service, "_clear_runtime_adapters"), \
             patch.object(service, "_apply_qwen_edit_lora"), \
             patch.object(service, "_release_runtime_memory"), \
             patch.object(mod, "view_templates") as mock_templates, \
             patch.object(mod, "load_settings") as mock_settings:

            mock_settings.return_value = MagicMock(
                qwen_image_model_id="Qwen/Qwen-Image-Edit-2511",
                huggingface_cache_root=str(tmp_path / "cache"),
            )
            mock_template = MagicMock()
            mock_template.id = "front_full_body"
            mock_template.category = "core"
            mock_template.prompt = "front full body"
            mock_templates.return_value = [mock_template]

            service.generate_views(
                [ref],
                output_dir,
                model_id="Qwen/Qwen-Image-Edit-2511",
                qwen_edit_lora_path="Qwen-Image-Edit-2511-Lightning-8steps-V1.0-fp32.safetensors",
                true_cfg_scale=3.5,
                num_inference_steps=28,
                guidance_scale=7.0,
            )

            mock_scheduler.assert_called_once_with(True)
            pipeline_call = mock_pipeline.call_args
            assert pipeline_call.kwargs["true_cfg_scale"] == 1.0
            assert pipeline_call.kwargs["num_inference_steps"] == 8
            assert pipeline_call.kwargs["guidance_scale"] == 1.0

    def test_multiple_loras_support_lightning_and_multi_angles_together(self, tmp_path):
        mod = _import_module()
        service = mod.QwenImageEditService()

        from PIL import Image
        from backend.app.schemas import QwenEditLoraConfig

        ref = tmp_path / "ref.png"
        Image.new("RGB", (64, 64), "red").save(ref)
        output_dir = tmp_path / "output"

        mock_pipeline = MagicMock()
        mock_pipeline.return_value.images = [MagicMock()]
        service.pipeline = mock_pipeline
        service.loaded_model_id = "already_loaded"

        with patch.object(service, "_ensure_pipeline"), \
             patch.object(service, "_configure_runtime_scheduler") as mock_scheduler, \
             patch.object(service, "_clear_runtime_adapters"), \
             patch.object(service, "_apply_qwen_edit_loras") as mock_apply_multi, \
             patch.object(service, "_apply_qwen_edit_lora") as mock_apply_single, \
             patch.object(service, "_release_runtime_memory"), \
             patch.object(mod, "view_templates") as mock_templates, \
             patch.object(mod, "load_settings") as mock_settings:

            mock_settings.return_value = MagicMock(
                qwen_image_model_id="Qwen/Qwen-Image-Edit-2511",
                huggingface_cache_root=str(tmp_path / "cache"),
            )
            mock_template = MagicMock()
            mock_template.id = "left_side_full_body"
            mock_template.category = "core"
            mock_template.prompt = "left side full body"
            mock_templates.return_value = [mock_template]

            service.generate_views(
                [ref],
                output_dir,
                model_id="Qwen/Qwen-Image-Edit-2511",
                qwen_edit_loras=[
                    QwenEditLoraConfig(
                        path="Qwen-Image-Edit-2511-Lightning-8steps-V1.0-fp32.safetensors",
                        scale=0.9,
                    ),
                    QwenEditLoraConfig(
                        path="qwen-image-edit-2511-multiple-angles-lora.safetensors",
                        scale=0.9,
                    ),
                ],
                true_cfg_scale=3.5,
                num_inference_steps=28,
                guidance_scale=7.0,
            )

            mock_apply_multi.assert_called_once()
            mock_apply_single.assert_not_called()
            mock_scheduler.assert_called_once_with(True)
            pipeline_call = mock_pipeline.call_args
            assert pipeline_call.kwargs["prompt"].startswith("<sks>")
            assert pipeline_call.kwargs["true_cfg_scale"] == 1.0
            assert pipeline_call.kwargs["num_inference_steps"] == 8
            assert pipeline_call.kwargs["guidance_scale"] == 1.0


# ---------------------------------------------------------------------------
# _ensure_pipeline: ignore_patterns for single-file models
# ---------------------------------------------------------------------------

class TestEnsurePipelineIgnorePatterns:
    """Verify that single-file loading adds ignore_patterns to skip the base
    transformer download."""

    def test_single_file_adds_ignore_patterns(self, tmp_path):
        mod = _import_module()
        service = mod.QwenImageEditService()

        # Create a fake FP8 single file
        fp8_file = tmp_path / "qwen_edit_fp8.safetensors"
        fp8_file.write_bytes(b"\x00" * 100)

        mock_transformer = MagicMock()
        mock_pipeline_cls = MagicMock()
        mock_settings = MagicMock(
            qwen_image_model_id="Qwen/Qwen-Image-Edit-2511",
            huggingface_cache_root=str(tmp_path / "cache"),
            torch_cache_root=str(tmp_path / "torch_cache"),
        )

        with patch.object(mod, 'resolve_model_reference', side_effect=lambda x: x), \
             patch.object(mod, '_is_single_file', side_effect=lambda x: str(x) == str(fp8_file)), \
             patch.object(mod, '_is_lightning_model', return_value=False), \
             patch.object(mod, 'load_settings', return_value=mock_settings), \
             patch.object(service, '_load_transformer_from_single_file', return_value=mock_transformer), \
             patch('backend.app.services.qwen_image_edit.QwenImageEditPlusPipeline', mock_pipeline_cls, create=True) as _, \
             patch.dict('sys.modules', {'diffusers': MagicMock(QwenImageEditPlusPipeline=mock_pipeline_cls)}):

            # We need to patch the import inside _ensure_pipeline
            import sys
            mock_diffusers = MagicMock()
            mock_diffusers.QwenImageEditPlusPipeline = mock_pipeline_cls
            mock_torch = MagicMock()

            with patch.dict(sys.modules, {
                'diffusers': mock_diffusers,
                'torch': mock_torch,
            }):
                service._ensure_pipeline(str(fp8_file), str(tmp_path / "cache"))

                # Verify from_pretrained was called with ignore_patterns
                from_pretrained_call = mock_pipeline_cls.from_pretrained
                assert from_pretrained_call.called
                call_kwargs = from_pretrained_call.call_args.kwargs
                assert "ignore_patterns" in call_kwargs
                assert call_kwargs["ignore_patterns"] == ["transformer/*"]


# ---------------------------------------------------------------------------
# FP8 layerwise casting
# ---------------------------------------------------------------------------

class TestHasScaleTensors:
    """Verify safetensors header inspection for scale tensors."""

    def _write_fake_safetensors(self, path: Path, keys: list[str]) -> None:
        """Write a minimal valid safetensors file with given key names."""
        import json
        import struct

        header = {k: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]} for k in keys}
        header_bytes = json.dumps(header).encode("utf-8")
        data = b"\x00" * 4  # 1 float32
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(header_bytes)))
            f.write(header_bytes)
            f.write(data)

    def test_detects_weight_scale_keys(self, tmp_path):
        mod = _import_module()
        f = tmp_path / "model_fp8mixed.safetensors"
        self._write_fake_safetensors(f, ["layer.weight", "layer.weight_scale"])
        assert mod._has_scale_tensors(str(f)) is True

    def test_no_scale_keys(self, tmp_path):
        mod = _import_module()
        f = tmp_path / "model_fp8.safetensors"
        self._write_fake_safetensors(f, ["layer.weight", "layer.bias"])
        assert mod._has_scale_tensors(str(f)) is False

    def test_non_safetensors_returns_false(self, tmp_path):
        mod = _import_module()
        f = tmp_path / "model.gguf"
        f.write_bytes(b"\x00" * 100)
        assert mod._has_scale_tensors(str(f)) is False

    def test_nonexistent_file_returns_false(self):
        mod = _import_module()
        assert mod._has_scale_tensors("/nonexistent/file.safetensors") is False


class TestScaledFp8Dequantization:
    """Verify that scaled FP8 files are dequantized: weight * weight_scale."""

    def test_dequantize_applies_scale(self, tmp_path):
        """Core dequantisation logic: fp8_value * scale → correct bf16."""
        import importlib
        import sys

        # This test needs the REAL torch + safetensors (not mocks)
        for name in list(sys.modules):
            if name == "torch" or name.startswith("torch."):
                del sys.modules[name]
        import torch
        from safetensors.torch import save_file

        # Create a minimal scaled FP8 file
        fp8_weight = torch.tensor([1.0, 2.0], dtype=torch.float8_e4m3fn)
        weight_scale = torch.tensor([0.5], dtype=torch.float16)
        bf16_bias = torch.tensor([10.0], dtype=torch.bfloat16)

        tensors = {
            "layer.weight": fp8_weight,
            "layer.weight_scale": weight_scale,
            "layer.input_scale": torch.tensor([1.0], dtype=torch.float16),
            "layer.bias": bf16_bias,
        }
        f = tmp_path / "scaled_fp8_test.safetensors"
        save_file(tensors, str(f))

        mod = _import_module()
        result = mod.QwenImageEditService._dequantize_scaled_fp8(str(f))

        # weight should be fp8_val * scale, in bf16
        assert "layer.weight" in result
        assert result["layer.weight"].dtype == torch.bfloat16
        expected = fp8_weight.to(torch.bfloat16) * weight_scale.to(torch.bfloat16)
        assert torch.allclose(result["layer.weight"], expected)

        # bias should pass through as bf16
        assert "layer.bias" in result
        assert result["layer.bias"].dtype == torch.bfloat16

        # scale keys should be stripped
        assert "layer.weight_scale" not in result
        assert "layer.input_scale" not in result

    def test_scaled_fp8_routes_to_streaming_loader(self, tmp_path):
        """When _has_scale_tensors is True, the loader takes the scaled-FP8 path."""
        mod = _import_module()
        service = mod.QwenImageEditService()

        fp8_file = tmp_path / "model_fp8mixed.safetensors"
        fp8_file.write_bytes(b"\x00" * 100)

        mock_transformer = MagicMock()

        import sys
        mock_torch = MagicMock()
        mock_torch.bfloat16 = "bfloat16"
        mock_torch.float8_e4m3fn = "float8_e4m3fn"
        mock_diffusers = MagicMock()

        with patch.dict(sys.modules, {
            'torch': mock_torch,
            'diffusers': mock_diffusers,
        }), \
             patch.object(mod, '_has_scale_tensors', return_value=True), \
             patch.object(mod, '_fp8_layerwise_casting_available', return_value=False), \
             patch.object(service, '_load_scaled_fp8_transformer', return_value=mock_transformer) as mock_loader:
            result = service._load_transformer_from_single_file(
                str(fp8_file),
                "Qwen/Qwen-Image-Edit-2511",
                str(tmp_path / "cache"),
            )
            assert result is mock_transformer
            mock_loader.assert_called_once_with(
                str(fp8_file),
                "Qwen/Qwen-Image-Edit-2511",
                str(tmp_path / "cache"),
            )
            # from_single_file should NOT have been called
            mock_diffusers.QwenImageTransformer2DModel.from_single_file.assert_not_called()

    def test_streaming_loader_sets_meta_weights_incrementally(self, tmp_path):
        mod = _import_module()
        service = mod.QwenImageEditService()

        mock_transformer = MagicMock()
        mock_transformer.state_dict.return_value = {
            "layer.weight": MagicMock(),
            "layer.bias": MagicMock(),
        }
        mock_transformer_cls = MagicMock()
        mock_transformer_cls.from_config = MagicMock(return_value=mock_transformer)

        class _DummyContext:
            def __enter__(self):
                return None

            def __exit__(self, exc_type, exc, tb):
                return False

        import sys
        mock_torch = MagicMock()
        mock_torch.bfloat16 = "bfloat16"
        mock_set_tensor = MagicMock()
        accelerate_mod = types.ModuleType("accelerate")
        accelerate_mod.init_empty_weights = MagicMock(return_value=_DummyContext())
        accelerate_utils_mod = types.ModuleType("accelerate.utils")
        accelerate_utils_mod.set_module_tensor_to_device = mock_set_tensor
        diffusers_mod = types.ModuleType("diffusers")
        diffusers_mod.QwenImageTransformer2DModel = mock_transformer_cls

        with patch.dict(sys.modules, {
            'torch': mock_torch,
            'accelerate': accelerate_mod,
            'accelerate.utils': accelerate_utils_mod,
            'diffusers': diffusers_mod,
        }), \
             patch.object(service, '_iter_dequantized_scaled_fp8_tensors', return_value=iter([
                 ("layer.weight", "W"),
                 ("layer.bias", "B"),
                 ("extra.weight", "X"),
             ])):
            result = service._load_scaled_fp8_transformer(
                str(tmp_path / "scaled_fp8.safetensors"),
                "Qwen/Qwen-Image-Edit-2511",
                str(tmp_path / "cache"),
            )

        assert result is mock_transformer
        mock_transformer_cls.from_config.assert_called_once_with(
            "Qwen/Qwen-Image-Edit-2511",
            subfolder="transformer",
            cache_dir=str(tmp_path / "cache"),
        )
        assert mock_set_tensor.call_args_list == [
            call(
                mock_transformer,
                "layer.weight",
                device="cpu",
                value="W",
                dtype="bfloat16",
                clear_cache=False,
            ),
            call(
                mock_transformer,
                "layer.bias",
                device="cpu",
                value="B",
                dtype="bfloat16",
                clear_cache=False,
            ),
        ]


class TestFp8LayerwiseCasting:
    """Verify FP8 layerwise casting is gated by runtime availability check."""

    def test_fp8_enabled_when_runtime_supports(self, tmp_path):
        mod = _import_module()
        service = mod.QwenImageEditService()

        fp8_file = tmp_path / "model_fp8_e4m3fn.safetensors"
        fp8_file.write_bytes(b"\x00" * 100)

        mock_transformer = MagicMock()
        mock_transformer_cls = MagicMock(return_value=mock_transformer)
        mock_transformer_cls.from_single_file = MagicMock(return_value=mock_transformer)

        import sys
        mock_torch = MagicMock()
        mock_torch.float8_e4m3fn = "float8_e4m3fn"
        mock_torch.bfloat16 = "bfloat16"
        mock_diffusers = MagicMock()
        mock_diffusers.QwenImageTransformer2DModel = mock_transformer_cls

        with patch.dict(sys.modules, {
            'torch': mock_torch,
            'diffusers': mock_diffusers,
        }), \
             patch.object(mod, '_has_scale_tensors', return_value=False), \
             patch.object(mod, '_fp8_layerwise_casting_available', return_value=True):
            service._load_transformer_from_single_file(
                str(fp8_file),
                "Qwen/Qwen-Image-Edit-2511",
                str(tmp_path / "cache"),
            )
            mock_transformer.enable_layerwise_casting.assert_called_once()

    def test_fp8_skipped_when_runtime_unsupported(self, tmp_path):
        mod = _import_module()
        service = mod.QwenImageEditService()

        fp8_file = tmp_path / "model_fp8_e4m3fn.safetensors"
        fp8_file.write_bytes(b"\x00" * 100)

        mock_transformer = MagicMock()
        mock_transformer_cls = MagicMock()
        mock_transformer_cls.from_single_file = MagicMock(return_value=mock_transformer)

        import sys
        mock_torch = MagicMock()
        mock_diffusers = MagicMock()
        mock_diffusers.QwenImageTransformer2DModel = mock_transformer_cls

        with patch.dict(sys.modules, {
            'torch': mock_torch,
            'diffusers': mock_diffusers,
        }), \
             patch.object(mod, '_has_scale_tensors', return_value=False), \
             patch.object(mod, '_fp8_layerwise_casting_available', return_value=False):
            service._load_transformer_from_single_file(
                str(fp8_file),
                "Qwen/Qwen-Image-Edit-2511",
                str(tmp_path / "cache"),
            )
            mock_transformer.enable_layerwise_casting.assert_not_called()


class TestRuntimeLoraPreparation:
    def test_runtime_lora_recast_to_bf16_for_fp8_layerwise_model(self):
        import sys
        import torch
        from torch import nn

        for name in list(sys.modules):
            if name == "diffusers" or name.startswith("diffusers."):
                del sys.modules[name]
            if name == "peft" or name.startswith("peft."):
                del sys.modules[name]
            if name == "transformers" or name.startswith("transformers."):
                del sys.modules[name]
            if name == "sentencepiece" or name.startswith("sentencepiece."):
                del sys.modules[name]
            if name == "accelerate" or name.startswith("accelerate."):
                del sys.modules[name]

        from diffusers.hooks import apply_layerwise_casting
        from peft import LoraConfig, get_peft_model

        mod = _import_module()
        service = mod.QwenImageEditService()

        class Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(4, 4, bias=False)

            def forward(self, x):
                return self.linear(x)

        toy = Toy().to(dtype=torch.bfloat16)
        apply_layerwise_casting(
            toy,
            storage_dtype=torch.float8_e4m3fn,
            compute_dtype=torch.bfloat16,
        )
        toy = get_peft_model(
            toy,
            LoraConfig(r=2, lora_alpha=2, target_modules=["linear"], lora_dropout=0.0),
        )
        assert toy.linear.lora_A["default"].weight.dtype == torch.float8_e4m3fn
        assert toy.linear.lora_B["default"].weight.dtype == torch.float8_e4m3fn

        service.pipeline = types.SimpleNamespace(transformer=toy)

        with patch("diffusers.hooks.layerwise_casting._disable_peft_input_autocast") as mock_disable:
            service._prepare_runtime_lora_for_fp8_layerwise_casting()

        assert toy.linear.lora_A["default"].weight.dtype == torch.bfloat16
        assert toy.linear.lora_B["default"].weight.dtype == torch.bfloat16
        mock_disable.assert_called_once_with(toy)


# ---------------------------------------------------------------------------
# Camera prompt construction for Multi-Angles LoRA
# ---------------------------------------------------------------------------

class TestCameraPrompt:
    def test_non_multi_angles_adds_camera_and_edit_instruction(self):
        mod = _import_module()
        service = mod.QwenImageEditService()
        template = MagicMock()
        template.id = "front_full_body"
        template.prompt = "front full body pose"
        result = service._build_prompt(template, "style-lora.safetensors")
        assert result.startswith("front view")
        assert "front full body pose" in result
        assert "Treat this as an edit instruction" in result

    def test_multi_angles_injects_camera_token(self):
        mod = _import_module()
        service = mod.QwenImageEditService()
        template = MagicMock()
        template.id = "front_full_body"
        template.prompt = "front full body pose"
        result = service._build_prompt(
            template,
            "Qwen-Image-Edit-2511-Multiple-Angles-LoRA.safetensors",
        )
        assert result.startswith("<sks>")
        assert "front view" in result
        assert "wide shot" in result
        assert "front full body pose" in result

    def test_multi_angles_back_view(self):
        mod = _import_module()
        service = mod.QwenImageEditService()
        template = MagicMock()
        template.id = "back_full_body"
        template.prompt = "back view full body"
        result = service._build_prompt(
            template,
            "Multiple-Angles-LoRA.safetensors",
        )
        assert "back view" in result

    def test_multi_angles_list_injects_camera_token(self):
        mod = _import_module()
        service = mod.QwenImageEditService()
        template = MagicMock()
        template.id = "left_side_full_body"
        template.prompt = "left side full body pose"

        from backend.app.schemas import QwenEditLoraConfig

        result = service._build_prompt(
            template,
            [QwenEditLoraConfig(path="qwen-image-edit-2511-multiple-angles-lora.safetensors", scale=0.9)],
        )
        assert result.startswith("<sks>")
        assert "left side view" in result
        assert "left side full body pose" in result


# ---------------------------------------------------------------------------
# Default parameter sanity checks
# ---------------------------------------------------------------------------

class TestSchemaDefaults:
    def test_generate_views_request_defaults(self):
        from backend.app.schemas import GenerateViewsRequest
        req = GenerateViewsRequest()
        # Steps should be reasonable (not 40+)
        assert req.num_inference_steps <= 30
        # true_cfg_scale should not be 4.0 (too expensive)
        assert req.true_cfg_scale < 4.0
        # guidance_scale should be 1.0 (standard for Qwen Edit)
        assert req.guidance_scale == 1.0
        assert req.seed == -1

    def test_generate_views_request_negative_prompt_not_empty(self):
        from backend.app.schemas import GenerateViewsRequest
        req = GenerateViewsRequest()
        assert len(req.negative_prompt.strip()) > 0


# ---------------------------------------------------------------------------
# generate_views: empty references raises
# ---------------------------------------------------------------------------

class TestGenerateViewsValidation:
    def test_empty_refs_raises(self, tmp_path):
        mod = _import_module()
        service = mod.QwenImageEditService()
        service.pipeline = MagicMock()
        service.loaded_model_id = "loaded"

        with patch.object(service, '_ensure_pipeline'), \
             patch.object(service, '_clear_runtime_adapters'), \
             patch.object(service, '_apply_qwen_edit_lora'), \
             patch.object(mod, '_is_lightning_model', return_value=False), \
             patch.object(mod, 'view_templates', return_value=[]), \
             patch.object(mod, 'load_settings') as mock_settings:
            mock_settings.return_value = MagicMock(
                qwen_image_model_id="model",
                huggingface_cache_root=str(tmp_path),
            )

            with pytest.raises(ValueError, match="At least one reference"):
                service.generate_views([], tmp_path / "out")


# ---------------------------------------------------------------------------
# generate_views: template filtering
# ---------------------------------------------------------------------------

class TestTemplateFiltering:
    def test_filters_by_template_ids(self, tmp_path):
        mod = _import_module()
        service = mod.QwenImageEditService()

        from PIL import Image
        ref = tmp_path / "ref.png"
        Image.new("RGB", (64, 64), "blue").save(ref)

        mock_pipeline = MagicMock()
        mock_pipeline.return_value.images = [MagicMock()]
        service.pipeline = mock_pipeline
        service.loaded_model_id = "loaded"

        t1 = MagicMock(id="front_full_body", category="core", prompt="p1")
        t2 = MagicMock(id="back_full_body", category="core", prompt="p2")
        t3 = MagicMock(id="action_pose", category="pose", prompt="p3")

        with patch.object(service, '_ensure_pipeline'), \
             patch.object(service, '_clear_runtime_adapters'), \
             patch.object(service, '_apply_qwen_edit_lora'), \
             patch.object(mod, '_is_lightning_model', return_value=False), \
             patch.object(mod, 'view_templates', return_value=[t1, t2, t3]), \
             patch.object(mod, 'load_settings') as mock_settings:
            mock_settings.return_value = MagicMock(
                qwen_image_model_id="model",
                huggingface_cache_root=str(tmp_path),
            )

            service.generate_views(
                [ref],
                tmp_path / "out",
                template_ids=["back_full_body"],
            )

            # Only one template should have been generated
            assert mock_pipeline.call_count == 1

    def test_defaults_to_core_category(self, tmp_path):
        mod = _import_module()
        service = mod.QwenImageEditService()

        from PIL import Image
        ref = tmp_path / "ref.png"
        Image.new("RGB", (64, 64), "blue").save(ref)

        mock_pipeline = MagicMock()
        mock_pipeline.return_value.images = [MagicMock()]
        service.pipeline = mock_pipeline
        service.loaded_model_id = "loaded"

        t_core = MagicMock(id="front_full_body", category="core", prompt="p1")
        t_pose = MagicMock(id="action_pose", category="pose", prompt="p2")

        with patch.object(service, '_ensure_pipeline'), \
             patch.object(service, '_clear_runtime_adapters'), \
             patch.object(service, '_apply_qwen_edit_lora'), \
             patch.object(mod, '_is_lightning_model', return_value=False), \
             patch.object(mod, 'view_templates', return_value=[t_core, t_pose]), \
             patch.object(mod, 'load_settings') as mock_settings:
            mock_settings.return_value = MagicMock(
                qwen_image_model_id="model",
                huggingface_cache_root=str(tmp_path),
            )

            # No template_ids → defaults to core only
            service.generate_views([ref], tmp_path / "out")

            assert mock_pipeline.call_count == 1  # only t_core


class TestGenerationDiagnostics:
    def test_logs_template_failure_with_context(self, tmp_path, caplog):
        mod = _import_module()
        service = mod.QwenImageEditService()

        from PIL import Image
        ref = tmp_path / "ref.png"
        Image.new("RGB", (64, 64), "blue").save(ref)

        mock_pipeline = MagicMock(side_effect=RuntimeError("GPU exploded"))
        service.pipeline = mock_pipeline
        service.loaded_model_id = "loaded"

        template = MagicMock(id="action_pose", category="pose", prompt="pose")

        with patch.object(service, "_ensure_pipeline"), \
             patch.object(service, "_clear_runtime_adapters"), \
             patch.object(service, "_apply_qwen_edit_lora"), \
             patch.object(service, "_release_runtime_memory") as mock_release, \
             patch.object(mod, "_is_lightning_model", return_value=False), \
             patch.object(mod, "view_templates", return_value=[template]), \
             patch.object(mod, "load_settings") as mock_settings, \
             caplog.at_level(logging.INFO):
            mock_settings.return_value = MagicMock(
                qwen_image_model_id="model",
                huggingface_cache_root=str(tmp_path),
            )

            with pytest.raises(RuntimeError, match="GPU exploded"):
                service.generate_views([ref], tmp_path / "out", template_ids=["action_pose"])

        assert "Starting Qwen Edit generation" in caplog.text
        assert "Qwen Edit template request:" in caplog.text
        assert "Qwen Edit generation failed for template=action_pose" in caplog.text
        assert "Qwen Edit batch generation failed" in caplog.text
        assert mock_release.call_count >= 2

    def test_logs_prompt_and_runtime_config(self, tmp_path, caplog):
        mod = _import_module()
        service = mod.QwenImageEditService()

        from PIL import Image
        ref = tmp_path / "ref.png"
        Image.new("RGB", (64, 64), "blue").save(ref)

        mock_pipeline = MagicMock()
        mock_pipeline.return_value.images = [MagicMock()]
        service.pipeline = mock_pipeline
        service.loaded_model_id = "loaded"

        template = MagicMock(id="left_side_full_body", category="core", prompt="left side full body pose")

        with patch.object(service, "_ensure_pipeline"), \
             patch.object(service, "_configure_runtime_scheduler"), \
             patch.object(service, "_clear_runtime_adapters"), \
             patch.object(service, "_apply_qwen_edit_lora"), \
             patch.object(service, "_release_runtime_memory"), \
             patch.object(mod, "view_templates", return_value=[template]), \
             patch.object(mod, "load_settings") as mock_settings, \
             caplog.at_level(logging.INFO):
            mock_settings.return_value = MagicMock(
                qwen_image_model_id="model",
                huggingface_cache_root=str(tmp_path),
            )

            service.generate_views(
                [ref],
                tmp_path / "out",
                negative_prompt="busy background",
                template_ids=["left_side_full_body"],
            )

        assert "Qwen Edit batch config:" in caplog.text
        assert "\"template_id\": \"left_side_full_body\"" in caplog.text
        assert "\"negative_prompt\": \"busy background\"" in caplog.text
        assert "left side view eye-level shot wide shot" in caplog.text
        assert "front-facing torso" in caplog.text
        assert "Angle-sensitive Qwen Edit templates are running without Multiple-Angles LoRA" in caplog.text


class TestSeedBehavior:
    def test_fixed_seed_derives_stable_template_seed(self, tmp_path):
        mod = _import_module()
        service = mod.QwenImageEditService()

        from PIL import Image
        ref = tmp_path / "ref.png"
        Image.new("RGB", (64, 64), "blue").save(ref)

        mock_pipeline = MagicMock()
        mock_pipeline.return_value.images = [MagicMock()]
        service.pipeline = mock_pipeline
        service.loaded_model_id = "loaded"

        template = MagicMock(id="front_full_body", category="core", prompt="pose")

        with patch.object(service, "_ensure_pipeline"), \
             patch.object(service, "_clear_runtime_adapters"), \
             patch.object(service, "_apply_qwen_edit_lora"), \
             patch.object(mod, "view_templates", return_value=[template]), \
             patch.object(mod, "load_settings") as mock_settings, \
             patch("torch.manual_seed", side_effect=lambda value: f"generator-{value}") as mock_manual_seed:
            mock_settings.return_value = MagicMock(
                qwen_image_model_id="model",
                huggingface_cache_root=str(tmp_path),
            )

            service.generate_views(
                [ref],
                tmp_path / "out",
                template_ids=["front_full_body"],
                seed=12345,
            )

        expected_seed = mod._template_seed(12345, "front_full_body")
        mock_manual_seed.assert_called_once_with(expected_seed)
        assert mock_pipeline.call_args.kwargs["generator"] == f"generator-{expected_seed}"

    def test_random_seed_resolves_batch_seed_then_derives_template_seed(self, tmp_path):
        mod = _import_module()
        service = mod.QwenImageEditService()

        from PIL import Image
        ref = tmp_path / "ref.png"
        Image.new("RGB", (64, 64), "blue").save(ref)

        mock_pipeline = MagicMock()
        mock_pipeline.return_value.images = [MagicMock()]
        service.pipeline = mock_pipeline
        service.loaded_model_id = "loaded"

        template = MagicMock(id="front_full_body", category="core", prompt="pose")

        with patch.object(service, "_ensure_pipeline"), \
             patch.object(service, "_clear_runtime_adapters"), \
             patch.object(service, "_apply_qwen_edit_lora"), \
             patch.object(mod, "view_templates", return_value=[template]), \
             patch.object(mod, "load_settings") as mock_settings, \
             patch.object(mod.random, "randint", return_value=777), \
             patch("torch.manual_seed", side_effect=lambda value: f"generator-{value}") as mock_manual_seed:
            mock_settings.return_value = MagicMock(
                qwen_image_model_id="model",
                huggingface_cache_root=str(tmp_path),
            )

            service.generate_views(
                [ref],
                tmp_path / "out",
                template_ids=["front_full_body"],
                seed=-1,
            )

        expected_seed = mod._template_seed(777, "front_full_body")
        mock_manual_seed.assert_called_once_with(expected_seed)


class TestPipelineSwitching:
    def test_switching_models_unloads_previous_pipeline(self, tmp_path):
        mod = _import_module()
        service = mod.QwenImageEditService()

        old_pipeline = MagicMock()
        service.pipeline = old_pipeline
        service.loaded_model_id = "old-model"

        mock_new_pipeline = MagicMock()
        mock_pipeline_cls = MagicMock()
        mock_pipeline_cls.from_pretrained = MagicMock(return_value=mock_new_pipeline)

        import sys

        mock_torch = MagicMock()
        mock_torch.bfloat16 = "bfloat16"
        mock_diffusers = MagicMock()
        mock_diffusers.QwenImageEditPlusPipeline = mock_pipeline_cls

        with patch.dict(sys.modules, {
            "torch": mock_torch,
            "diffusers": mock_diffusers,
        }), \
             patch.object(mod, "resolve_model_reference", side_effect=lambda value: value), \
             patch.object(mod, "_is_single_file", return_value=False), \
             patch.object(mod, "_is_lightning_model", return_value=False), \
             patch.object(mod, "load_settings", return_value=MagicMock(
                 qwen_image_model_id="Qwen/Qwen-Image-Edit-2511",
                 torch_cache_root=str(tmp_path / "torch"),
             )), \
             patch.object(service, "_release_runtime_memory") as mock_release:
            service._ensure_pipeline("new-model", str(tmp_path / "cache"))

        old_pipeline.unload_lora_weights.assert_called_once()
        old_pipeline.maybe_free_model_hooks.assert_called_once()
        assert service.pipeline is mock_new_pipeline
        assert service.loaded_model_id == "new-model"
        mock_release.assert_called()


class TestUnsupportedSingleFileLightning:
    def test_rejects_fused_scaled_fp8_lightning_in_native_backend(self, tmp_path):
        mod = _import_module()
        service = mod.QwenImageEditService()

        fused_model = tmp_path / "qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_8steps_v1.0.safetensors"
        fused_model.write_bytes(b"\x00" * 16)

        with patch.object(mod, "resolve_model_reference", side_effect=lambda value: value):
            with pytest.raises(ValueError, match="不支持直接加载"):
                service._ensure_pipeline(str(fused_model), str(tmp_path / "cache"))
