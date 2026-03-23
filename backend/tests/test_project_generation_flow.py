"""Integration-style tests for the project generation flow.

Validates the full chain: request → project_workspace → qwen_image_edit_service,
with the actual pipeline mocked out.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


class TestRunProjectGeneration:
    """Test run_project_generation orchestration logic."""

    def test_no_references_raises_value_error(self, fake_project, tmp_studio):
        """Generation must fail if the references folder is empty."""
        # Remove the reference image
        refs_dir = Path(fake_project["paths"]["references_dir"])
        for f in refs_dir.iterdir():
            f.unlink()

        from backend.app.services.project_workspace import run_project_generation
        from backend.app.schemas import GenerateViewsRequest

        with patch("backend.app.services.project_workspace.get_project") as mock_get:
            from backend.app.schemas import ProjectRecord
            mock_get.return_value = ProjectRecord(**fake_project)

            with pytest.raises(ValueError, match="at least one reference"):
                run_project_generation(
                    "test-project",
                    GenerateViewsRequest(),
                )

    def test_passes_all_params_to_service(self, fake_project, tmp_studio):
        """Verify that run_project_generation forwards all request params."""
        from backend.app.services.project_workspace import run_project_generation
        from backend.app.schemas import GenerateViewsRequest, ProjectRecord

        request = GenerateViewsRequest(
            qwen_model_id="test-model",
            qwen_edit_lora_path="test-lora.safetensors",
            qwen_edit_lora_scale=0.8,
            true_cfg_scale=2.5,
            num_inference_steps=20,
            guidance_scale=1.0,
            seed=123,
            negative_prompt="bad quality",
            template_ids=["front_full_body"],
        )

        mock_service = MagicMock()

        with patch("backend.app.services.project_workspace.get_project") as mock_get, \
             patch("backend.app.services.project_workspace.qwen_image_edit_service", mock_service), \
             patch("backend.app.services.project_workspace._workspace") as mock_ws:

            mock_get.return_value = ProjectRecord(**fake_project)
            mock_ws.return_value = MagicMock()

            run_project_generation("test-project", request)

            mock_service.generate_views.assert_called_once()
            call_kwargs = mock_service.generate_views.call_args.kwargs
            assert call_kwargs["model_id"] == "test-model"
            assert call_kwargs["qwen_edit_lora_path"] == "test-lora.safetensors"
            assert call_kwargs["qwen_edit_lora_scale"] == 0.8
            assert call_kwargs["true_cfg_scale"] == 2.5
            assert call_kwargs["num_inference_steps"] == 20
            assert call_kwargs["seed"] == 123
            assert call_kwargs["negative_prompt"] == "bad quality"
            assert call_kwargs["template_ids"] == ["front_full_body"]

    def test_passes_multiple_qwen_edit_loras_to_service(self, fake_project, tmp_studio):
        from backend.app.services.project_workspace import run_project_generation
        from backend.app.schemas import GenerateViewsRequest, ProjectRecord, QwenEditLoraConfig

        request = GenerateViewsRequest(
            qwen_model_id="test-model",
            qwen_edit_loras=[
                QwenEditLoraConfig(path="lightning-8steps.safetensors", scale=0.9),
                QwenEditLoraConfig(path="multiple-angles-lora.safetensors", scale=0.9),
            ],
            template_ids=["left_side_full_body"],
        )

        mock_service = MagicMock()

        with patch("backend.app.services.project_workspace.get_project") as mock_get, \
             patch("backend.app.services.project_workspace.qwen_image_edit_service", mock_service), \
             patch("backend.app.services.project_workspace._workspace") as mock_ws:

            mock_get.return_value = ProjectRecord(**fake_project)
            mock_ws.return_value = MagicMock()

            run_project_generation("test-project", request)

            call_kwargs = mock_service.generate_views.call_args.kwargs
            assert len(call_kwargs["qwen_edit_loras"]) == 2
            assert call_kwargs["qwen_edit_loras"][0].path == "lightning-8steps.safetensors"
            assert call_kwargs["qwen_edit_loras"][1].path == "multiple-angles-lora.safetensors"

    def test_reference_paths_are_sorted_images_only(self, fake_project, tmp_studio):
        """Only image files should be passed; non-image files should be skipped."""
        refs_dir = Path(fake_project["paths"]["references_dir"])

        # Add a non-image file
        (refs_dir / "notes.txt").write_text("not an image")
        # Add another image
        from PIL import Image
        Image.new("RGB", (64, 64), "blue").save(refs_dir / "ref_002.png")

        from backend.app.services.project_workspace import run_project_generation
        from backend.app.schemas import GenerateViewsRequest, ProjectRecord

        mock_service = MagicMock()

        with patch("backend.app.services.project_workspace.get_project") as mock_get, \
             patch("backend.app.services.project_workspace.qwen_image_edit_service", mock_service), \
             patch("backend.app.services.project_workspace._workspace") as mock_ws:

            mock_get.return_value = ProjectRecord(**fake_project)
            mock_ws.return_value = MagicMock()

            run_project_generation("test-project", GenerateViewsRequest())

            call_args = mock_service.generate_views.call_args
            ref_paths = list(call_args[0][0])  # first positional arg
            # Should have exactly 2 PNG files, no .txt
            assert len(ref_paths) == 2
            assert all(p.suffix == ".png" for p in ref_paths)
            # Should be sorted
            names = [p.name for p in ref_paths]
            assert names == sorted(names)


class TestGenerateViewsOutputNaming:
    """Verify output file naming convention."""

    def test_output_files_follow_naming_convention(self, tmp_path):
        from backend.app.services.qwen_image_edit import QwenImageEditService

        service = QwenImageEditService()

        from PIL import Image
        ref = tmp_path / "ref.png"
        Image.new("RGB", (64, 64), "red").save(ref)
        output_dir = tmp_path / "output"

        # Create a pipeline mock that returns a real-ish PIL image
        mock_output = MagicMock()
        mock_output.images = [Image.new("RGB", (512, 512), "white")]
        mock_pipeline = MagicMock(return_value=mock_output)
        service.pipeline = mock_pipeline
        service.loaded_model_id = "loaded"

        t1 = MagicMock(id="front_full_body", category="core", prompt="p1")
        t2 = MagicMock(id="back_full_body", category="core", prompt="p2")

        from backend.app.services import qwen_image_edit as mod

        with patch.object(service, '_ensure_pipeline'), \
             patch.object(service, '_clear_runtime_adapters'), \
             patch.object(service, '_apply_qwen_edit_lora'), \
             patch.object(mod, '_is_lightning_model', return_value=False), \
             patch.object(mod, 'view_templates', return_value=[t1, t2]), \
             patch.object(mod, 'load_settings') as mock_settings:
            mock_settings.return_value = MagicMock(
                qwen_image_model_id="model",
                huggingface_cache_root=str(tmp_path),
            )

            saved = service.generate_views([ref], output_dir)

            assert len(saved) == 2
            assert saved[0].name == "01_front_full_body.png"
            assert saved[1].name == "02_back_full_body.png"
            # Files should actually exist on disk
            assert saved[0].exists()
            assert saved[1].exists()


class TestEndToEndParameterFlow:
    """Trace a parameter from schema defaults through to pipeline call."""

    def test_default_steps_reach_pipeline(self, tmp_path):
        """The default num_inference_steps from GenerateViewsRequest should
        reach the pipeline without mutation (for non-Lightning models)."""
        from backend.app.schemas import GenerateViewsRequest
        from backend.app.services.qwen_image_edit import QwenImageEditService
        from backend.app.services import qwen_image_edit as mod

        req = GenerateViewsRequest()
        service = QwenImageEditService()

        from PIL import Image
        ref = tmp_path / "ref.png"
        Image.new("RGB", (64, 64), "red").save(ref)

        mock_pipeline = MagicMock()
        mock_pipeline.return_value.images = [Image.new("RGB", (64, 64), "white")]
        service.pipeline = mock_pipeline
        service.loaded_model_id = "loaded"

        t1 = MagicMock(id="front_full_body", category="core", prompt="p1")

        with patch.object(service, '_ensure_pipeline'), \
             patch.object(service, '_clear_runtime_adapters'), \
             patch.object(service, '_apply_qwen_edit_lora'), \
             patch.object(mod, '_is_lightning_model', return_value=False), \
             patch.object(mod, 'view_templates', return_value=[t1]), \
             patch.object(mod, 'load_settings') as mock_settings:
            mock_settings.return_value = MagicMock(
                qwen_image_model_id="model",
                huggingface_cache_root=str(tmp_path),
            )

            service.generate_views(
                [ref],
                tmp_path / "out",
                num_inference_steps=req.num_inference_steps,
                true_cfg_scale=req.true_cfg_scale,
            )

            call_kwargs = mock_pipeline.call_args.kwargs
            assert call_kwargs["num_inference_steps"] == req.num_inference_steps
            assert call_kwargs["true_cfg_scale"] == req.true_cfg_scale
