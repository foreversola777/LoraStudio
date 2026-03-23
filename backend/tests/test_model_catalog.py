from __future__ import annotations

from pathlib import Path
from unittest.mock import patch


def test_catalog_hides_unsupported_qwen_edit_lightning_single_files(tmp_path):
    qwen_edit_root = tmp_path / "models" / "qwen_edit"
    qwen_edit_loras_root = tmp_path / "models" / "qwen_edit_loras"
    qwen_caption_root = tmp_path / "models" / "qwen_caption"
    txt2img_root = tmp_path / "models" / "txt2img"
    loras_root = tmp_path / "models" / "loras"
    embeddings_root = tmp_path / "models" / "embeddings"
    training_output_root = tmp_path / "models" / "trained_loras"

    for path in (
        qwen_edit_root,
        qwen_edit_loras_root,
        qwen_caption_root,
        txt2img_root,
        loras_root,
        embeddings_root,
        training_output_root,
    ):
        path.mkdir(parents=True, exist_ok=True)

    (qwen_edit_root / "qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_8steps_v1.0.safetensors").write_bytes(b"x")
    (qwen_edit_root / "qwen_image_edit_2511_fp8_e4m3fn_scaled.safetensors").write_bytes(b"z")
    (qwen_edit_root / "qwen_image_edit_2511_fp8mixed.safetensors").write_bytes(b"y")

    from backend.app.services.model_catalog import build_model_catalog

    settings = type(
        "Settings",
        (),
        {
            "txt2img_models_root": str(txt2img_root),
            "loras_root": str(loras_root),
            "embeddings_root": str(embeddings_root),
            "qwen_edit_models_root": str(qwen_edit_root),
            "qwen_edit_loras_root": str(qwen_edit_loras_root),
            "qwen_caption_models_root": str(qwen_caption_root),
            "training_output_root": str(training_output_root),
            "txt2img_model_id": "OnomaAIResearch/Illustrious-xl-early-release-v0",
            "qwen_image_model_id": "Qwen/Qwen-Image-Edit-2511",
            "qwen_caption_model_id": "Qwen/Qwen3.5-4B",
        },
    )()

    with patch("backend.app.services.model_catalog.load_settings", return_value=settings):
        catalog = build_model_catalog()

    names = [Path(item.path).name for item in catalog.qwen_edit_models if item.source == "local"]
    assert "qwen_image_edit_2511_fp8_e4m3fn_scaled.safetensors" in names
    assert "qwen_image_edit_2511_fp8mixed.safetensors" in names
    assert "qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_8steps_v1.0.safetensors" not in names
