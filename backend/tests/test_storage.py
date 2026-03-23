from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from backend.app.schemas import StudioSettings


def _temp_settings_payload(tmp_path: Path, **overrides: str) -> dict:
    studio_root = tmp_path / ".studio"
    payload = StudioSettings(
        studio_root=str(studio_root),
        runtime_root=str(studio_root / "runtime"),
        local_python_path=str(studio_root / "runtime" / "python" / "python.exe"),
        local_venv_python_path=str(studio_root / "runtime" / "venv" / "Scripts" / "python.exe"),
        projects_root=str(studio_root / "projects"),
        models_root=str(studio_root / "models"),
        txt2img_models_root=str(studio_root / "models" / "txt2img"),
        loras_root=str(studio_root / "models" / "loras"),
        embeddings_root=str(studio_root / "models" / "embeddings"),
        qwen_edit_models_root=str(studio_root / "models" / "qwen_edit"),
        qwen_edit_loras_root=str(studio_root / "models" / "qwen_edit_loras"),
        qwen_caption_models_root=str(studio_root / "models" / "qwen_caption"),
        training_output_root=str(studio_root / "models" / "trained_loras"),
        cache_root=str(studio_root / "cache"),
        logs_root=str(studio_root / "logs"),
        sd_scripts_root=str(studio_root / "tools" / "sd-scripts"),
        llama_cpp_root=str(studio_root / "tools" / "llama.cpp"),
        huggingface_cache_root=str(studio_root / "cache" / "huggingface"),
        torch_cache_root=str(studio_root / "cache" / "torch"),
        qwen_image_model_id="Qwen/Qwen-Image-Edit-2511",
        qwen_caption_model_id="Qwen/Qwen3.5-4B",
        txt2img_model_id="OnomaAIResearch/Illustrious-xl-early-release-v0",
    ).model_dump(mode="json")
    payload.update(overrides)
    return payload


def test_load_settings_migrates_unsupported_qwen_edit_model_to_local_fp8_base(tmp_path):
    settings_file = tmp_path / "state" / "settings.json"
    qwen_edit_root = tmp_path / ".studio" / "models" / "qwen_edit"
    qwen_edit_root.mkdir(parents=True, exist_ok=True)
    fp8_base = qwen_edit_root / "qwen_image_edit_2511_fp8_e4m3fn_scaled.safetensors"
    fp8_base.write_bytes(b"x")

    payload = _temp_settings_payload(
        tmp_path,
        qwen_image_model_id=str(qwen_edit_root / "qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_8steps_v1.0.safetensors"),
        qwen_edit_models_root=str(qwen_edit_root),
    )
    settings_file.parent.mkdir(parents=True, exist_ok=True)
    settings_file.write_text(json.dumps(payload), encoding="utf-8")

    from backend.app import storage

    with patch.object(storage.config, "SETTINGS_FILE", settings_file), \
         patch.object(storage.config, "ensure_layout", return_value=None):
        settings = storage.load_settings()

    assert settings.qwen_image_model_id == str(fp8_base.resolve())
    persisted = json.loads(settings_file.read_text(encoding="utf-8"))
    assert persisted["qwen_image_model_id"] == str(fp8_base.resolve())
