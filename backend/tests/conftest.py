"""Shared fixtures for backend tests.

These tests are designed to run WITHOUT a GPU, real models, or diffusers
installed.  Heavy dependencies (torch, diffusers, transformers) are mocked
at import time so that pure-logic validation can happen on any CI runner.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest


# ---------------------------------------------------------------------------
# Lightweight stubs for heavy ML packages so we can import app modules
# without having torch / diffusers / transformers installed.
# ---------------------------------------------------------------------------

def _ensure_stub(name: str) -> types.ModuleType:
    """Return an existing module or insert a MagicMock stub."""
    if name in sys.modules:
        return sys.modules[name]
    mod = MagicMock()
    sys.modules[name] = mod
    return mod


_HEAVY_PACKAGES = [
    "torch",
    "torch.nn",
    "torch.nn.functional",
    "diffusers",
    "diffusers.pipelines",
    "transformers",
    "accelerate",
    "peft",
    "sentencepiece",
    "tomlkit",
    "aiofiles",
]

for _pkg in _HEAVY_PACKAGES:
    _ensure_stub(_pkg)


# ---------------------------------------------------------------------------
# Project fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def tmp_studio(tmp_path: Path) -> Path:
    """Create a minimal .studio layout rooted at *tmp_path*."""
    dirs = [
        "projects",
        "models/txt2img",
        "models/loras",
        "models/embeddings",
        "models/qwen_edit",
        "models/qwen_edit_loras",
        "models/qwen_caption",
        "models/trained_loras",
        "cache/huggingface",
        "cache/torch",
        "logs",
        "state",
    ]
    for d in dirs:
        (tmp_path / d).mkdir(parents=True, exist_ok=True)

    # Write a minimal settings.json
    settings = {
        "studio_root": str(tmp_path),
        "projects_root": str(tmp_path / "projects"),
        "models_root": str(tmp_path / "models"),
        "txt2img_models_root": str(tmp_path / "models" / "txt2img"),
        "loras_root": str(tmp_path / "models" / "loras"),
        "embeddings_root": str(tmp_path / "models" / "embeddings"),
        "qwen_edit_models_root": str(tmp_path / "models" / "qwen_edit"),
        "qwen_edit_loras_root": str(tmp_path / "models" / "qwen_edit_loras"),
        "qwen_caption_models_root": str(tmp_path / "models" / "qwen_caption"),
        "training_output_root": str(tmp_path / "models" / "trained_loras"),
        "cache_root": str(tmp_path / "cache"),
        "logs_root": str(tmp_path / "logs"),
        "huggingface_cache_root": str(tmp_path / "cache" / "huggingface"),
        "torch_cache_root": str(tmp_path / "cache" / "torch"),
    }
    (tmp_path / "state" / "settings.json").write_text(
        json.dumps(settings, indent=2), encoding="utf-8"
    )
    return tmp_path


@pytest.fixture()
def fake_project(tmp_studio: Path) -> dict:
    """Create a fake project directory with reference images."""
    project_root = tmp_studio / "projects" / "test-project"
    refs_dir = project_root / "references"
    gen_dir = project_root / "generated"
    dataset_dir = project_root / "dataset"
    for d in (refs_dir, gen_dir, dataset_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Create a tiny 1x1 PNG reference image
    from PIL import Image
    img = Image.new("RGB", (64, 64), color="red")
    ref_path = refs_dir / "ref_001.png"
    img.save(ref_path)

    project_data = {
        "id": "test-project",
        "name": "Test Project",
        "slug": "test-project",
        "trigger_word": "test_char",
        "target_image_count": 20,
        "status": "draft",
        "paths": {
            "project_root": str(project_root),
            "references_dir": str(refs_dir),
            "generated_dir": str(gen_dir),
            "dataset_dir": str(dataset_dir),
        },
    }
    (project_root / "project.json").write_text(
        json.dumps(project_data, indent=2), encoding="utf-8"
    )
    return project_data
