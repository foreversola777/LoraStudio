from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
STUDIO_ROOT = PROJECT_ROOT / ".studio"
RUNTIME_ROOT = STUDIO_ROOT / "runtime"
STATE_ROOT = STUDIO_ROOT / "state"
PROJECTS_ROOT = STUDIO_ROOT / "projects"
MODELS_ROOT = STUDIO_ROOT / "models"
CACHE_ROOT = STUDIO_ROOT / "cache"
LOGS_ROOT = STUDIO_ROOT / "logs"
TOOLS_ROOT = STUDIO_ROOT / "tools"

PYTHON_ROOT = RUNTIME_ROOT / "python"
VENV_ROOT = RUNTIME_ROOT / "venv"
LOCAL_PYTHON_EXE = PYTHON_ROOT / "python.exe"
LOCAL_VENV_PYTHON = VENV_ROOT / "Scripts" / "python.exe"
SD_SCRIPTS_ROOT = TOOLS_ROOT / "sd-scripts"
HF_CACHE_ROOT = CACHE_ROOT / "huggingface"
TORCH_CACHE_ROOT = CACHE_ROOT / "torch"
PIP_CACHE_ROOT = CACHE_ROOT / "pip"
SETTINGS_FILE = STATE_ROOT / "settings.json"


def ensure_layout() -> None:
    for path in (
        STUDIO_ROOT,
        RUNTIME_ROOT,
        STATE_ROOT,
        PROJECTS_ROOT,
        MODELS_ROOT,
        CACHE_ROOT,
        LOGS_ROOT,
        TOOLS_ROOT,
        HF_CACHE_ROOT,
        TORCH_CACHE_ROOT,
        PIP_CACHE_ROOT,
    ):
        path.mkdir(parents=True, exist_ok=True)
