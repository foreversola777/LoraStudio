from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from .. import config
from ..schemas import SetupCheck, SetupStatus
from ..storage import load_settings


def _probe_gpu() -> tuple[str | None, str | None]:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except Exception:
        return None, None

    line = result.stdout.strip().splitlines()[0] if result.stdout.strip() else ""
    if not line:
        return None, None
    parts = [part.strip() for part in line.split(",", maxsplit=1)]
    return (parts[0], parts[1] if len(parts) > 1 else None)


def _check_command(key: str, label: str, command_name: str, action: str) -> SetupCheck:
    command = shutil.which(command_name)
    if command:
        return SetupCheck(key=key, label=label, status="ok", message=f"{label} is available.", path=command)
    return SetupCheck(key=key, label=label, status="missing", message=f"{label} was not found.", action=action)


def _check_path(key: str, label: str, path: Path, action: str) -> SetupCheck:
    if path.exists():
        return SetupCheck(key=key, label=label, status="ok", message=f"{label} is ready.", path=str(path))
    return SetupCheck(key=key, label=label, status="missing", message=f"{label} is missing.", path=str(path), action=action)


def collect_setup_status() -> SetupStatus:
    config.ensure_layout()
    settings = load_settings()
    gpu_name, gpu_memory = _probe_gpu()

    checks = [
        _check_command("node", "Node.js", "node", "Install Node.js so the frontend can run locally."),
        _check_command("npm", "npm.cmd", "npm.cmd", "Use the Windows Node.js installer so npm.cmd is available."),
        _check_path("local_python", "Local Python runtime", Path(settings.local_python_path), "Run scripts/bootstrap-local-runtime.ps1."),
        _check_path("local_venv", "Local backend venv", Path(settings.local_venv_python_path), "Run scripts/bootstrap-local-runtime.ps1."),
        _check_path("hf_cache", "HF cache root", Path(settings.huggingface_cache_root), "Bootstrap will create the local Hugging Face cache."),
        _check_path("sd_scripts", "sd-scripts root", Path(settings.sd_scripts_root), "Run scripts/bootstrap-local-runtime.ps1 to clone sd-scripts."),
    ]

    summary = "Root project is ready for bootstrap." if any(item.status == "missing" for item in checks) else "Local package foundation looks healthy."
    return SetupStatus(summary=summary, checks=checks, gpu_name=gpu_name, gpu_memory=gpu_memory)
