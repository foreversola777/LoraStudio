from __future__ import annotations

import os
from pathlib import Path


REPO_ID = "lightx2v/Qwen-Image-Edit-2511-Lightning"
FILENAME = "qwen_image_edit_2511_fp8_e4m3fn_scaled.safetensors"


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    studio_root = project_root / ".studio"
    target_dir = studio_root / "models" / "qwen_edit"
    cache_root = studio_root / "cache" / "huggingface"
    target_dir.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_HOME", str(cache_root))
    os.environ.setdefault("HF_HUB_CACHE", str(cache_root))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(cache_root))

    from huggingface_hub import hf_hub_download

    target_path = target_dir / FILENAME
    if target_path.exists():
        print(f"Already present: {target_path}")
        return 0

    downloaded = hf_hub_download(
        repo_id=REPO_ID,
        filename=FILENAME,
        local_dir=str(target_dir),
    )

    print(f"Downloaded: {downloaded}")
    print("Verified FP8 base for local Diffusers flow:")
    print(f"  model: {FILENAME}")
    print("  pair with: Qwen-Image-Edit-2511-Lightning-8steps-V1.0-fp32.safetensors")
    print("  steps: 8")
    print("  guidance_scale: 1")
    print("  true_cfg_scale: 1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
