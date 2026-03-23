from __future__ import annotations

import argparse
import os
from pathlib import Path


REPO_ID = "lightx2v/Qwen-Image-Edit-2511-Lightning"
FILE_MAP = {
    (8, "fp32"): "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-fp32.safetensors",
    (8, "bf16"): "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors",
    (4, "fp32"): "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-fp32.safetensors",
    (4, "bf16"): "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download an official Qwen Edit Lightning LoRA into the repo-local model folder.")
    parser.add_argument("--steps", type=int, choices=(4, 8), default=8)
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    filename = FILE_MAP[(args.steps, args.precision)]

    project_root = Path(__file__).resolve().parents[1]
    studio_root = project_root / ".studio"
    target_dir = studio_root / "models" / "qwen_edit_loras"
    cache_root = studio_root / "cache" / "huggingface"
    target_dir.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_HOME", str(cache_root))
    os.environ.setdefault("HF_HUB_CACHE", str(cache_root))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(cache_root))

    from huggingface_hub import hf_hub_download

    target_path = target_dir / filename
    if target_path.exists():
        print(f"Already present: {target_path}")
        return 0

    downloaded = hf_hub_download(
        repo_id=REPO_ID,
        filename=filename,
        local_dir=str(target_dir),
    )

    print(f"Downloaded: {downloaded}")
    print("Recommended runtime:")
    print("  model: qwen_image_edit_2511_fp8_e4m3fn_scaled.safetensors or Qwen/Qwen-Image-Edit-2511")
    print(f"  lora : {filename}")
    print(f"  steps: {args.steps}")
    print("  guidance_scale: 1")
    print("  true_cfg_scale: 1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
