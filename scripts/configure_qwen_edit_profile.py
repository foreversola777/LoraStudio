from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.storage import load_settings, save_settings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Configure the repo-local default Qwen Edit model.")
    parser.add_argument("--model-path", required=True, help="Path to the preferred Qwen Edit base model.")
    parser.add_argument("--expect-lora-path", help="Optional LoRA path to validate and report.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model_path = Path(args.model_path).expanduser().resolve()
    if not model_path.exists():
        raise SystemExit(f"Model not found: {model_path}")

    settings = load_settings()
    saved = save_settings(settings.model_copy(update={"qwen_image_model_id": str(model_path)}))

    print("Configured default Qwen Edit model:")
    print(f"  qwen_image_model_id: {saved.qwen_image_model_id}")

    if args.expect_lora_path:
        lora_path = Path(args.expect_lora_path).expanduser().resolve()
        if lora_path.exists():
            print("Verified companion Lightning LoRA:")
            print(f"  qwen_edit_lora_path: {lora_path}")
            print("Recommended runtime:")
            print("  steps: 8")
            print("  guidance_scale: 1")
            print("  true_cfg_scale: 1")
        else:
            print(f"Warning: expected Lightning LoRA not found: {lora_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
