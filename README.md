# Illustrious LoRA 训练工具

This root project is the actual local app in this repository. The user-facing product is now positioned as an Illustrious character LoRA training tool, while `Qwen/Qwen-Image-Edit-2511` remains the internal white-background generation backend.

The following folders are reference material only and are intentionally ignored by Git:

- `illustrious-lora-studio/`
- `Qwen3.5-Caption-WebUI-main/`

## Product direction

- Generator: `Qwen/Qwen-Image-Edit-2511`
- Captioning: local Qwen vision-language model
- Training: `sd-scripts`
- Dependency policy: Python runtime, venv, tools, and caches stay inside `.studio/`

`Qwen-Image-Edit-2511` is treated here as a reference-image editing model. The official materials show image input and even multi-image input, so this root project assumes one or more reference images rather than pure prompt-only generation.

## Reality check on dataset size

This project does **not** treat 6 images as a production-ready target for a clean anime character LoRA.

- `6 images`: experiment only
- `12 images`: practical minimum
- `18-24 images`: recommended target
- `24-36 images`: preferred when back view, accessories, and upper-body fidelity matter

There is no single official source that says "character LoRA must use exactly N images". The numbers above are engineering defaults chosen for stability.

## Sources

- Qwen model card: [Qwen/Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)
- Diffusers Qwen image docs: [QwenImage pipelines](https://huggingface.co/docs/diffusers/en/api/pipelines/qwenimage)
- Diffusers local loading docs: [DiffusionPipeline loading](https://huggingface.co/docs/diffusers/main/en/using-diffusers/loading)
- Official training stack: [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts)

## Bootstrap

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\bootstrap-local-runtime.ps1
```

## Run

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run-local-studio.ps1
```

If `dist/` exists, the backend serves the built browser UI directly on `http://127.0.0.1:7861`.
If `dist/` does not exist yet, the script falls back to the Vite frontend dev server on `http://127.0.0.1:3000`.

## Double-click launch

For normal use, you do not need to type commands manually:

- double-click `Illustrious LoRA Training Tool.lnk`
- or run `启动 Illustrious LoRA 训练工具.cmd`
- the launcher bootstraps the local runtime on first launch if needed
- it starts the studio and opens the browser when the app is ready

If you need an explicit shutdown helper, run `停止 Illustrious LoRA 训练工具.cmd`.

## Current browser MVP

The root project now has a browser-usable workflow surface:

- setup doctor and editable local settings
- project creation inside `.studio/projects/`
- reference image upload from the web UI
- Qwen Edit generation trigger from the web UI
- generated image review and manual selection into `dataset/`
- manual dataset caption editing from the web UI

## Still pending

These parts are not done yet and should not be treated as finished:

- local automatic caption inference with a Qwen vision-language model
- `sd-scripts` training launch and progress tracking from the web UI
- end-to-end runtime verification on a bootstrapped local `.studio/` install
