# Qwen LoRA Studio

本项目是这个仓库的主应用。下面的目录仅供参考，不是活跃产品：

- `illustrious-lora-studio/`
- `Qwen3.5-Caption-WebUI-main/`

## Current Scope

The app is aimed at a local Windows-first LoRA workflow for anime / character datasets:

1. Create a project.
2. Upload reference images or generate them from a local text-to-image model.
3. Use Qwen Edit to generate white-background training views.
4. Select generated images into the dataset.
5. Edit captions manually or auto-caption with a local Qwen vision-language model.
6. 启动 `sd-scripts` SDXL LoRA 训练。

## Local Model Folders

The app now scans these folders automatically:

- Text-to-image models: `.studio/models/txt2img/`
- LoRA files: `.studio/models/loras/`
- Embeddings / textual inversion: `.studio/models/embeddings/`
- Qwen Edit models: `.studio/models/qwen_edit/`
- Qwen caption models: `.studio/models/qwen_caption/`
- Trained LoRA outputs: `.studio/models/trained_loras/`

You can place different versions and quantized variants in these folders. The UI reads them from the model catalog endpoint and exposes them as dropdown options.

## Supported Model Loading

- Text-to-image:
  - local Diffusers directories
  - local single-file checkpoints such as `.safetensors` / `.ckpt`
  - a configured remote Hugging Face model ID fallback
- LoRA:
  - local adapter files from `.studio/models/loras/`
- Embeddings:
  - local textual inversion files from `.studio/models/embeddings/`
- Qwen Edit:
  - local Diffusers model directories
  - FP8 单文件 `.safetensors`（如 `Qwen-Image-Edit-2511-FP8`）
  - GGUF 单文件 `.gguf`（如 `Qwen-Image-Edit-2511-Q4_K_M.gguf`）
  - configured model ID fallback
  - 自动 CPU offload 适配 24GB VRAM
- Qwen captioning:
  - Qwen3.5-4B（原生多模态视觉语言模型）
  - local Transformers-compatible model directories（含 AWQ / GPTQ 自动识别）
  - local GGUF caption models via `llama.cpp` (`model.gguf` + matching `mmproj*.gguf`)
  - configured model ID fallback
  - runtime quantization options for Transformers loading: `none`, `4bit`, `8bit`

## Training Notes

训练页面调用本地 `sd-scripts/sdxl_train_network.py`，默认参数针对 RTX 4090 (24GB) 优化：

- Prodigy optimizer / cosine scheduler / bf16 mixed precision
- batch_size=2 / network_dim=32 / network_alpha=16
- min_snr_gamma=5 / noise_offset=0.0357 / clip_skip=2
- SDPA / gradient checkpointing / cache latents to disk

训练过程中可查看：

- 执行命令
- dataset config 路径
- 日志文件
- 实时训练日志
- 导出的 `.safetensors` 文件

bootstrap 脚本会安装 `sd-scripts` 依赖到 `.studio/runtime/venv/`。
bootstrap 脚本还会把本地 `llama.cpp` 运行时安装到 `.studio/tools/llama.cpp/`，供 GGUF 打标使用。

## Bootstrap

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\bootstrap-local-runtime.ps1
```

## Run

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run-local-studio.ps1
```

## 功能状态

已实现：

- 本地模型目录扫描
- 文生图参考图生成（模型 / 独立 LoRA 权重 / embeddings / 采样器 / clip skip / 批量生成）
- 生成输出画廊浏览与选择导入
- Qwen Edit 视图生成（支持 FP8 / GGUF 预量化模型 + CPU offload）
- Qwen3.5-4B 自动打标（支持 AWQ / GPTQ / GGUF 预量化模型）
  - Transformers 目录模型：直接通过 Hugging Face Transformers 加载
  - GGUF 模型：通过本地 `llama-server` + OpenAI 兼容 `/v1/chat/completions` 调用，要求同目录存在匹配的 `mmproj*.gguf`
- sd-scripts LoRA 训练（参数针对 RTX 4090 优化）

依赖本地环境：

- 推理需要将兼容模型放入上述模型目录
- 4bit / 8bit 打标需要 GPU + bitsandbytes 兼容环境
- 生成和训练速度取决于已安装的 CUDA / PyTorch 环境
