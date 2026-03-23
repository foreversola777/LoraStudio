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
- Qwen Edit LoRAs: `.studio/models/qwen_edit_loras/`
- Qwen caption models: `.studio/models/qwen_caption/`
- Trained LoRA outputs: `.studio/models/trained_loras/`

You can place different versions and quantized variants in these folders. The UI reads them from the model catalog endpoint and exposes them as dropdown options.

## Runtime Logs

- Backend runtime log: `.studio/logs/backend.log`
- Fatal crash / native fault log: `.studio/logs/backend-fatal.log`

Qwen Edit generation failures now write model, template, parameter, and output-directory context into the backend log so you can inspect what the last run was doing before it failed.

## Verified Qwen Edit FP8 Flow

对于 `Qwen-Image-Edit-2511`，当前项目里对齐官方资料、并在本仓库实现成默认优先路径的 FP8 规范流程是：

1. FP8 基础模型使用 `lightx2v/Qwen-Image-Edit-2511-Lightning` 仓库里的
   `qwen_image_edit_2511_fp8_e4m3fn_scaled.safetensors`
2. Lightning 加速使用同仓库的 LoRA 文件
   `Qwen-Image-Edit-2511-Lightning-8steps-V1.0-fp32.safetensors`
3. 基础 FP8 模型放到 `.studio/models/qwen_edit/`
4. Lightning LoRA 放到 `.studio/models/qwen_edit_loras/`
5. 运行时使用 `8 steps / guidance 1 / true_cfg_scale 1`

当前原生 Diffusers 后端不会把 fused scaled FP8 Lightning 单文件当作稳定支持路径；请不要直接把
`qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_8steps_v1.0.safetensors` 当成 Qwen Edit 模型来跑本地生成。
如果你要继续使用那个 fused 文件，请改走 LightX2V 路线，而不是本项目当前的原生 Diffusers 后端。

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
  - 官方 scaled FP8 base 单文件 `.safetensors`（如 `qwen_image_edit_2511_fp8_e4m3fn_scaled.safetensors`）
  - 其他非 fused 的 FP8 单文件 `.safetensors`
  - GGUF 单文件 `.gguf`（如 `Qwen-Image-Edit-2511-Q4_K_M.gguf`）
  - 编辑专用 LoRA：放到 `.studio/models/qwen_edit_loras/`
  - configured model ID fallback
  - 自动 CPU offload 适配 24GB VRAM
  - Lightning 推荐使用 4 / 8 steps，`true_cfg_scale=1.0`
  - `Qwen-Image-Lightning` 文生图 LoRA 不会直接挂到当前 Qwen Edit 工作流；Edit 模式请使用 `Qwen-Image-Edit-2511-Lightning` 兼容 LoRA
  - `fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA` 会自动注入官方推荐的 `<sks> [azimuth] [elevation] [distance]` camera prompt
  - fused scaled FP8 Lightning 单文件会被目录扫描隐藏，并在后端直接拒绝加载
- Qwen captioning:
  - Qwen3.5-4B（原生多模态视觉语言模型）
  - local Transformers-compatible model directories（含 AWQ / GPTQ 自动识别）
  - local GGUF caption models via `llama.cpp` (`model.gguf` + matching `mmproj*.gguf`)
  - configured model ID fallback
  - runtime quantization options for Transformers loading: `none`, `4bit`, `8bit`
  - 默认输出逗号分隔训练标签，不走自然语言描述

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

下载官方 8 步 Qwen Edit Lightning LoRA：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\download-qwen-edit-2511-lightning-8step.ps1
```

下载官方 scaled FP8 base：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\download-qwen-edit-2511-official-fp8-base.ps1
```

一键配置官方 FP8 + 8-step Lightning 路线：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup-qwen-edit-2511-fp8-8step.ps1
```

## 功能状态

已实现：

- 本地模型目录扫描
- 文生图参考图生成（模型 / 独立 LoRA 权重 / embeddings / 采样器 / clip skip / 批量生成）
- 生成输出画廊浏览与选择导入
- Qwen Edit 视图生成（支持 FP8 / GGUF 预量化模型 + CPU offload）
- Qwen Edit Lightning LoRA 加速识别（8-step LoRA 会自动套用推荐 steps / CFG）
- Qwen Edit 支持同时挂载多个编辑 LoRA（例如 Lightning + Multiple Angles）
- 官方 scaled FP8 base 优先选择与低峰值流式加载
- Qwen Edit Multiple Angles LoRA 接入（独立目录扫描、运行时 LoRA 加载、模板自动转官方 `<sks> [azimuth] [elevation] [distance]` camera prompt）
- Qwen Edit 运行时会为每个模板输出实际 prompt / negative prompt / steps / CFG / LoRA / seed 到后台与 `logs/backend.log`
- Qwen3.5-4B 自动打标（支持 AWQ / GPTQ / GGUF 预量化模型）
  - Transformers 目录模型：直接通过 Hugging Face Transformers 加载
  - GGUF 模型：通过本地 `llama-server` + OpenAI 兼容 `/v1/chat/completions` 调用，要求同目录存在匹配的 `mmproj*.gguf`
  - 输出会统一清洗成训练用标签 caption（comma-separated tags）
- sd-scripts LoRA 训练（参数针对 RTX 4090 优化）

依赖本地环境：

- 推理需要将兼容模型放入上述模型目录
- 4bit / 8bit 打标需要 GPU + bitsandbytes 兼容环境
- 生成和训练速度取决于已安装的 CUDA / PyTorch 环境
