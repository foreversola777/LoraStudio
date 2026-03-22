# AGENTS.md

This file defines the project-specific working rules for future agents operating in `D:\aigc\lora_studio`.

## Project Identity

- The real project root is `D:\aigc\lora_studio`.
- Do not treat `illustrious-lora-studio/` as the active app.
- Do not treat `Qwen3.5-Caption-WebUI-main/` as the active app.
- Those two folders are reference material only unless the user explicitly asks to modify them.

## Reference Directories

- `illustrious-lora-studio/` is a UI and workflow reference.
- `Qwen3.5-Caption-WebUI-main/` is a captioning reference.
- Read them if useful, but do not write new product code there.
- New implementation work should go in the root project unless the user says otherwise.

## Product Direction

- Product name: `Qwen LoRA Studio`
- Primary goal: a local Windows-first LoRA workflow for anime / character datasets.
- Target workflow:
  - import one or more reference images
  - generate clean white-background training images
  - caption / tag them locally
  - curate dataset
  - train with `sd-scripts`
  - keep all dependencies and caches inside the repo

## Dependency Policy

- Do not install project dependencies globally when avoidable.
- Keep Python runtime, venv, downloaded tools, model caches, and pip cache inside `.studio/`.
- Preferred locations:
  - `.studio/runtime/`
  - `.studio/cache/`
  - `.studio/tools/`
  - `.studio/projects/`
  - `.studio/models/`
  - `.studio/logs/`
  - `.studio/state/`
- Avoid writing runtime assets into the user profile, system drive, or global Python unless the user explicitly approves it.

## Generator Rules

- `Qwen/Qwen-Image-Edit-2511` is the intended generator backend.
- Treat it as a reference-image-driven editing model, not a pure prompt-only generator.
- The correct local integration path is Diffusers with `QwenImageEditPlusPipeline`.
- For Qwen Edit support, do not fake compatibility through A1111/Forge semantics if the feature is meant to be native Qwen Edit.
- Multi-image reference input is allowed and should be considered a first-class path for identity and costume consistency.

## Dataset Quality Rules

- The desired dataset style is:
  - pure white background
  - clean full-body character shots
  - clear silhouette
  - feet visible for full-body images
  - one front upper-body image set for face fidelity
- Avoid:
  - scenery
  - props
  - extra characters
  - shadows on floors
  - text / watermarks
  - cropped feet or cropped head on full-body shots
  - cluttered backgrounds

## Dataset Count Defaults

These are project defaults chosen for engineering stability, not hard official rules:

- `6` images: experiment only
- `12` images: practical minimum
- `20` images: recommended default target
- `28` images: preferred target for stronger coverage

When designing UX, validations, defaults, or docs, do not present `6` images as a production-ready recommendation.

## Prompt Template Direction

- Favor reusable structured templates instead of free-form prompting.
- Core view set should include:
  - front full body
  - left side full body
  - back full body
  - front 3/4 full body
  - dynamic full body
  - front upper body
- Expansion views can include:
  - right side full body
  - back 3/4 full body

## Training Direction

- Training backend should be `sd-scripts`.
- Assume the user wants a local packaged workflow, not a “please install these things manually to system Python” workflow.
- Generated projects should keep their own workspace folders for:
  - references
  - generated images
  - dataset
  - training configs
  - exports
  - logs

## Editing Rules For This Repo

- Put new app code in the root-level `src/`, `backend/`, and `scripts/` directories.
- Keep docs in sync with actual implementation status.
- Do not claim a feature is real if it is still mocked or only scaffolded.
- If a feature is only a skeleton, say so explicitly in code comments, docs, and user updates.

## Current Implementation State

At the time this file was written:

- The root project has a new frontend and backend scaffold.
- The root project documents realistic dataset guidance.
- A Qwen Edit service skeleton exists in `backend/app/services/qwen_image_edit.py`.
- The local bootstrap scripts exist but may not have been executed yet.
- Real end-to-end generation, captioning, and training orchestration still need further implementation and runtime verification.

## Communication Preference

- Be explicit about what is real, what is inferred, and what is still pending.
- If using online information for model behavior or deployment details, prefer official sources and reflect the actual current state.
