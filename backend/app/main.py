from __future__ import annotations

import logging
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import config
from .schemas import (
    AutoCaptionRequest,
    BatchCaptionRequest,
    CreateProjectRequest,
    DatasetGuidance,
    GenerateReferenceRequest,
    GenerateViewsRequest,
    ImportFolderRequest,
    ImportGeneratedRequest,
    ModelCatalog,
    ProjectRecord,
    ProjectWorkspace,
    SetupStatus,
    StudioSettings,
    TrainingStartRequest,
    TrainingStatus,
    UpdateCaptionRequest,
    UpdateProjectRequest,
    ViewTemplate,
)
from .services.guidance import dataset_guidance, view_templates
from .services.model_catalog import build_model_catalog
from .services.project_workspace import (
    auto_caption_dataset,
    batch_update_captions,
    delete_dataset_image,
    delete_ref_output,
    delete_reference_image,
    generate_reference_image,
    get_project_workspace,
    import_folder_to_dataset,
    import_generated_to_dataset,
    import_ref_outputs_to_references,
    resolve_media_file,
    run_project_generation,
    store_dataset_uploads,
    store_reference_uploads,
    update_dataset_caption,
)
from .services.projects import all_projects, create_project, delete_project, update_project
from .services.setup_doctor import collect_setup_status
from .services.training import training_service
from .runtime_logging import backend_log_path, configure_logging, fatal_log_path
from .storage import load_settings, save_settings


logger = logging.getLogger(__name__)

app = FastAPI(title="LoRA Training Studio API", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_DIST = config.PROJECT_ROOT / "dist"
FRONTEND_ASSETS = FRONTEND_DIST / "assets"
FRONTEND_INDEX = FRONTEND_DIST / "index.html"

if FRONTEND_ASSETS.exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_ASSETS)), name="frontend_assets")


@app.on_event("startup")
def startup() -> None:
    config.ensure_layout()
    settings = load_settings()
    log_path = configure_logging(settings.logs_root)
    logger.info("Backend logging initialized: log=%s fatal=%s", log_path, fatal_log_path(settings.logs_root))


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/setup/status", response_model=SetupStatus)
def setup_status() -> SetupStatus:
    return collect_setup_status()


@app.get("/api/settings", response_model=StudioSettings)
def get_settings() -> StudioSettings:
    return load_settings()


@app.put("/api/settings", response_model=StudioSettings)
def update_settings(settings: StudioSettings) -> StudioSettings:
    return save_settings(settings)


@app.get("/api/models/catalog", response_model=ModelCatalog)
def get_model_catalog() -> ModelCatalog:
    return build_model_catalog()


@app.get("/api/recommendations/dataset-guidance", response_model=DatasetGuidance)
def get_dataset_guidance() -> DatasetGuidance:
    return dataset_guidance()


@app.get("/api/templates/qwen-view-prompts", response_model=list[ViewTemplate])
def get_view_templates() -> list[ViewTemplate]:
    return view_templates()


@app.get("/api/projects", response_model=list[ProjectRecord])
def list_projects() -> list[ProjectRecord]:
    return all_projects()


@app.post("/api/projects", response_model=ProjectRecord, status_code=201)
def post_project(request: CreateProjectRequest) -> ProjectRecord:
    if not request.name.strip():
        raise HTTPException(status_code=400, detail="Project name is required.")
    return create_project(request)


@app.delete("/api/projects/{project_id}", status_code=204)
def delete_project_endpoint(project_id: str) -> None:
    try:
        delete_project(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project was not found.") from None


@app.patch("/api/projects/{project_id}", response_model=ProjectRecord)
def patch_project(project_id: str, request: UpdateProjectRequest) -> ProjectRecord:
    try:
        return update_project(project_id, request)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project was not found.") from None


@app.get("/api/projects/{project_id}", response_model=ProjectWorkspace)
def get_project(project_id: str) -> ProjectWorkspace:
    try:
        return get_project_workspace(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project was not found.") from None


@app.post("/api/projects/{project_id}/references/upload", response_model=ProjectWorkspace)
def upload_project_references(project_id: str, files: list[UploadFile] = File(...)) -> ProjectWorkspace:
    try:
        return store_reference_uploads(project_id, files)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project was not found.") from None
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post("/api/projects/{project_id}/references/generate", response_model=ProjectWorkspace)
def generate_project_reference(project_id: str, request: GenerateReferenceRequest) -> ProjectWorkspace:
    try:
        return generate_reference_image(project_id, request)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project was not found.") from None
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Reference generation failed: {error}") from error


@app.delete("/api/projects/{project_id}/references/{file_name}", response_model=ProjectWorkspace)
def delete_project_reference(project_id: str, file_name: str) -> ProjectWorkspace:
    try:
        return delete_reference_image(project_id, file_name)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Reference image was not found.") from None
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post("/api/projects/{project_id}/ref-outputs/import", response_model=ProjectWorkspace)
def import_ref_outputs(project_id: str, request: ImportGeneratedRequest) -> ProjectWorkspace:
    try:
        return import_ref_outputs_to_references(project_id, request.file_names)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project or ref output image was not found.") from None
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.delete("/api/projects/{project_id}/ref-outputs/{file_name}", response_model=ProjectWorkspace)
def delete_project_ref_output(project_id: str, file_name: str) -> ProjectWorkspace:
    try:
        return delete_ref_output(project_id, file_name)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Ref output image was not found.") from None
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.delete("/api/projects/{project_id}/dataset/{file_name}", response_model=ProjectWorkspace)
def delete_project_dataset_image(project_id: str, file_name: str) -> ProjectWorkspace:
    try:
        return delete_dataset_image(project_id, file_name)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Dataset image was not found.") from None
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post("/api/projects/{project_id}/open-folder")
def open_project_folder(project_id: str, bucket: str = "dataset") -> dict[str, str]:
    import os
    import subprocess
    try:
        project = next(item for item in all_projects() if item.id == project_id)
    except StopIteration:
        raise HTTPException(status_code=404, detail="Project was not found.") from None
    key = f"{bucket}_dir"
    folder = project.paths.get(key, project.paths.get("project_root", ""))
    if not os.path.isdir(folder):
        os.makedirs(folder, exist_ok=True)
    normalized = os.path.normpath(folder)
    subprocess.Popen(f'start "" "{normalized}"', shell=True)
    return {"path": folder}


@app.post("/api/projects/{project_id}/generate", response_model=ProjectWorkspace)
def generate_project_views(project_id: str, request: GenerateViewsRequest) -> ProjectWorkspace:
    try:
        return run_project_generation(project_id, request)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project was not found.") from None
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        settings = load_settings()
        log_hint = (
            f" 查看日志: {backend_log_path(settings.logs_root)}"
            f"；致命错误日志: {fatal_log_path(settings.logs_root)}"
        )
        logger.exception("Project view generation failed: project_id=%s", project_id)
        raise HTTPException(status_code=500, detail=f"Generation failed: {error}.{log_hint}") from error


@app.post("/api/projects/{project_id}/dataset/import-generated", response_model=ProjectWorkspace)
def import_project_generated(project_id: str, request: ImportGeneratedRequest) -> ProjectWorkspace:
    try:
        return import_generated_to_dataset(project_id, request.file_names)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project or generated image was not found.") from None
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post("/api/projects/{project_id}/dataset/upload", response_model=ProjectWorkspace)
def upload_project_dataset(project_id: str, files: list[UploadFile] = File(...)) -> ProjectWorkspace:
    try:
        return store_dataset_uploads(project_id, files)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project was not found.") from None
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post("/api/projects/{project_id}/dataset/import-folder", response_model=ProjectWorkspace)
def import_project_dataset_folder(project_id: str, request: ImportFolderRequest) -> ProjectWorkspace:
    try:
        return import_folder_to_dataset(project_id, request.folder_path)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project was not found.") from None
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.put("/api/projects/{project_id}/dataset/captions/{image_name}", response_model=ProjectWorkspace)
def save_project_dataset_caption(project_id: str, image_name: str, request: UpdateCaptionRequest) -> ProjectWorkspace:
    try:
        return update_dataset_caption(project_id, image_name, request.caption)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Dataset image was not found.") from None
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post("/api/projects/{project_id}/dataset/batch-caption", response_model=ProjectWorkspace)
def batch_caption_project_dataset(project_id: str, request: BatchCaptionRequest) -> ProjectWorkspace:
    try:
        return batch_update_captions(project_id, request)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Dataset image was not found.") from None
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post("/api/projects/{project_id}/dataset/auto-caption", response_model=ProjectWorkspace)
def auto_caption_project_dataset(project_id: str, request: AutoCaptionRequest) -> ProjectWorkspace:
    try:
        return auto_caption_dataset(project_id, request)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Dataset image was not found.") from None
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Automatic captioning failed: {error}") from error


@app.get("/api/projects/{project_id}/training/status", response_model=TrainingStatus)
def get_project_training_status(project_id: str) -> TrainingStatus:
    try:
        project = next(item for item in all_projects() if item.id == project_id)
        return training_service.get_status(project)
    except StopIteration:
        raise HTTPException(status_code=404, detail="Project was not found.") from None


@app.post("/api/projects/{project_id}/training/start", response_model=TrainingStatus)
def start_project_training(project_id: str, request: TrainingStartRequest) -> TrainingStatus:
    try:
        project = next(item for item in all_projects() if item.id == project_id)
        return training_service.start(project, request)
    except StopIteration:
        raise HTTPException(status_code=404, detail="Project was not found.") from None
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Training failed to start: {error}") from error


@app.get("/api/projects/{project_id}/media/{bucket}/{file_name:path}")
def get_project_media(
    project_id: str,
    bucket: Literal["references", "generated", "dataset", "ref_outputs"],
    file_name: str,
) -> FileResponse:
    try:
        path = resolve_media_file(project_id, bucket, file_name)
        return FileResponse(path)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Media file was not found.") from None
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


def _frontend_index_response() -> FileResponse:
    if not FRONTEND_INDEX.exists():
        raise HTTPException(status_code=404, detail="Frontend build was not found. Run npm run build.")
    return FileResponse(FRONTEND_INDEX)


@app.get("/", include_in_schema=False)
def serve_frontend_index() -> FileResponse:
    return _frontend_index_response()


@app.get("/{full_path:path}", include_in_schema=False)
def serve_frontend_routes(full_path: str) -> FileResponse:
    if full_path == "api" or full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="Not found.")
    return _frontend_index_response()
