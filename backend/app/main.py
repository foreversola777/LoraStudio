from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import config
from .schemas import (
    BatchCaptionRequest,
    CreateProjectRequest,
    DatasetGuidance,
    GenerateReferenceRequest,
    GenerateViewsRequest,
    ImportGeneratedRequest,
    ProjectRecord,
    ProjectWorkspace,
    SetupStatus,
    StudioSettings,
    UpdateCaptionRequest,
    ViewTemplate,
)
from .services.guidance import dataset_guidance, view_templates
from .services.project_workspace import (
    batch_update_captions,
    delete_dataset_image,
    delete_reference_image,
    generate_reference_image,
    get_project_workspace,
    import_generated_to_dataset,
    resolve_media_file,
    run_project_generation,
    store_reference_uploads,
    update_dataset_caption,
)
from .services.projects import all_projects, create_project
from .services.setup_doctor import collect_setup_status
from .storage import load_settings, save_settings


app = FastAPI(title="Illustrious LoRA Training Tool API", version="0.1.0")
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
    load_settings()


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
    if not request.trigger_word.strip():
        raise HTTPException(status_code=400, detail="Trigger word is required.")
    return create_project(request)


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


@app.delete("/api/projects/{project_id}/dataset/{file_name}", response_model=ProjectWorkspace)
def delete_project_dataset_image(project_id: str, file_name: str) -> ProjectWorkspace:
    try:
        return delete_dataset_image(project_id, file_name)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Dataset image was not found.") from None
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post("/api/projects/{project_id}/generate", response_model=ProjectWorkspace)
def generate_project_views(project_id: str, request: GenerateViewsRequest) -> ProjectWorkspace:
    try:
        return run_project_generation(project_id, request)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project was not found.") from None
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Generation failed: {error}") from error


@app.post("/api/projects/{project_id}/dataset/import-generated", response_model=ProjectWorkspace)
def import_project_generated(project_id: str, request: ImportGeneratedRequest) -> ProjectWorkspace:
    try:
        return import_generated_to_dataset(project_id, request.file_names)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project or generated image was not found.") from None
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


@app.get("/api/projects/{project_id}/media/{bucket}/{file_name:path}")
def get_project_media(
    project_id: str,
    bucket: Literal["references", "generated", "dataset"],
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
