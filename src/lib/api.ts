export interface SetupCheck {
  key: string;
  label: string;
  status: "ok" | "warning" | "missing";
  message: string;
  path?: string | null;
  action?: string | null;
}

export interface SetupStatus {
  checked_at: string;
  summary: string;
  dependency_policy: string;
  checks: SetupCheck[];
  gpu_name?: string | null;
  gpu_memory?: string | null;
}

export interface StudioSettings {
  studio_root: string;
  runtime_root: string;
  local_python_path: string;
  local_venv_python_path: string;
  projects_root: string;
  models_root: string;
  cache_root: string;
  logs_root: string;
  sd_scripts_root: string;
  huggingface_cache_root: string;
  torch_cache_root: string;
  qwen_image_model_id: string;
  qwen_caption_model_id: string;
  txt2img_model_id: string;
  generator_backend: "qwen_image_edit_2511";
  created_at: string;
  updated_at: string;
}

export interface DatasetGuidance {
  minimum_experiment: number;
  practical_minimum: number;
  recommended_target: number;
  preferred_target: number;
  rationale: string;
  source_notes: string[];
}

export interface ViewTemplate {
  id: string;
  label: string;
  category: "core" | "pose" | "close_up" | "expression" | "detail";
  shot_type: "full_body" | "upper_body" | "close_up" | "detail";
  prompt: string;
}

export interface ProjectRecord {
  id: string;
  name: string;
  slug: string;
  trigger_word: string;
  summary: string;
  notes: string;
  target_image_count: number;
  status: "draft" | "dataset" | "training" | "completed";
  paths: Record<string, string>;
  created_at: string;
  updated_at: string;
}

export interface MediaItem {
  name: string;
  bucket: "references" | "generated" | "dataset";
  url: string;
  size_bytes: number;
  modified_at: string;
  caption: string;
}

export interface ProjectAssetCounts {
  references: number;
  generated: number;
  dataset: number;
}

export interface ProjectWorkspace {
  project: ProjectRecord;
  counts: ProjectAssetCounts;
  references: MediaItem[];
  generated: MediaItem[];
  dataset: MediaItem[];
}

export interface CreateProjectRequest {
  name: string;
  trigger_word: string;
  summary?: string;
  notes?: string;
  target_image_count?: number;
}

export interface GenerateViewsRequest {
  negative_prompt: string;
  num_inference_steps: number;
  guidance_scale: number;
  true_cfg_scale: number;
  template_ids?: string[];
}

export interface GenerateReferenceRequest {
  prompt: string;
  negative_prompt?: string;
  width?: number;
  height?: number;
  num_inference_steps?: number;
  guidance_scale?: number;
  seed?: number;
}

export interface BatchCaptionRequest {
  image_names: string[];
  caption: string;
  mode: "replace" | "prepend" | "append";
}

const apiBase = (import.meta.env.VITE_BACKEND_URL || "").replace(/\/$/, "");

async function readErrorMessage(response: Response): Promise<string> {
  const text = await response.text();
  if (!text) {
    return `Request failed with status ${response.status}`;
  }

  try {
    const payload = JSON.parse(text) as { detail?: string | string[] | { msg?: string }[] };
    if (typeof payload.detail === "string") {
      return payload.detail;
    }
    if (Array.isArray(payload.detail)) {
      return payload.detail
        .map((item) => (typeof item === "string" ? item : item?.msg))
        .filter(Boolean)
        .join(" / ");
    }
  } catch {
    return text;
  }

  return text;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${apiBase}${path}`, init);
  if (!response.ok) {
    throw new Error(await readErrorMessage(response));
  }
  return response.json() as Promise<T>;
}

async function uploadRequest<T>(path: string, formData: FormData): Promise<T> {
  const response = await fetch(`${apiBase}${path}`, {
    method: "POST",
    body: formData,
  });
  if (!response.ok) {
    throw new Error(await readErrorMessage(response));
  }
  return response.json() as Promise<T>;
}

export const api = {
  getSetupStatus: () => request<SetupStatus>("/api/setup/status"),
  getSettings: () => request<StudioSettings>("/api/settings"),
  saveSettings: (settings: StudioSettings) =>
    request<StudioSettings>("/api/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(settings),
    }),
  getDatasetGuidance: () => request<DatasetGuidance>("/api/recommendations/dataset-guidance"),
  getViewTemplates: () => request<ViewTemplate[]>("/api/templates/qwen-view-prompts"),
  listProjects: () => request<ProjectRecord[]>("/api/projects"),
  getProjectWorkspace: (projectId: string) => request<ProjectWorkspace>(`/api/projects/${projectId}`),
  createProject: (payload: CreateProjectRequest) =>
    request<ProjectRecord>("/api/projects", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  uploadProjectReferences: (projectId: string, files: File[]) => {
    const formData = new FormData();
    files.forEach((file) => formData.append("files", file));
    return uploadRequest<ProjectWorkspace>(`/api/projects/${projectId}/references/upload`, formData);
  },
  generateReference: (projectId: string, payload: GenerateReferenceRequest) =>
    request<ProjectWorkspace>(`/api/projects/${projectId}/references/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  deleteReference: (projectId: string, fileName: string) =>
    request<ProjectWorkspace>(`/api/projects/${projectId}/references/${encodeURIComponent(fileName)}`, {
      method: "DELETE",
    }),
  generateProjectViews: (projectId: string, payload: GenerateViewsRequest) =>
    request<ProjectWorkspace>(`/api/projects/${projectId}/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  importGeneratedToDataset: (projectId: string, fileNames: string[]) =>
    request<ProjectWorkspace>(`/api/projects/${projectId}/dataset/import-generated`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ file_names: fileNames }),
    }),
  saveDatasetCaption: (projectId: string, imageName: string, caption: string) =>
    request<ProjectWorkspace>(`/api/projects/${projectId}/dataset/captions/${encodeURIComponent(imageName)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ caption }),
    }),
  batchCaption: (projectId: string, payload: BatchCaptionRequest) =>
    request<ProjectWorkspace>(`/api/projects/${projectId}/dataset/batch-caption`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  deleteDatasetImage: (projectId: string, fileName: string) =>
    request<ProjectWorkspace>(`/api/projects/${projectId}/dataset/${encodeURIComponent(fileName)}`, {
      method: "DELETE",
    }),
};
