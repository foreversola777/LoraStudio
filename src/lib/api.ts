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
  txt2img_models_root: string;
  loras_root: string;
  embeddings_root: string;
  qwen_edit_models_root: string;
  qwen_edit_loras_root: string;
  qwen_caption_models_root: string;
  training_output_root: string;
  cache_root: string;
  logs_root: string;
  sd_scripts_root: string;
  llama_cpp_root: string;
  huggingface_cache_root: string;
  torch_cache_root: string;
  qwen_image_model_id: string;
  qwen_caption_model_id: string;
  txt2img_model_id: string;
  generator_backend: string;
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
  ref_outputs: number;
}

export interface ProjectWorkspace {
  project: ProjectRecord;
  counts: ProjectAssetCounts;
  references: MediaItem[];
  generated: MediaItem[];
  dataset: MediaItem[];
  ref_outputs: MediaItem[];
}

export interface ModelCatalogItem {
  label: string;
  path: string;
  relative_path: string;
  kind: "txt2img" | "lora" | "embedding" | "qwen_edit" | "qwen_edit_lora" | "qwen_caption";
  source: "local" | "configured";
  format: string;
  token?: string | null;
}

export interface ModelCatalogPaths {
  txt2img_models_root: string;
  loras_root: string;
  embeddings_root: string;
  qwen_edit_models_root: string;
  qwen_edit_loras_root: string;
  qwen_caption_models_root: string;
  training_output_root: string;
}

export interface ModelCatalog {
  paths: ModelCatalogPaths;
  txt2img_models: ModelCatalogItem[];
  loras: ModelCatalogItem[];
  embeddings: ModelCatalogItem[];
  qwen_edit_models: ModelCatalogItem[];
  qwen_edit_loras: ModelCatalogItem[];
  qwen_caption_models: ModelCatalogItem[];
}

export interface CreateProjectRequest {
  name: string;
  trigger_word: string;
  summary?: string;
  notes?: string;
  target_image_count?: number;
}

export interface GenerateViewsRequest {
  qwen_model_id?: string | null;
  qwen_edit_loras?: QwenEditLoraConfig[];
  qwen_edit_lora_path?: string | null;
  qwen_edit_lora_scale: number;
  negative_prompt: string;
  num_inference_steps: number;
  guidance_scale: number;
  true_cfg_scale: number;
  seed: number;
  template_ids?: string[];
}

export interface QwenEditLoraConfig {
  path: string;
  scale: number;
}

export interface LoraConfig {
  path: string;
  weight: number;
  target: "positive" | "negative";
}

export interface GenerateReferenceRequest {
  model_id?: string | null;
  prompt: string;
  negative_prompt?: string;
  width?: number;
  height?: number;
  num_inference_steps?: number;
  guidance_scale?: number;
  sampling_method?: "DPM++ 2M" | "Euler" | "Euler a" | "DDIM";
  clip_skip?: number;
  seed?: number;
  num_images?: number;
  lora_configs?: LoraConfig[];
  positive_embedding_paths?: string[];
  negative_embedding_paths?: string[];
}

export interface BatchCaptionRequest {
  image_names: string[];
  caption: string;
  mode: "replace" | "prepend" | "append" | "search_replace" | "delete";
  search?: string;
}

export interface AutoCaptionRequest {
  image_names?: string[] | null;
  model_id?: string | null;
  quantization: "none" | "4bit" | "8bit";
  system_prompt: string;
  user_prompt: string;
  temperature: number;
  top_p: number;
  max_new_tokens: number;
  image_size: number;
  batch_size: number;
  overwrite_existing: boolean;
  use_cpu: boolean;
  use_sdpa: boolean;
  disable_think: boolean;
}

export interface TrainingStartRequest {
  base_model?: string | null;
  output_dir?: string | null;
  resolution: number;
  epochs: number;
  batch_size: number;
  num_repeats: number;
  save_every_n_epochs: number;
  network_dim: number;
  network_alpha: number;
  optimizer_type: string;
  learning_rate: number;
  lr_scheduler: string;
  lr_warmup_steps: number;
  mixed_precision: "no" | "fp16" | "bf16";
  clip_skip: number;
  seed: number;
  max_token_length: number;
  min_snr_gamma: number;
  noise_offset: number;
  shuffle_caption: boolean;
  keep_tokens: number;
  train_unet_only: boolean;
  cache_latents: boolean;
  cache_latents_to_disk: boolean;
  cache_text_encoder_outputs: boolean;
  cache_text_encoder_outputs_to_disk: boolean;
  gradient_checkpointing: boolean;
  sdpa: boolean;
}

export interface TrainingStatus {
  project_id: string;
  status: "idle" | "starting" | "running" | "succeeded" | "failed";
  message?: string | null;
  command: string[];
  output_dir?: string | null;
  dataset_config_path?: string | null;
  log_path?: string | null;
  produced_files: string[];
  latest_log_lines: string[];
  started_at?: string | null;
  finished_at?: string | null;
  exit_code?: number | null;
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
  if (response.status === 204) {
    return undefined as T;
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
  getModelCatalog: () => request<ModelCatalog>("/api/models/catalog"),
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
  updateProject: (projectId: string, data: { summary?: string; notes?: string }) =>
    request<ProjectRecord>(`/api/projects/${projectId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    }),
  deleteProject: (projectId: string) =>
    request<void>(`/api/projects/${projectId}`, { method: "DELETE" }),
  openProjectFolder: (projectId: string, bucket = "dataset") =>
    request<{ path: string }>(`/api/projects/${projectId}/open-folder?bucket=${bucket}`, { method: "POST" }),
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
  importRefOutputs: (projectId: string, fileNames: string[]) =>
    request<ProjectWorkspace>(`/api/projects/${projectId}/ref-outputs/import`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ file_names: fileNames }),
    }),
  deleteRefOutput: (projectId: string, fileName: string) =>
    request<ProjectWorkspace>(`/api/projects/${projectId}/ref-outputs/${encodeURIComponent(fileName)}`, {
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
  uploadProjectDataset: (projectId: string, files: File[]) => {
    const formData = new FormData();
    files.forEach((file) => formData.append("files", file));
    return uploadRequest<ProjectWorkspace>(`/api/projects/${projectId}/dataset/upload`, formData);
  },
  importFolderToDataset: (projectId: string, folderPath: string) =>
    request<ProjectWorkspace>(`/api/projects/${projectId}/dataset/import-folder`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ folder_path: folderPath }),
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
  autoCaption: (projectId: string, payload: AutoCaptionRequest) =>
    request<ProjectWorkspace>(`/api/projects/${projectId}/dataset/auto-caption`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  deleteDatasetImage: (projectId: string, fileName: string) =>
    request<ProjectWorkspace>(`/api/projects/${projectId}/dataset/${encodeURIComponent(fileName)}`, {
      method: "DELETE",
    }),
  getTrainingStatus: (projectId: string) =>
    request<TrainingStatus>(`/api/projects/${projectId}/training/status`),
  startTraining: (projectId: string, payload: TrainingStartRequest) =>
    request<TrainingStatus>(`/api/projects/${projectId}/training/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
};
