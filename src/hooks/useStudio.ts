import { type ChangeEvent, useCallback, useEffect, useState } from "react";
import {
  api,
  type AutoCaptionRequest,
  type BatchCaptionRequest,
  type DatasetGuidance,
  type GenerateReferenceRequest,
  type GenerateViewsRequest,
  type LoraConfig,
  type ModelCatalog,
  type ProjectRecord,
  type ProjectWorkspace,
  type QwenEditLoraConfig,
  type SetupStatus,
  type StudioSettings,
  type TrainingStartRequest,
  type TrainingStatus,
  type ViewTemplate,
} from "../lib/api";

export type ViewState =
  | "reference"
  | "generation"
  | "dataset"
  | "training"
  | "completed";

const emptyDraft = { name: "", triggerWord: "", summary: "", notes: "" };

const defaultGenerationForm: GenerateViewsRequest = {
  qwen_model_id: null,
  qwen_edit_loras: [],
  qwen_edit_lora_path: null,
  qwen_edit_lora_scale: 0.9,
  negative_prompt:
    "busy background, gradient background, props, scenery, extra people, text, watermark, logo, floor shadow, cropped feet, cropped head",
  num_inference_steps: 28,
  guidance_scale: 1,
  true_cfg_scale: 3.5,
  seed: -1,
};

const defaultReferenceForm: GenerateReferenceRequest = {
  model_id: null,
  prompt: "",
  negative_prompt:
    "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, jpeg artifacts, signature, watermark, username, blurry",
  width: 1024,
  height: 1024,
  num_inference_steps: 28,
  guidance_scale: 7,
  sampling_method: "DPM++ 2M",
  clip_skip: 2,
  seed: -1,
  num_images: 1,
  lora_configs: [],
  positive_embedding_paths: [],
  negative_embedding_paths: [],
};

const defaultAutoCaptionForm: AutoCaptionRequest = {
  model_id: null,
  quantization: "none",
  system_prompt:
    "You are an anime and character dataset tagging assistant for LoRA training. Return exactly one line of comma-separated training tags. Do not write sentences, prose, explanations, markdown, numbering, or bullet points. Use short lowercase visual tags suitable for image-caption training. Describe only visible attributes. Preferred order: subject count, subject type, framing, camera angle, pose, expression, hair, eyes, outfit, accessories, body details, background. Prefer tags such as 1girl, solo, full body, upper body, front view, back view, side view, looking at viewer, white background. If an attribute is uncertain, omit it.",
  user_prompt: "Return only comma-separated training tags for this image.",
  temperature: 0,
  top_p: 0,
  max_new_tokens: 1024,
  image_size: 1024,
  batch_size: 1,
  overwrite_existing: true,
  use_cpu: false,
  use_sdpa: true,
  disable_think: true,
};

const defaultTrainingForm: TrainingStartRequest = {
  base_model: null,
  output_dir: null,
  resolution: 1024,
  epochs: 12,
  batch_size: 2,
  num_repeats: 10,
  save_every_n_epochs: 1,
  network_dim: 32,
  network_alpha: 16,
  optimizer_type: "Prodigy",
  learning_rate: 1,
  lr_scheduler: "cosine",
  lr_warmup_steps: 0,
  mixed_precision: "bf16",
  clip_skip: 2,
  seed: 42,
  max_token_length: 225,
  min_snr_gamma: 5,
  noise_offset: 0.0357,
  shuffle_caption: true,
  keep_tokens: 1,
  train_unet_only: true,
  cache_latents: true,
  cache_latents_to_disk: true,
  cache_text_encoder_outputs: true,
  cache_text_encoder_outputs_to_disk: true,
  gradient_checkpointing: true,
  sdpa: true,
};

function isSupportedQwenEditFp8Model(path: string | null | undefined) {
  return path ? /fp8/i.test(path) && !/lightning/i.test(path) : false;
}

function findPreferredQwenEditModel(catalog: ModelCatalog | null, settings: StudioSettings | null) {
  if (!catalog) {
    return settings?.qwen_image_model_id ?? null;
  }

  const configuredModel = settings?.qwen_image_model_id ?? null;
  if (isSupportedQwenEditFp8Model(configuredModel)) {
    return configuredModel;
  }

  const officialScaledFp8 = catalog.qwen_edit_models.find((item) =>
    /qwen_image_edit_2511_fp8_e4m3fn_scaled\.safetensors/i.test(item.path),
  );
  if (officialScaledFp8) {
    return officialScaledFp8.path;
  }

  const supportedFp8 = catalog.qwen_edit_models.find((item) => isSupportedQwenEditFp8Model(item.path));
  if (supportedFp8) {
    return supportedFp8.path;
  }

  return configuredModel ?? catalog.qwen_edit_models[0]?.path ?? null;
}

function findPreferredQwenEditLoras(catalog: ModelCatalog | null): QwenEditLoraConfig[] {
  if (!catalog) {
    return [];
  }
  const official8Step = catalog.qwen_edit_loras.find((item) =>
    /qwen-image-edit-2511-lightning-8steps/i.test(item.path),
  );
  if (official8Step) {
    return [{ path: official8Step.path, scale: 0.9 }];
  }
  const lightning = catalog.qwen_edit_loras.find((item) => /lightning/i.test(item.path));
  return lightning ? [{ path: lightning.path, scale: 0.9 }] : [];
}

export function useStudio() {
  const [activeView, setActiveView] = useState<ViewState>("reference");

  const [setup, setSetup] = useState<SetupStatus | null>(null);
  const [settings, setSettings] = useState<StudioSettings | null>(null);
  const [catalog, setCatalog] = useState<ModelCatalog | null>(null);
  const [guidance, setGuidance] = useState<DatasetGuidance | null>(null);
  const [viewTemplates, setViewTemplates] = useState<ViewTemplate[]>([]);

  const [projects, setProjects] = useState<ProjectRecord[]>([]);
  const [selectedProjectId, setSelectedProjectId] = useState<string | null>(null);
  const [workspace, setWorkspace] = useState<ProjectWorkspace | null>(null);
  const [draft, setDraft] = useState(emptyDraft);

  const [referenceMode, setReferenceMode] = useState<"upload" | "generate">("upload");
  const [referenceGenForm, setReferenceGenForm] = useState(defaultReferenceForm);
  const [isGeneratingReference, setIsGeneratingReference] = useState(false);
  const [selectedRefOutputNames, setSelectedRefOutputNames] = useState<string[]>([]);
  const [isImportingRefOutputs, setIsImportingRefOutputs] = useState(false);

  const [generationForm, setGenerationForm] = useState(defaultGenerationForm);
  const [selectedTemplateIds, setSelectedTemplateIds] = useState<string[]>([]);
  const [selectedGeneratedNames, setSelectedGeneratedNames] = useState<string[]>([]);

  const [captionDrafts, setCaptionDrafts] = useState<Record<string, string>>({});
  const [autoCaptionForm, setAutoCaptionForm] = useState(defaultAutoCaptionForm);
  const [isAutoCaptioning, setIsAutoCaptioning] = useState(false);

  const [trainingForm, setTrainingForm] = useState(defaultTrainingForm);
  const [trainingStatus, setTrainingStatus] = useState<TrainingStatus | null>(null);
  const [isStartingTraining, setIsStartingTraining] = useState(false);

  const [isLoading, setIsLoading] = useState(true);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const [isSavingSettings, setIsSavingSettings] = useState(false);
  const [isCreating, setIsCreating] = useState(false);
  const [isWorkspaceLoading, setIsWorkspaceLoading] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [isUploadingDataset, setIsUploadingDataset] = useState(false);
  const [isImportingFolder, setIsImportingFolder] = useState(false);
  const [isGenerating, setIsGenerating] = useState(false);
  const [isImporting, setIsImporting] = useState(false);
  const [savingCaptionName, setSavingCaptionName] = useState<string | null>(null);
  const [deletingFileName, setDeletingFileName] = useState<string | null>(null);
  const [isBatchingCaption, setIsBatchingCaption] = useState(false);

  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const [lightboxImages, setLightboxImages] = useState<{ url: string; name: string }[]>([]);
  const [lightboxIndex, setLightboxIndex] = useState<number | null>(null);

  const selectedProject = projects.find((project) => project.id === selectedProjectId) ?? null;

  const completionPercent =
    workspace && workspace.project.target_image_count > 0
      ? Math.min(100, Math.round((workspace.counts.dataset / workspace.project.target_image_count) * 100))
      : 0;

  const applyWorkspace = useCallback((next: ProjectWorkspace) => {
    setWorkspace(next);
    setProjects((current) => [next.project, ...current.filter((project) => project.id !== next.project.id)]);
  }, []);

  const clearNotices = useCallback(() => {
    setError(null);
    setNotice(null);
  }, []);

  const loadTrainingStatus = useCallback(async (projectId: string) => {
    try {
      setTrainingStatus(await api.getTrainingStatus(projectId));
    } catch (cause) {
      setTrainingStatus(null);
      setError(cause instanceof Error ? cause.message : "读取训练状态失败。");
    }
  }, []);

  const loadWorkspace = useCallback(
    async (projectId: string) => {
      setIsWorkspaceLoading(true);
      try {
        applyWorkspace(await api.getProjectWorkspace(projectId));
      } catch (cause) {
        setError(cause instanceof Error ? cause.message : "读取项目工作区失败。");
      } finally {
        setIsWorkspaceLoading(false);
      }
    },
    [applyWorkspace],
  );

  const loadAll = useCallback(async (mode: "initial" | "refresh" = "refresh") => {
    setError(null);
    mode === "initial" ? setIsLoading(true) : setIsRefreshing(true);
    try {
      const [setupStatus, savedSettings, modelCatalog, datasetGuidance, templates, existingProjects] =
        await Promise.all([
          api.getSetupStatus(),
          api.getSettings(),
          api.getModelCatalog(),
          api.getDatasetGuidance(),
          api.getViewTemplates(),
          api.listProjects(),
        ]);

      setSetup(setupStatus);
      setSettings(savedSettings);
      setCatalog(modelCatalog);
      setGuidance(datasetGuidance);
      setViewTemplates(templates);
      setProjects(existingProjects);
      setSelectedTemplateIds((current) =>
        current.length > 0 ? current : templates.filter((item) => item.category === "core").map((item) => item.id),
      );
      setSelectedProjectId((current) =>
        current && existingProjects.some((project) => project.id === current) ? current : existingProjects[0]?.id ?? null,
      );
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "初始化工作室失败。");
    } finally {
      setIsLoading(false);
      setIsRefreshing(false);
    }
  }, []);

  useEffect(() => {
    document.title = "LoRA Training Studio";
    void loadAll("initial");
  }, [loadAll]);

  useEffect(() => {
    if (!settings || !catalog) {
      return;
    }

    const preferredQwenEditModel = findPreferredQwenEditModel(catalog, settings);
    const preferredQwenEditLoras = findPreferredQwenEditLoras(catalog);

    setGenerationForm((current) =>
      current.qwen_model_id || (current.qwen_edit_loras ?? []).length > 0 || current.qwen_edit_lora_path
        ? current
        : {
            ...current,
            qwen_model_id: preferredQwenEditModel,
            qwen_edit_loras: preferredQwenEditLoras,
          },
    );
    setReferenceGenForm((current) =>
      current.model_id ? current : { ...current, model_id: settings.txt2img_model_id },
    );
    setAutoCaptionForm((current) =>
      current.model_id ? current : { ...current, model_id: settings.qwen_caption_model_id },
    );
    setTrainingForm((current) => ({
      ...current,
      base_model: current.base_model || settings.txt2img_model_id,
    }));
  }, [catalog, settings]);

  useEffect(() => {
    if (!selectedProjectId) {
      setWorkspace(null);
      setTrainingStatus(null);
      setSelectedGeneratedNames([]);
      setCaptionDrafts({});
      return;
    }
    void loadWorkspace(selectedProjectId);
    void loadTrainingStatus(selectedProjectId);
  }, [loadTrainingStatus, loadWorkspace, selectedProjectId]);

  useEffect(() => {
    if (!workspace) {
      return;
    }
    setSelectedGeneratedNames((current) => current.filter((name) => workspace.generated.some((item) => item.name === name)));
    setSelectedRefOutputNames((current) => current.filter((name) => workspace.ref_outputs.some((item) => item.name === name)));
    setCaptionDrafts(Object.fromEntries(workspace.dataset.map((item) => [item.name, item.caption])));
  }, [workspace]);

  useEffect(() => {
    if (!settings || !selectedProject) {
      return;
    }

    setTrainingForm((current) => ({
      ...current,
      base_model: current.base_model || settings.txt2img_model_id,
      output_dir: current.output_dir || `${settings.training_output_root}\\${selectedProject.slug}`,
    }));
  }, [selectedProject, settings]);

  useEffect(() => {
    if (!notice) {
      return;
    }
    const timer = window.setTimeout(() => setNotice(null), 5000);
    return () => window.clearTimeout(timer);
  }, [notice]);

  useEffect(() => {
    if (!selectedProjectId) {
      return;
    }
    if (trainingStatus?.status !== "running" && trainingStatus?.status !== "starting") {
      return;
    }

    const timer = window.setInterval(() => {
      void loadTrainingStatus(selectedProjectId);
    }, 5000);

    return () => window.clearInterval(timer);
  }, [loadTrainingStatus, selectedProjectId, trainingStatus?.status]);

  useEffect(() => {
    if (!selectedProjectId || !trainingStatus) {
      return;
    }
    if (trainingStatus.status === "succeeded") {
      void loadWorkspace(selectedProjectId);
      setActiveView("completed");
    }
  }, [loadWorkspace, selectedProjectId, trainingStatus]);

  const saveSettings = async () => {
    if (!settings) {
      return;
    }
    setIsSavingSettings(true);
    clearNotices();
    try {
      const saved = await api.saveSettings(settings);
      setSettings(saved);
      setCatalog(await api.getModelCatalog());
      setNotice("设置已保存。");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "保存设置失败。");
    } finally {
      setIsSavingSettings(false);
    }
  };

  const createProject = async () => {
    if (!draft.name.trim() || !guidance) {
      setError("请先填写项目名。");
      return;
    }
    setIsCreating(true);
    clearNotices();
    try {
      const created = await api.createProject({
        name: draft.name,
        trigger_word: draft.triggerWord,
        summary: draft.summary,
        notes: draft.notes,
        target_image_count: guidance.recommended_target,
      });
      setProjects((current) => [created, ...current.filter((project) => project.id !== created.id)]);
      setSelectedProjectId(created.id);
      setDraft(emptyDraft);
      setNotice(`项目“${created.name}”已创建。`);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "创建项目失败。");
    } finally {
      setIsCreating(false);
    }
  };

  const [isDeletingProject, setIsDeletingProject] = useState(false);

  const deleteProject = async (projectId: string) => {
    setIsDeletingProject(true);
    clearNotices();
    try {
      await api.deleteProject(projectId);
      setProjects((current) => current.filter((p) => p.id !== projectId));
      if (selectedProjectId === projectId) {
        setSelectedProjectId(null);
        setWorkspace(null);
      }
      setNotice("项目已删除。");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "删除项目失败。");
    } finally {
      setIsDeletingProject(false);
    }
  };

  const updateProject = async (projectId: string, data: { summary?: string; notes?: string }) => {
    try {
      const updated = await api.updateProject(projectId, data);
      setProjects((current) => current.map((p) => (p.id === updated.id ? updated : p)));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "更新项目失败。");
    }
  };

  const uploadReferences = async (event: ChangeEvent<HTMLInputElement>) => {
    const files: File[] = [];
    const list = event.target.files;
    if (list) {
      for (let index = 0; index < list.length; index += 1) {
        const file = list.item(index);
        if (file) {
          files.push(file);
        }
      }
    }
    event.target.value = "";

    if (!selectedProjectId || files.length === 0) {
      return;
    }

    setIsUploading(true);
    clearNotices();
    try {
      applyWorkspace(await api.uploadProjectReferences(selectedProjectId, files));
      setNotice(`已上传 ${files.length} 张参考图。`);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "上传参考图失败。");
    } finally {
      setIsUploading(false);
    }
  };

  const generateReference = async () => {
    if (!selectedProjectId || !referenceGenForm.prompt.trim()) {
      return;
    }
    setIsGeneratingReference(true);
    clearNotices();
    try {
      applyWorkspace(await api.generateReference(selectedProjectId, referenceGenForm));
      setNotice("参考图已生成。");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "生成参考图失败。");
    } finally {
      setIsGeneratingReference(false);
    }
  };

  const deleteReference = async (fileName: string) => {
    if (!selectedProjectId) {
      return;
    }
    setDeletingFileName(fileName);
    clearNotices();
    try {
      applyWorkspace(await api.deleteReference(selectedProjectId, fileName));
      setNotice(`已删除参考图 ${fileName}。`);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "删除参考图失败。");
    } finally {
      setDeletingFileName(null);
    }
  };

  const importRefOutputs = async () => {
    if (!selectedProjectId || selectedRefOutputNames.length === 0) {
      return;
    }
    setIsImportingRefOutputs(true);
    clearNotices();
    try {
      applyWorkspace(await api.importRefOutputs(selectedProjectId, selectedRefOutputNames));
      setSelectedRefOutputNames([]);
      setNotice("已将选中的生成图导入为参考图。");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "导入参考图失败。");
    } finally {
      setIsImportingRefOutputs(false);
    }
  };

  const deleteRefOutput = async (fileName: string) => {
    if (!selectedProjectId) {
      return;
    }
    setDeletingFileName(fileName);
    clearNotices();
    try {
      applyWorkspace(await api.deleteRefOutput(selectedProjectId, fileName));
      setSelectedRefOutputNames((current) => current.filter((n) => n !== fileName));
      setNotice(`已删除生成图 ${fileName}。`);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "删除生成图失败。");
    } finally {
      setDeletingFileName(null);
    }
  };

  const toggleRefOutputSelection = (name: string) => {
    setSelectedRefOutputNames((current) =>
      current.includes(name) ? current.filter((item) => item !== name) : [...current, name],
    );
  };

  const selectAllRefOutputs = () => {
    if (!workspace) {
      return;
    }
    setSelectedRefOutputNames(workspace.ref_outputs.map((item) => item.name));
  };

  const clearRefOutputSelection = () => {
    setSelectedRefOutputNames([]);
  };

  const deleteDatasetImage = async (fileName: string) => {
    if (!selectedProjectId) {
      return;
    }
    setDeletingFileName(fileName);
    clearNotices();
    try {
      applyWorkspace(await api.deleteDatasetImage(selectedProjectId, fileName));
      setNotice(`已删除数据集图片 ${fileName}。`);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "删除数据集图片失败。");
    } finally {
      setDeletingFileName(null);
    }
  };

  const removeDatasetImageFromView = (fileNames: string | string[]) => {
    const names = Array.isArray(fileNames) ? fileNames : [fileNames];
    if (names.length === 0) return;
    const nameSet = new Set(names);
    setWorkspace((current) => {
      if (!current) return current;
      const filtered = current.dataset.filter((item) => !nameSet.has(item.name));
      return {
        ...current,
        dataset: filtered,
        counts: { ...current.counts, dataset: filtered.length },
      };
    });
  };

  const refreshWorkspace = async () => {
    if (!selectedProjectId) return;
    await loadWorkspace(selectedProjectId);
  };

  const openProjectFolder = async (bucket = "dataset") => {
    if (!selectedProjectId) return;
    try {
      await api.openProjectFolder(selectedProjectId, bucket);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "打开文件夹失败。");
    }
  };

  const uploadDatasetImages = async (event: ChangeEvent<HTMLInputElement>) => {
    const files: File[] = [];
    const list = event.target.files;
    if (list) {
      for (let index = 0; index < list.length; index += 1) {
        const file = list.item(index);
        if (file) {
          files.push(file);
        }
      }
    }
    event.target.value = "";

    if (!selectedProjectId || files.length === 0) {
      return;
    }

    setIsUploadingDataset(true);
    clearNotices();
    try {
      const updated = await api.uploadProjectDataset(selectedProjectId, files);
      applyWorkspace(updated);
      setNotice(`已导入 ${files.length} 张外部图片到数据集。`);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "导入外部图片失败。");
    } finally {
      setIsUploadingDataset(false);
    }
  };

  const importDatasetFolder = async (folderPath: string) => {
    if (!selectedProjectId || !folderPath.trim()) {
      return;
    }
    setIsImportingFolder(true);
    clearNotices();
    try {
      const updated = await api.importFolderToDataset(selectedProjectId, folderPath.trim());
      applyWorkspace(updated);
      setNotice(`已从文件夹导入 ${updated.counts.dataset} 张图片到数据集。`);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "从文件夹导入数据集失败。");
    } finally {
      setIsImportingFolder(false);
    }
  };

  const generate = async () => {
    if (!selectedProjectId) {
      return;
    }
    setIsGenerating(true);
    clearNotices();
    try {
      const payload: GenerateViewsRequest = {
        ...generationForm,
        template_ids: selectedTemplateIds.length > 0 ? selectedTemplateIds : undefined,
      };
      const updated = await api.generateProjectViews(selectedProjectId, payload);
      applyWorkspace(updated);
      setSelectedGeneratedNames([]);
      setNotice(`已生成 ${updated.generated.length} 张视图。`);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "生成视图失败。");
    } finally {
      setIsGenerating(false);
    }
  };

  const importSelected = async () => {
    if (!selectedProjectId || selectedGeneratedNames.length === 0) {
      return;
    }
    setIsImporting(true);
    clearNotices();
    try {
      const updated = await api.importGeneratedToDataset(selectedProjectId, selectedGeneratedNames);
      applyWorkspace(updated);
      setSelectedGeneratedNames([]);
      setNotice(`已导入 ${updated.counts.dataset} 张数据集图片。`);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "导入数据集失败。");
    } finally {
      setIsImporting(false);
    }
  };

  const saveCaption = async (imageName: string) => {
    if (!selectedProjectId) {
      return;
    }
    setSavingCaptionName(imageName);
    clearNotices();
    try {
      const caption = captionDrafts[imageName] ?? "";
      await api.saveDatasetCaption(selectedProjectId, imageName, caption);
      // Update locally instead of replacing entire workspace
      setWorkspace((current) => {
        if (!current) return current;
        return {
          ...current,
          dataset: current.dataset.map((item) =>
            item.name === imageName ? { ...item, caption } : item,
          ),
        };
      });
      setNotice(`已保存 ${imageName} 的 caption。`);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "保存 caption 失败。");
    } finally {
      setSavingCaptionName(null);
    }
  };

  const batchCaption = async (payload: Omit<BatchCaptionRequest, "image_names">, imageNames?: string[]) => {
    if (!selectedProjectId || !workspace) {
      return;
    }
    setIsBatchingCaption(true);
    clearNotices();
    try {
      const names = imageNames ?? workspace.dataset.map((item) => item.name);
      applyWorkspace(await api.batchCaption(selectedProjectId, { ...payload, image_names: names }));
      setNotice(`已批量更新 ${names.length} 张图片的 caption。`);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "批量更新 caption 失败。");
    } finally {
      setIsBatchingCaption(false);
    }
  };

  const autoCaption = async (imageNames?: string[]) => {
    if (!selectedProjectId) {
      return;
    }
    setIsAutoCaptioning(true);
    clearNotices();
    try {
      applyWorkspace(
        await api.autoCaption(selectedProjectId, {
          ...autoCaptionForm,
          image_names: imageNames && imageNames.length > 0 ? imageNames : undefined,
        }),
      );
      setNotice("自动打标已完成。");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "自动打标失败。");
    } finally {
      setIsAutoCaptioning(false);
    }
  };

  const startTraining = async () => {
    if (!selectedProjectId) {
      return;
    }
    setIsStartingTraining(true);
    clearNotices();
    try {
      const status = await api.startTraining(selectedProjectId, trainingForm);
      setTrainingStatus(status);
      setActiveView("training");
      setNotice("训练任务已启动。");
      await loadWorkspace(selectedProjectId);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "启动训练失败。");
    } finally {
      setIsStartingTraining(false);
    }
  };

  const toggleGeneratedSelection = (name: string) => {
    setSelectedGeneratedNames((current) =>
      current.includes(name) ? current.filter((item) => item !== name) : [...current, name],
    );
  };

  const selectAllGenerated = () => {
    if (!workspace) {
      return;
    }
    setSelectedGeneratedNames(workspace.generated.map((item) => item.name));
  };

  const clearGeneratedSelection = () => {
    setSelectedGeneratedNames([]);
  };

  const openLightbox = (images: { url: string; name: string }[], index: number) => {
    setLightboxImages(images);
    setLightboxIndex(index);
  };

  const closeLightbox = () => {
    setLightboxIndex(null);
    setLightboxImages([]);
  };

  return {
    activeView,
    setActiveView,
    setup,
    settings,
    setSettings,
    catalog,
    guidance,
    viewTemplates,
    projects,
    selectedProjectId,
    setSelectedProjectId,
    selectedProject,
    workspace,
    draft,
    setDraft,
    completionPercent,
    referenceMode,
    setReferenceMode,
    referenceGenForm,
    setReferenceGenForm,
    isGeneratingReference,
    selectedRefOutputNames,
    isImportingRefOutputs,
    toggleRefOutputSelection,
    selectAllRefOutputs,
    clearRefOutputSelection,
    importRefOutputs,
    deleteRefOutput,
    generationForm,
    setGenerationForm,
    selectedTemplateIds,
    setSelectedTemplateIds,
    selectedGeneratedNames,
    toggleGeneratedSelection,
    selectAllGenerated,
    clearGeneratedSelection,
    captionDrafts,
    setCaptionDrafts,
    autoCaptionForm,
    setAutoCaptionForm,
    trainingForm,
    setTrainingForm,
    trainingStatus,
    isLoading,
    isRefreshing,
    isSavingSettings,
    isCreating,
    isWorkspaceLoading,
    isUploading,
    isUploadingDataset,
    isImportingFolder,
    isGenerating,
    isImporting,
    isAutoCaptioning,
    isStartingTraining,
    savingCaptionName,
    deletingFileName,
    isBatchingCaption,
    error,
    notice,
    setError,
    setNotice,
    clearNotices,
    lightboxImages,
    lightboxIndex,
    setLightboxIndex,
    openLightbox,
    closeLightbox,
    loadAll,
    saveSettings,
    createProject,
    deleteProject,
    updateProject,
    isDeletingProject,
    uploadReferences,
    generateReference,
    deleteReference,
    deleteDatasetImage,
    removeDatasetImageFromView,
    refreshWorkspace,
    openProjectFolder,
    uploadDatasetImages,
    importDatasetFolder,
    generate,
    importSelected,
    saveCaption,
    batchCaption,
    autoCaption,
    startTraining,
  };
}

export type StudioStore = ReturnType<typeof useStudio>;
