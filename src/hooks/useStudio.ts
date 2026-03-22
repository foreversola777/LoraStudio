import { type ChangeEvent, useCallback, useEffect, useState } from "react";
import {
  api,
  type BatchCaptionRequest,
  type DatasetGuidance,
  type GenerateReferenceRequest,
  type GenerateViewsRequest,
  type ProjectRecord,
  type ProjectWorkspace,
  type SetupStatus,
  type StudioSettings,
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
  negative_prompt:
    "busy background, gradient background, props, scenery, extra people, text, watermark, logo, floor shadow, cropped feet, cropped head",
  num_inference_steps: 36,
  guidance_scale: 1,
  true_cfg_scale: 4,
};

const defaultRefGenForm: GenerateReferenceRequest = {
  prompt: "",
  negative_prompt:
    "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, jpeg artifacts, signature, watermark, username, blurry",
  width: 1024,
  height: 1024,
  num_inference_steps: 28,
  guidance_scale: 7.0,
  seed: -1,
};

export function useStudio() {
  /* ── view ────────────────────────────────────────── */
  const [activeView, setActiveView] = useState<ViewState>("reference");

  /* ── global data ─────────────────────────────────── */
  const [setup, setSetup] = useState<SetupStatus | null>(null);
  const [settings, setSettings] = useState<StudioSettings | null>(null);
  const [guidance, setGuidance] = useState<DatasetGuidance | null>(null);
  const [viewTemplates, setViewTemplates] = useState<ViewTemplate[]>([]);

  /* ── project ─────────────────────────────────────── */
  const [projects, setProjects] = useState<ProjectRecord[]>([]);
  const [selectedProjectId, setSelectedProjectId] = useState<string | null>(null);
  const [workspace, setWorkspace] = useState<ProjectWorkspace | null>(null);
  const [draft, setDraft] = useState(emptyDraft);

  /* ── reference generation ────────────────────────── */
  const [referenceMode, setReferenceMode] = useState<"upload" | "generate">("upload");
  const [referenceGenForm, setReferenceGenForm] = useState(defaultRefGenForm);
  const [isGeneratingReference, setIsGeneratingReference] = useState(false);

  /* ── view generation ─────────────────────────────── */
  const [generationForm, setGenerationForm] = useState(defaultGenerationForm);
  const [selectedTemplateIds, setSelectedTemplateIds] = useState<string[]>([]);
  const [selectedGeneratedNames, setSelectedGeneratedNames] = useState<string[]>([]);

  /* ── dataset captions ────────────────────────────── */
  const [captionDrafts, setCaptionDrafts] = useState<Record<string, string>>({});

  /* ── loading flags ───────────────────────────────── */
  const [isLoading, setIsLoading] = useState(true);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const [isSavingSettings, setIsSavingSettings] = useState(false);
  const [isCreating, setIsCreating] = useState(false);
  const [isWorkspaceLoading, setIsWorkspaceLoading] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [isGenerating, setIsGenerating] = useState(false);
  const [isImporting, setIsImporting] = useState(false);
  const [savingCaptionName, setSavingCaptionName] = useState<string | null>(null);
  const [deletingFileName, setDeletingFileName] = useState<string | null>(null);
  const [isBatchingCaption, setIsBatchingCaption] = useState(false);

  /* ── notifications ───────────────────────────────── */
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  /* ── lightbox ────────────────────────────────────── */
  const [lightboxImages, setLightboxImages] = useState<{ url: string; name: string }[]>([]);
  const [lightboxIndex, setLightboxIndex] = useState<number | null>(null);

  /* ── derived ─────────────────────────────────────── */
  const selectedProject = projects.find((p) => p.id === selectedProjectId) ?? null;

  const completionPercent =
    workspace && workspace.project.target_image_count > 0
      ? Math.min(100, Math.round((workspace.counts.dataset / workspace.project.target_image_count) * 100))
      : 0;

  /* ── helpers ─────────────────────────────────────── */
  const applyWorkspace = useCallback((next: ProjectWorkspace) => {
    setWorkspace(next);
    setProjects((cur) => [next.project, ...cur.filter((p) => p.id !== next.project.id)]);
  }, []);

  const clearNotices = useCallback(() => {
    setError(null);
    setNotice(null);
  }, []);

  /* ── loaders ─────────────────────────────────────── */
  const loadAll = useCallback(async (mode: "initial" | "refresh" = "refresh") => {
    setError(null);
    mode === "initial" ? setIsLoading(true) : setIsRefreshing(true);
    try {
      const [s, st, g, t, p] = await Promise.all([
        api.getSetupStatus(),
        api.getSettings(),
        api.getDatasetGuidance(),
        api.getViewTemplates(),
        api.listProjects(),
      ]);
      setSetup(s);
      setSettings(st);
      setGuidance(g);
      setViewTemplates(t);
      setProjects(p);
      // Default select all core templates
      setSelectedTemplateIds((cur) =>
        cur.length > 0 ? cur : t.filter((tpl) => tpl.category === "core").map((tpl) => tpl.id),
      );
      setSelectedProjectId((cur) => (cur && p.some((pr) => pr.id === cur) ? cur : p[0]?.id ?? null));
    } catch (e) {
      setError(e instanceof Error ? e.message : "加载工作台状态失败。");
    } finally {
      setIsLoading(false);
      setIsRefreshing(false);
    }
  }, []);

  const loadWorkspace = useCallback(
    async (projectId: string) => {
      setIsWorkspaceLoading(true);
      try {
        applyWorkspace(await api.getProjectWorkspace(projectId));
      } catch (e) {
        setError(e instanceof Error ? e.message : "加载项目工作区失败。");
      } finally {
        setIsWorkspaceLoading(false);
      }
    },
    [applyWorkspace],
  );

  /* ── effects ─────────────────────────────────────── */
  useEffect(() => {
    document.title = "Illustrious LoRA 训练工具";
    void loadAll("initial");
  }, [loadAll]);

  useEffect(() => {
    if (!selectedProjectId) {
      setWorkspace(null);
      setSelectedGeneratedNames([]);
      setCaptionDrafts({});
      return;
    }
    void loadWorkspace(selectedProjectId);
  }, [selectedProjectId, loadWorkspace]);

  useEffect(() => {
    if (!workspace) return;
    setSelectedGeneratedNames((cur) => cur.filter((n) => workspace.generated.some((g) => g.name === n)));
    setCaptionDrafts(Object.fromEntries(workspace.dataset.map((d) => [d.name, d.caption])));
  }, [workspace]);

  // Auto-dismiss notice after 5 seconds
  useEffect(() => {
    if (!notice) return;
    const timer = setTimeout(() => setNotice(null), 5000);
    return () => clearTimeout(timer);
  }, [notice]);

  /* ── actions ─────────────────────────────────────── */
  const saveSettings = async () => {
    if (!settings) return;
    setIsSavingSettings(true);
    clearNotices();
    try {
      setSettings(await api.saveSettings(settings));
      setNotice("本地设置已保存。");
    } catch (e) {
      setError(e instanceof Error ? e.message : "保存设置失败。");
    } finally {
      setIsSavingSettings(false);
    }
  };

  const createProject = async () => {
    if (!draft.name.trim() || !draft.triggerWord.trim() || !guidance) {
      setError("项目名和触发词不能为空。");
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
      setProjects((cur) => [created, ...cur.filter((p) => p.id !== created.id)]);
      setSelectedProjectId(created.id);
      setDraft(emptyDraft);
      setNotice(`项目"${created.name}"已创建。`);
    } catch (e) {
      setError(e instanceof Error ? e.message : "创建项目失败。");
    } finally {
      setIsCreating(false);
    }
  };

  const uploadReferences = async (event: ChangeEvent<HTMLInputElement>) => {
    const files: File[] = [];
    const list = event.target.files;
    if (list) {
      for (let i = 0; i < list.length; i += 1) {
        const file = list.item(i);
        if (file) files.push(file);
      }
    }
    event.target.value = "";
    if (!selectedProjectId || files.length === 0) return;
    setIsUploading(true);
    clearNotices();
    try {
      applyWorkspace(await api.uploadProjectReferences(selectedProjectId, files));
      setNotice(`已上传 ${files.length} 张参考图。`);
    } catch (e) {
      setError(e instanceof Error ? e.message : "上传参考图失败。");
    } finally {
      setIsUploading(false);
    }
  };

  const generateReference = async () => {
    if (!selectedProjectId || !referenceGenForm.prompt.trim()) return;
    setIsGeneratingReference(true);
    clearNotices();
    try {
      applyWorkspace(await api.generateReference(selectedProjectId, referenceGenForm));
      setNotice("参考图生成完成。");
    } catch (e) {
      setError(e instanceof Error ? e.message : "参考图生成失败。");
    } finally {
      setIsGeneratingReference(false);
    }
  };

  const deleteReference = async (fileName: string) => {
    if (!selectedProjectId) return;
    setDeletingFileName(fileName);
    clearNotices();
    try {
      applyWorkspace(await api.deleteReference(selectedProjectId, fileName));
      setNotice(`已删除参考图 ${fileName}。`);
    } catch (e) {
      setError(e instanceof Error ? e.message : "删除参考图失败。");
    } finally {
      setDeletingFileName(null);
    }
  };

  const deleteDatasetImage = async (fileName: string) => {
    if (!selectedProjectId) return;
    setDeletingFileName(fileName);
    clearNotices();
    try {
      applyWorkspace(await api.deleteDatasetImage(selectedProjectId, fileName));
      setNotice(`已删除数据集图片 ${fileName}。`);
    } catch (e) {
      setError(e instanceof Error ? e.message : "删除数据集图片失败。");
    } finally {
      setDeletingFileName(null);
    }
  };

  const generate = async () => {
    if (!selectedProjectId) return;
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
      setNotice(`已生成 ${updated.generated.length} 张候选图。`);
    } catch (e) {
      setError(e instanceof Error ? e.message : "生成失败。");
    } finally {
      setIsGenerating(false);
    }
  };

  const importSelected = async () => {
    if (!selectedProjectId || selectedGeneratedNames.length === 0) return;
    setIsImporting(true);
    clearNotices();
    try {
      const updated = await api.importGeneratedToDataset(selectedProjectId, selectedGeneratedNames);
      applyWorkspace(updated);
      setSelectedGeneratedNames([]);
      setNotice(`dataset 已累计 ${updated.counts.dataset} 张图。`);
    } catch (e) {
      setError(e instanceof Error ? e.message : "加入 dataset 失败。");
    } finally {
      setIsImporting(false);
    }
  };

  const saveCaption = async (imageName: string) => {
    if (!selectedProjectId) return;
    setSavingCaptionName(imageName);
    clearNotices();
    try {
      applyWorkspace(
        await api.saveDatasetCaption(selectedProjectId, imageName, captionDrafts[imageName] ?? ""),
      );
      setNotice(`已保存 ${imageName} 的 caption。`);
    } catch (e) {
      setError(e instanceof Error ? e.message : "保存 caption 失败。");
    } finally {
      setSavingCaptionName(null);
    }
  };

  const batchCaption = async (payload: Omit<BatchCaptionRequest, "image_names">, imageNames?: string[]) => {
    if (!selectedProjectId || !workspace) return;
    setIsBatchingCaption(true);
    clearNotices();
    try {
      const names = imageNames ?? workspace.dataset.map((d) => d.name);
      applyWorkspace(
        await api.batchCaption(selectedProjectId, { ...payload, image_names: names }),
      );
      setNotice(`已批量更新 ${names.length} 张图的 caption。`);
    } catch (e) {
      setError(e instanceof Error ? e.message : "批量更新 caption 失败。");
    } finally {
      setIsBatchingCaption(false);
    }
  };

  const toggleGeneratedSelection = (name: string) => {
    setSelectedGeneratedNames((cur) =>
      cur.includes(name) ? cur.filter((n) => n !== name) : [...cur, name],
    );
  };

  const selectAllGenerated = () => {
    if (!workspace) return;
    setSelectedGeneratedNames(workspace.generated.map((g) => g.name));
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
    // view
    activeView, setActiveView,
    // global
    setup, settings, setSettings, guidance, viewTemplates,
    // project
    projects, selectedProjectId, setSelectedProjectId, selectedProject,
    workspace, draft, setDraft, completionPercent,
    // reference generation
    referenceMode, setReferenceMode, referenceGenForm, setReferenceGenForm,
    isGeneratingReference, generateReference,
    // view generation
    generationForm, setGenerationForm,
    selectedTemplateIds, setSelectedTemplateIds,
    selectedGeneratedNames, toggleGeneratedSelection, selectAllGenerated, clearGeneratedSelection,
    // dataset
    captionDrafts, setCaptionDrafts,
    // loading
    isLoading, isRefreshing, isSavingSettings, isCreating, isWorkspaceLoading,
    isUploading, isGenerating, isImporting, savingCaptionName,
    deletingFileName, isBatchingCaption,
    // notifications
    error, notice, setError, setNotice, clearNotices,
    // lightbox
    lightboxImages, lightboxIndex, setLightboxIndex, openLightbox, closeLightbox,
    // actions
    loadAll, saveSettings, createProject, uploadReferences,
    deleteReference, deleteDatasetImage,
    generate, importSelected, saveCaption, batchCaption,
  };
}

export type StudioStore = ReturnType<typeof useStudio>;
