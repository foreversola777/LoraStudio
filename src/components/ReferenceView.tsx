import {
  ArrowRight,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  FolderPlus,
  ImagePlus,
  Loader2,
  Minus,
  Plus,
  Sparkles,
  Trash2,
  Upload,
} from "lucide-react";
import { type ChangeEvent, useMemo, useState } from "react";
import type { GenerateReferenceRequest, LoraConfig, ModelCatalogItem } from "../lib/api";
import type { StudioStore } from "../hooks/useStudio";
import { cn } from "../lib/utils";
import { EmptyState, FormGroup, PrimaryButton, SectionCard } from "./ui";

const resolutionPresets = [
  { label: "1024 x 1024", width: 1024, height: 1024 },
  { label: "832 x 1216", width: 832, height: 1216 },
  { label: "896 x 1152", width: 896, height: 1152 },
  { label: "1216 x 832", width: 1216, height: 832 },
];

function readSelectedValues(event: ChangeEvent<HTMLSelectElement>) {
  return Array.from(event.target.selectedOptions).map((option) => (option as HTMLOptionElement).value);
}

function modelOptionLabel(item: ModelCatalogItem) {
  if (item.source === "configured") {
    return item.label;
  }
  return item.relative_path;
}

export default function ReferenceView({ store }: { store: StudioStore }) {
  const {
    catalog,
    projects,
    selectedProjectId,
    setSelectedProjectId,
    selectedProject,
    workspace,
    draft,
    setDraft,
    isCreating,
    isUploading,
    isWorkspaceLoading,
    createProject,
    deleteProject,
    updateProject,
    isDeletingProject,
    uploadReferences,
    referenceMode,
    setReferenceMode,
    referenceGenForm,
    setReferenceGenForm,
    isGeneratingReference,
    generateReference,
    deleteReference,
    deletingFileName,
    openLightbox,
    setActiveView,
    selectedRefOutputNames,
    isImportingRefOutputs,
    toggleRefOutputSelection,
    selectAllRefOutputs,
    clearRefOutputSelection,
    importRefOutputs,
    deleteRefOutput,
  } = store;

  const [showAdvanced, setShowAdvanced] = useState(true);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);

  const selectedPreset = useMemo(
    () =>
      resolutionPresets.find(
        (preset) =>
          preset.width === (referenceGenForm.width ?? 1024) &&
          preset.height === (referenceGenForm.height ?? 1024),
      )?.label ?? "custom",
    [referenceGenForm.height, referenceGenForm.width],
  );

  const loraConfigs = referenceGenForm.lora_configs ?? [];

  const addLora = (path: string) => {
    if (loraConfigs.some((lc) => lc.path === path)) return;
    setReferenceGenForm((current) => ({
      ...current,
      lora_configs: [...(current.lora_configs ?? []), { path, weight: 1, target: "positive" as const }],
    }));
  };

  const removeLora = (path: string) => {
    setReferenceGenForm((current) => ({
      ...current,
      lora_configs: (current.lora_configs ?? []).filter((lc) => lc.path !== path),
    }));
  };

  const updateLoraWeight = (path: string, weight: number) => {
    setReferenceGenForm((current) => ({
      ...current,
      lora_configs: (current.lora_configs ?? []).map((lc) =>
        lc.path === path ? { ...lc, weight } : lc,
      ),
    }));
  };

  const updateLoraTarget = (path: string, target: LoraConfig["target"]) => {
    setReferenceGenForm((current) => ({
      ...current,
      lora_configs: (current.lora_configs ?? []).map((lc) =>
        lc.path === path ? { ...lc, target } : lc,
      ),
    }));
  };

  const availableLoras = catalog?.loras.filter((item) => !loraConfigs.some((lc) => lc.path === item.path)) ?? [];

  return (
    <div className="flex flex-1 overflow-hidden">
      <div className="w-[360px] shrink-0 overflow-y-auto border-r border-zinc-800/60 p-6">
        <div className="space-y-6">
          <SectionCard title="项目列表" subtitle="选择当前要处理的数据集项目">
            <div className="space-y-2">
              {projects.length === 0 && (
                <p className="py-4 text-center text-xs text-zinc-600">还没有项目，先创建一个。</p>
              )}
              {projects.map((project) => (
                <div
                  key={project.id}
                  className={cn(
                    "group relative rounded-lg border p-3 transition-colors",
                    project.id === selectedProjectId
                      ? "border-indigo-500/50 bg-indigo-500/10"
                      : "border-zinc-800 bg-zinc-900/50 hover:border-zinc-700",
                  )}
                >
                  <button
                    type="button"
                    onClick={() => setSelectedProjectId(project.id)}
                    className="block w-full pr-7 text-left"
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-sm font-medium text-zinc-200">{project.name}</span>
                      <span className="rounded-full bg-zinc-800 px-2 py-0.5 text-[10px] uppercase tracking-wider text-zinc-400">
                        {project.status}
                      </span>
                    </div>
                    {project.summary && <span className="mt-1 block text-xs text-zinc-500">{project.summary}</span>}
                  </button>
                  <button
                    type="button"
                    onClick={(e) => { e.stopPropagation(); setConfirmDeleteId(project.id); }}
                    className="absolute right-2 top-2 flex h-6 w-6 items-center justify-center rounded-full text-zinc-600 opacity-0 transition-opacity hover:bg-red-500/20 hover:text-red-400 group-hover:opacity-100"
                    title="删除项目"
                  >
                    <Trash2 className="h-3 w-3" />
                  </button>
                </div>
              ))}

              {confirmDeleteId && (
                <div className="rounded-lg border border-red-500/30 bg-red-500/5 p-3">
                  <p className="mb-2 text-xs text-red-400">
                    确定要删除项目「{projects.find((p) => p.id === confirmDeleteId)?.name}」吗？此操作将永久删除项目的所有文件，不可恢复。
                  </p>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => {
                        void deleteProject(confirmDeleteId).then(() => setConfirmDeleteId(null));
                      }}
                      disabled={isDeletingProject}
                      className="flex items-center gap-1 rounded-md bg-red-600 px-3 py-1 text-xs font-medium text-white hover:bg-red-500 disabled:opacity-50"
                    >
                      {isDeletingProject ? <Loader2 className="h-3 w-3 animate-spin" /> : <Trash2 className="h-3 w-3" />}
                      确认删除
                    </button>
                    <button
                      type="button"
                      onClick={() => setConfirmDeleteId(null)}
                      className="rounded-md border border-zinc-700 px-3 py-1 text-xs text-zinc-400 hover:bg-zinc-800"
                    >
                      取消
                    </button>
                  </div>
                </div>
              )}
            </div>
          </SectionCard>

          <SectionCard title="新建项目" subtitle="为当前角色创建一个独立的工作区">
            <div className="space-y-3">
              <FormGroup label="项目名称">
                <input
                  type="text"
                  className="form-input"
                  placeholder="例如：sakura_hime"
                  value={draft.name}
                  onChange={(event) => setDraft((current) => ({ ...current, name: event.target.value }))}
                />
              </FormGroup>
              <FormGroup label="简介">
                <textarea
                  className="form-input h-16 resize-none"
                  placeholder="角色、服装、风格备注"
                  value={draft.summary}
                  onChange={(event) => setDraft((current) => ({ ...current, summary: event.target.value }))}
                />
              </FormGroup>
              <PrimaryButton
                loading={isCreating}
                disabled={!draft.name.trim()}
                onClick={() => void createProject()}
                className="w-full"
              >
                <FolderPlus className="h-4 w-4" />
                创建项目
              </PrimaryButton>
            </div>
          </SectionCard>

          {catalog && (
            <SectionCard title="当前模型目录" subtitle="把模型放到这些目录里会自动被识别">
              <div className="space-y-2 text-[11px] text-zinc-400">
                <PathRow label="文生图" value={catalog.paths.txt2img_models_root} />
                <PathRow label="LoRA" value={catalog.paths.loras_root} />
                <PathRow label="Embeddings" value={catalog.paths.embeddings_root} />
                <PathRow label="Qwen Edit" value={catalog.paths.qwen_edit_models_root} />
                <PathRow label="Qwen Edit LoRA" value={catalog.paths.qwen_edit_loras_root} />
                <PathRow label="Qwen 打标" value={catalog.paths.qwen_caption_models_root} />
                <PathRow label="训练输出" value={catalog.paths.training_output_root} />
              </div>
            </SectionCard>
          )}
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-8">
        {!selectedProject ? (
          <EmptyState
            icon={<FolderPlus />}
            title="先选择或创建一个项目"
            description="项目会保存参考图、生成图、数据集、训练配置和输出文件。"
          />
        ) : isWorkspaceLoading ? (
          <div className="flex items-center justify-center py-20">
            <Loader2 className="h-8 w-8 animate-spin text-indigo-500" />
          </div>
        ) : (
          <div className="mx-auto max-w-5xl space-y-6">
            <div className="flex items-start justify-between gap-4">
              <div className="flex-1">
                <h2 className="text-xl font-semibold text-zinc-100">{selectedProject.name}</h2>
                <input
                  type="text"
                  className="mt-1 w-full border-0 border-b border-transparent bg-transparent px-0 py-0.5 text-sm text-zinc-500 placeholder-zinc-700 focus:border-zinc-600 focus:outline-none"
                  placeholder="添加项目简介..."
                  defaultValue={selectedProject.summary}
                  key={selectedProject.id}
                  onBlur={(e) => {
                    const value = e.target.value.trim();
                    if (value !== selectedProject.summary) {
                      void updateProject(selectedProject.id, { summary: value });
                    }
                  }}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      (e.target as HTMLInputElement).blur();
                    }
                  }}
                />
              </div>
            </div>

            <div className="flex items-center gap-1 rounded-lg bg-zinc-900 p-1">
              <button
                type="button"
                onClick={() => setReferenceMode("upload")}
                className={cn(
                  "flex-1 rounded-md px-4 py-2 text-sm font-medium transition-colors",
                  referenceMode === "upload" ? "bg-zinc-800 text-white shadow-sm" : "text-zinc-400 hover:text-zinc-200",
                )}
              >
                <Upload className="mr-2 inline h-4 w-4" />
                上传参考图
              </button>
              <button
                type="button"
                onClick={() => setReferenceMode("generate")}
                className={cn(
                  "flex-1 rounded-md px-4 py-2 text-sm font-medium transition-colors",
                  referenceMode === "generate" ? "bg-zinc-800 text-white shadow-sm" : "text-zinc-400 hover:text-zinc-200",
                )}
              >
                <Sparkles className="mr-2 inline h-4 w-4" />
                模型生成参考图
              </button>
            </div>

            {referenceMode === "upload" && (
              <SectionCard subtitle="导入角色参考图。后续 Qwen Edit 会基于这些参考图生成白底训练图。">
                <label
                  className={cn(
                    "flex cursor-pointer flex-col items-center rounded-xl border-2 border-dashed p-8 text-center transition-all",
                    isUploading
                      ? "border-indigo-500 bg-indigo-500/10"
                      : "border-zinc-700 hover:border-zinc-500 hover:bg-zinc-800/50",
                  )}
                >
                  <input
                    type="file"
                    className="hidden"
                    accept="image/*"
                    multiple
                    onChange={(event) => void uploadReferences(event)}
                    disabled={isUploading}
                  />
                  {isUploading ? (
                    <Loader2 className="mb-3 h-10 w-10 animate-spin text-indigo-400" />
                  ) : (
                    <Upload className="mb-3 h-10 w-10 text-zinc-500" />
                  )}
                  <p className="text-sm font-medium text-zinc-300">
                    {isUploading ? "上传中..." : "点击选择或拖拽上传"}
                  </p>
                  <p className="mt-1 text-xs text-zinc-500">支持 JPG / PNG / WEBP</p>
                </label>
              </SectionCard>
            )}

            {referenceMode === "generate" && (
              <SectionCard subtitle="使用本地文生图模型生成参考图，生成后可在下方预览并选择合适的图片导入为参考图。">
                <div className="space-y-4">
                  <div className="grid grid-cols-2 gap-4">
                    <FormGroup label="文生图模型">
                      <select
                        className="form-input text-xs"
                        value={referenceGenForm.model_id ?? ""}
                        onChange={(event) =>
                          setReferenceGenForm((current) => ({ ...current, model_id: event.target.value || null }))
                        }
                      >
                        {catalog?.txt2img_models.map((item) => (
                          <option key={item.path} value={item.path}>
                            {modelOptionLabel(item)}
                          </option>
                        ))}
                      </select>
                    </FormGroup>
                    <FormGroup label="采样方法">
                      <select
                        className="form-input text-xs"
                        value={referenceGenForm.sampling_method ?? "DPM++ 2M"}
                        onChange={(event) =>
                          setReferenceGenForm((current) => ({
                            ...current,
                            sampling_method: event.target.value as GenerateReferenceRequest["sampling_method"],
                          }))
                        }
                      >
                        <option value="DPM++ 2M">DPM++ 2M</option>
                        <option value="Euler">Euler</option>
                        <option value="Euler a">Euler a</option>
                        <option value="DDIM">DDIM</option>
                      </select>
                    </FormGroup>
                  </div>

                  <FormGroup label="正向提示词">
                    <textarea
                      className="form-input h-24 resize-none"
                      placeholder="例如：1girl, full body, white background, anime style, clean silhouette..."
                      value={referenceGenForm.prompt}
                      onChange={(event) =>
                        setReferenceGenForm((current) => ({ ...current, prompt: event.target.value }))
                      }
                    />
                  </FormGroup>

                  <FormGroup label="负向提示词">
                    <textarea
                      className="form-input h-16 resize-none text-xs"
                      value={referenceGenForm.negative_prompt ?? ""}
                      onChange={(event) =>
                        setReferenceGenForm((current) => ({ ...current, negative_prompt: event.target.value }))
                      }
                    />
                  </FormGroup>

                  {/* LoRA Section */}
                  <div className="space-y-3">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-medium text-zinc-300">LoRA 列表</span>
                      {availableLoras.length > 0 && (
                        <select
                          className="form-input h-7 w-48 text-[11px]"
                          value=""
                          onChange={(event) => {
                            if (event.target.value) addLora(event.target.value);
                          }}
                        >
                          <option value="">+ 添加 LoRA...</option>
                          {availableLoras.map((item) => (
                            <option key={item.path} value={item.path}>
                              {item.relative_path}
                            </option>
                          ))}
                        </select>
                      )}
                    </div>

                    {loraConfigs.length === 0 ? (
                      <p className="py-2 text-center text-xs text-zinc-600">未添加 LoRA，从上方下拉菜单添加。</p>
                    ) : (
                      <div className="space-y-2">
                        {loraConfigs.map((lc) => {
                          const loraItem = catalog?.loras.find((item) => item.path === lc.path);
                          const label = loraItem?.relative_path ?? lc.path.split(/[\\/]/).pop() ?? lc.path;
                          return (
                            <div
                              key={lc.path}
                              className="flex items-center gap-2 rounded-lg border border-zinc-800 bg-zinc-900/50 px-3 py-2"
                            >
                              <div className="min-w-0 flex-1">
                                <div className="truncate text-xs text-zinc-300" title={lc.path}>
                                  {label}
                                </div>
                              </div>
                              <div className="flex items-center gap-1">
                                <button
                                  type="button"
                                  onClick={() =>
                                    updateLoraTarget(lc.path, lc.target === "positive" ? "negative" : "positive")
                                  }
                                  className={cn(
                                    "rounded px-2 py-0.5 text-[10px] font-medium transition-colors",
                                    lc.target === "positive"
                                      ? "bg-emerald-500/20 text-emerald-400"
                                      : "bg-red-500/20 text-red-400",
                                  )}
                                  title={lc.target === "positive" ? "正向 (点击切换为负向)" : "负向 (点击切换为正向)"}
                                >
                                  {lc.target === "positive" ? "正向" : "负向"}
                                </button>
                              </div>
                              <div className="flex items-center gap-1">
                                <button
                                  type="button"
                                  onClick={() => updateLoraWeight(lc.path, Math.max(0, +(lc.weight - 0.05).toFixed(2)))}
                                  className="flex h-5 w-5 items-center justify-center rounded bg-zinc-800 text-zinc-400 hover:bg-zinc-700"
                                >
                                  <Minus className="h-3 w-3" />
                                </button>
                                <input
                                  type="number"
                                  className="form-input h-6 w-14 text-center text-[11px]"
                                  min={0}
                                  max={2}
                                  step={0.05}
                                  value={lc.weight}
                                  onChange={(event) => updateLoraWeight(lc.path, Number(event.target.value))}
                                />
                                <button
                                  type="button"
                                  onClick={() => updateLoraWeight(lc.path, Math.min(2, +(lc.weight + 0.05).toFixed(2)))}
                                  className="flex h-5 w-5 items-center justify-center rounded bg-zinc-800 text-zinc-400 hover:bg-zinc-700"
                                >
                                  <Plus className="h-3 w-3" />
                                </button>
                              </div>
                              <button
                                type="button"
                                onClick={() => removeLora(lc.path)}
                                className="flex h-5 w-5 items-center justify-center rounded text-zinc-500 hover:bg-red-500/20 hover:text-red-400"
                              >
                                <Trash2 className="h-3 w-3" />
                              </button>
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </div>

                  {/* Embeddings */}
                  <div className="grid grid-cols-2 gap-4">
                    <FormGroup label="正向 Embeddings" desc="token 名称会附加到正向提示词。">
                      <select
                        multiple
                        className="form-input h-24 text-xs"
                        value={referenceGenForm.positive_embedding_paths ?? []}
                        onChange={(event) =>
                          setReferenceGenForm((current) => ({
                            ...current,
                            positive_embedding_paths: readSelectedValues(event),
                          }))
                        }
                      >
                        {catalog?.embeddings.map((item) => (
                          <option key={item.path} value={item.path}>
                            {item.relative_path}
                            {item.token ? ` (${item.token})` : ""}
                          </option>
                        ))}
                      </select>
                    </FormGroup>
                    <FormGroup label="负向 Embeddings" desc="token 名称会附加到负向提示词。">
                      <select
                        multiple
                        className="form-input h-24 text-xs"
                        value={referenceGenForm.negative_embedding_paths ?? []}
                        onChange={(event) =>
                          setReferenceGenForm((current) => ({
                            ...current,
                            negative_embedding_paths: readSelectedValues(event),
                          }))
                        }
                      >
                        {catalog?.embeddings.map((item) => (
                          <option key={item.path} value={item.path}>
                            {item.relative_path}
                            {item.token ? ` (${item.token})` : ""}
                          </option>
                        ))}
                      </select>
                    </FormGroup>
                  </div>

                  <button
                    type="button"
                    onClick={() => setShowAdvanced((current) => !current)}
                    className="flex items-center gap-1 text-xs text-indigo-400 hover:text-indigo-300"
                  >
                    {showAdvanced ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
                    高级参数
                  </button>

                  {showAdvanced && (
                    <div className="space-y-4 rounded-lg border border-zinc-800/60 bg-zinc-950/50 p-4">
                      <div className="grid grid-cols-3 gap-3">
                        <FormGroup label="分辨率预设">
                          <select
                            className="form-input text-xs"
                            value={selectedPreset}
                            onChange={(event) => {
                              const preset = resolutionPresets.find((item) => item.label === event.target.value);
                              if (!preset) {
                                return;
                              }
                              setReferenceGenForm((current) => ({
                                ...current,
                                width: preset.width,
                                height: preset.height,
                              }));
                            }}
                          >
                            {resolutionPresets.map((preset) => (
                              <option key={preset.label} value={preset.label}>
                                {preset.label}
                              </option>
                            ))}
                            <option value="custom">自定义</option>
                          </select>
                        </FormGroup>
                        <FormGroup label="宽度">
                          <input
                            type="number"
                            className="form-input text-xs"
                            min={256}
                            step={8}
                            value={referenceGenForm.width ?? 1024}
                            onChange={(event) =>
                              setReferenceGenForm((current) => ({ ...current, width: Number(event.target.value) }))
                            }
                          />
                        </FormGroup>
                        <FormGroup label="高度">
                          <input
                            type="number"
                            className="form-input text-xs"
                            min={256}
                            step={8}
                            value={referenceGenForm.height ?? 1024}
                            onChange={(event) =>
                              setReferenceGenForm((current) => ({ ...current, height: Number(event.target.value) }))
                            }
                          />
                        </FormGroup>
                      </div>

                      <div className="grid grid-cols-5 gap-3">
                        <FormGroup label="Steps">
                          <input
                            type="number"
                            className="form-input text-xs"
                            min={1}
                            max={150}
                            value={referenceGenForm.num_inference_steps ?? 28}
                            onChange={(event) =>
                              setReferenceGenForm((current) => ({
                                ...current,
                                num_inference_steps: Number(event.target.value),
                              }))
                            }
                          />
                        </FormGroup>
                        <FormGroup label="CFG">
                          <input
                            type="number"
                            className="form-input text-xs"
                            min={1}
                            max={30}
                            step={0.5}
                            value={referenceGenForm.guidance_scale ?? 7}
                            onChange={(event) =>
                              setReferenceGenForm((current) => ({
                                ...current,
                                guidance_scale: Number(event.target.value),
                              }))
                            }
                          />
                        </FormGroup>
                        <FormGroup label="Clip Skip">
                          <input
                            type="number"
                            className="form-input text-xs"
                            min={0}
                            max={12}
                            value={referenceGenForm.clip_skip ?? 2}
                            onChange={(event) =>
                              setReferenceGenForm((current) => ({
                                ...current,
                                clip_skip: Number(event.target.value),
                              }))
                            }
                          />
                        </FormGroup>
                        <FormGroup label="生成数量">
                          <input
                            type="number"
                            className="form-input text-xs"
                            min={1}
                            max={16}
                            value={referenceGenForm.num_images ?? 1}
                            onChange={(event) =>
                              setReferenceGenForm((current) => ({
                                ...current,
                                num_images: Number(event.target.value),
                              }))
                            }
                          />
                        </FormGroup>
                        <FormGroup label="Seed">
                          <input
                            type="number"
                            className="form-input text-xs"
                            value={referenceGenForm.seed ?? -1}
                            onChange={(event) =>
                              setReferenceGenForm((current) => ({ ...current, seed: Number(event.target.value) }))
                            }
                          />
                        </FormGroup>
                      </div>
                    </div>
                  )}

                  <PrimaryButton
                    loading={isGeneratingReference}
                    disabled={!referenceGenForm.prompt.trim()}
                    onClick={() => void generateReference()}
                    className="w-full"
                  >
                    <Sparkles className="h-4 w-4" />
                    {isGeneratingReference ? "生成中..." : "生成参考图"}
                  </PrimaryButton>
                </div>
              </SectionCard>
            )}

            {/* Generated output gallery */}
            {workspace && workspace.ref_outputs.length > 0 && referenceMode === "generate" && (
              <SectionCard
                title={`生成输出 (${workspace.ref_outputs.length})`}
                subtitle="选择合适的图片导入为参考图"
              >
                <div className="space-y-3">
                  <div className="flex items-center justify-between">
                    <span className="text-xs text-zinc-500">
                      已选择 {selectedRefOutputNames.length} 张
                    </span>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={selectAllRefOutputs}
                        className="rounded-md border border-zinc-800 px-2.5 py-1 text-[11px] text-zinc-400 hover:bg-zinc-800"
                      >
                        全选
                      </button>
                      <button
                        type="button"
                        onClick={clearRefOutputSelection}
                        className="rounded-md border border-zinc-800 px-2.5 py-1 text-[11px] text-zinc-400 hover:bg-zinc-800"
                      >
                        清空
                      </button>
                    </div>
                  </div>

                  <div className="grid grid-cols-4 gap-3">
                    {workspace.ref_outputs.map((image, index) => {
                      const selected = selectedRefOutputNames.includes(image.name);
                      return (
                        <button
                          key={image.name}
                          type="button"
                          onClick={() => toggleRefOutputSelection(image.name)}
                          onDoubleClick={() =>
                            openLightbox(
                              workspace.ref_outputs.map((item) => ({ url: item.url, name: item.name })),
                              index,
                            )
                          }
                          className={cn(
                            "group relative aspect-square overflow-hidden rounded-lg border-2 transition-colors",
                            selected
                              ? "border-indigo-500 shadow-lg shadow-indigo-500/20"
                              : "border-zinc-800 hover:border-zinc-600",
                          )}
                        >
                          <img src={image.url} alt={image.name} className="h-full w-full object-cover" />
                          <div
                            className={cn(
                              "absolute left-2 top-2 flex h-5 w-5 items-center justify-center rounded-full border transition-colors",
                              selected ? "border-indigo-500 bg-indigo-600" : "border-zinc-600 bg-zinc-900/80",
                            )}
                          >
                            {selected && <Check className="h-3 w-3 text-white" />}
                          </div>
                          <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/60 to-transparent px-2 py-1">
                            <span className="text-[10px] text-white/80">{image.name}</span>
                          </div>
                          <button
                            type="button"
                            onClick={(event) => {
                              event.stopPropagation();
                              void deleteRefOutput(image.name);
                            }}
                            disabled={deletingFileName === image.name}
                            className="absolute right-1.5 top-1.5 flex h-6 w-6 items-center justify-center rounded-full bg-red-500/80 text-white opacity-0 transition-opacity hover:bg-red-500 group-hover:opacity-100 disabled:opacity-50"
                            title="删除"
                          >
                            {deletingFileName === image.name ? (
                              <Loader2 className="h-3 w-3 animate-spin" />
                            ) : (
                              <Trash2 className="h-3 w-3" />
                            )}
                          </button>
                        </button>
                      );
                    })}
                  </div>

                  <PrimaryButton
                    loading={isImportingRefOutputs}
                    disabled={selectedRefOutputNames.length === 0}
                    onClick={() => void importRefOutputs()}
                    className="w-full"
                  >
                    <CheckCircle2 className="h-4 w-4" />
                    导入为参考图 ({selectedRefOutputNames.length})
                  </PrimaryButton>
                </div>
              </SectionCard>
            )}

            {workspace && workspace.references.length > 0 && (
              <SectionCard title={`参考图 (${workspace.references.length})`}>
                <div className="grid grid-cols-4 gap-3">
                  {workspace.references.map((reference, index) => (
                    <div
                      key={reference.name}
                      className="group relative aspect-square overflow-hidden rounded-lg border border-zinc-800"
                    >
                      <img
                        src={reference.url}
                        alt={reference.name}
                        className="h-full w-full cursor-pointer object-cover"
                        onDoubleClick={() =>
                          openLightbox(
                            workspace.references.map((item) => ({ url: item.url, name: item.name })),
                            index,
                          )
                        }
                      />
                      <div className="absolute inset-0 flex items-end bg-gradient-to-t from-black/60 to-transparent opacity-0 transition-opacity group-hover:opacity-100">
                        <span className="w-full truncate px-2 py-1 text-[10px] text-white">{reference.name}</span>
                      </div>
                      <button
                        type="button"
                        onClick={() => void deleteReference(reference.name)}
                        disabled={deletingFileName === reference.name}
                        className="absolute right-1.5 top-1.5 flex h-6 w-6 items-center justify-center rounded-full bg-red-500/80 text-white opacity-0 transition-opacity hover:bg-red-500 group-hover:opacity-100 disabled:opacity-50"
                        title="删除"
                      >
                        {deletingFileName === reference.name ? (
                          <Loader2 className="h-3 w-3 animate-spin" />
                        ) : (
                          <Trash2 className="h-3 w-3" />
                        )}
                      </button>
                    </div>
                  ))}
                </div>
              </SectionCard>
            )}

            {workspace && (
              <div className="flex items-center gap-4 rounded-lg border border-zinc-800/60 bg-zinc-900/50 p-4">
                <div className="flex items-center gap-2 text-sm">
                  {workspace.references.length > 0 ? (
                    <CheckCircle2 className="h-4 w-4 text-emerald-500" />
                  ) : (
                    <ImagePlus className="h-4 w-4 text-zinc-500" />
                  )}
                  <span className="text-zinc-300">参考图 {workspace.references.length} 张</span>
                </div>
                <div className="flex items-center gap-2 text-sm text-zinc-500">
                  <span>生成图 {workspace.counts.generated}</span>
                  <span>数据集 {workspace.counts.dataset}</span>
                </div>
                <div className="ml-auto">
                  <button
                    type="button"
                    onClick={() => setActiveView("generation")}
                    disabled={workspace.references.length === 0}
                    className="flex items-center gap-2 rounded-md bg-indigo-600 px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-indigo-500 disabled:opacity-50"
                  >
                    进入视图生成
                    <ArrowRight className="h-4 w-4" />
                  </button>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

function PathRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-md border border-zinc-800 bg-zinc-950/70 px-3 py-2">
      <div className="mb-1 text-[10px] uppercase tracking-wider text-zinc-600">{label}</div>
      <div className="break-all font-mono text-[11px] text-zinc-300">{value}</div>
    </div>
  );
}
