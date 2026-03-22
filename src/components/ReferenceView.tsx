import {
  ArrowRight,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  FolderPlus,
  ImagePlus,
  Loader2,
  Sparkles,
  Trash2,
  Upload,
} from "lucide-react";
import { useState } from "react";
import type { StudioStore } from "../hooks/useStudio";
import { cn } from "../lib/utils";
import { EmptyState, FormGroup, PrimaryButton, SectionCard } from "./ui";

export default function ReferenceView({ store }: { store: StudioStore }) {
  const {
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
    uploadReferences,
    // reference generation
    referenceMode,
    setReferenceMode,
    referenceGenForm,
    setReferenceGenForm,
    isGeneratingReference,
    generateReference,
    // delete
    deleteReference,
    deletingFileName,
    // lightbox
    openLightbox,
    // nav
    setActiveView,
  } = store;

  const [showAdvanced, setShowAdvanced] = useState(false);

  return (
    <div className="flex flex-1 overflow-hidden">
      {/* Left: Project list + create */}
      <div className="w-[340px] shrink-0 overflow-y-auto border-r border-zinc-800/60 p-6">
        <div className="space-y-6">
          <SectionCard title="项目列表" subtitle="选择已有项目或创建新项目">
            <div className="space-y-2">
              {projects.length === 0 && (
                <p className="py-4 text-center text-xs text-zinc-600">还没有项目</p>
              )}
              {projects.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => setSelectedProjectId(p.id)}
                  className={cn(
                    "block w-full rounded-lg border p-3 text-left transition-colors",
                    p.id === selectedProjectId
                      ? "border-indigo-500/50 bg-indigo-500/10"
                      : "border-zinc-800 bg-zinc-900/50 hover:border-zinc-700",
                  )}
                >
                  <div className="flex items-center justify-between">
                    <span className="text-sm font-medium text-zinc-200">{p.name}</span>
                    <span className="rounded-full bg-zinc-800 px-2 py-0.5 text-[10px] uppercase tracking-wider text-zinc-400">
                      {p.status}
                    </span>
                  </div>
                  <span className="mt-1 block font-mono text-xs text-indigo-400">{p.trigger_word}</span>
                </button>
              ))}
            </div>
          </SectionCard>

          <SectionCard title="新建项目" subtitle="创建一个新的角色 LoRA 训练项目">
            <div className="space-y-3">
              <FormGroup label="项目名称">
                <input
                  type="text"
                  className="form-input"
                  placeholder="例：sakura_hime"
                  value={draft.name}
                  onChange={(e) => setDraft((d) => ({ ...d, name: e.target.value }))}
                />
              </FormGroup>
              <FormGroup label="触发词">
                <input
                  type="text"
                  className="form-input"
                  placeholder="例：sakura_hime"
                  value={draft.triggerWord}
                  onChange={(e) => setDraft((d) => ({ ...d, triggerWord: e.target.value }))}
                />
              </FormGroup>
              <FormGroup label="简介（可选）">
                <textarea
                  className="form-input h-16 resize-none"
                  placeholder="角色描述..."
                  value={draft.summary}
                  onChange={(e) => setDraft((d) => ({ ...d, summary: e.target.value }))}
                />
              </FormGroup>
              <PrimaryButton
                loading={isCreating}
                disabled={!draft.name.trim() || !draft.triggerWord.trim()}
                onClick={() => void createProject()}
                className="w-full"
              >
                <FolderPlus className="h-4 w-4" />
                创建项目
              </PrimaryButton>
            </div>
          </SectionCard>
        </div>
      </div>

      {/* Right: Reference management */}
      <div className="flex-1 overflow-y-auto p-8">
        {!selectedProject ? (
          <EmptyState
            icon={<FolderPlus />}
            title="选择或创建一个项目"
            description="在左侧选择已有项目，或创建新项目以开始训练流程"
          />
        ) : isWorkspaceLoading ? (
          <div className="flex items-center justify-center py-20">
            <Loader2 className="h-8 w-8 animate-spin text-indigo-500" />
          </div>
        ) : (
          <div className="mx-auto max-w-3xl space-y-6">
            {/* Project info */}
            <div>
              <h2 className="text-xl font-semibold text-zinc-100">{selectedProject.name}</h2>
              <p className="mt-1 text-sm text-zinc-500">
                触发词：<span className="font-mono text-indigo-400">{selectedProject.trigger_word}</span>
              </p>
            </div>

            {/* Upload / Generate toggle */}
            <div className="flex items-center gap-1 rounded-lg bg-zinc-900 p-1">
              <button
                type="button"
                onClick={() => setReferenceMode("upload")}
                className={cn(
                  "flex-1 rounded-md px-4 py-2 text-sm font-medium transition-colors",
                  referenceMode === "upload"
                    ? "bg-zinc-800 text-white shadow-sm"
                    : "text-zinc-400 hover:text-zinc-200",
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
                  referenceMode === "generate"
                    ? "bg-zinc-800 text-white shadow-sm"
                    : "text-zinc-400 hover:text-zinc-200",
                )}
              >
                <Sparkles className="mr-2 inline h-4 w-4" />
                AI 生成参考图
              </button>
            </div>

            {/* Upload mode */}
            {referenceMode === "upload" && (
              <SectionCard subtitle="上传角色参考图，支持多张。这些图作为 Qwen Edit 的输入生成白底训练视角。">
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
                    onChange={(e) => void uploadReferences(e)}
                    disabled={isUploading}
                  />
                  {isUploading ? (
                    <Loader2 className="mb-3 h-10 w-10 animate-spin text-indigo-400" />
                  ) : (
                    <Upload className="mb-3 h-10 w-10 text-zinc-500" />
                  )}
                  <p className="text-sm font-medium text-zinc-300">
                    {isUploading ? "上传中..." : "点击或拖拽上传参考图"}
                  </p>
                  <p className="mt-1 text-xs text-zinc-500">JPG, PNG, WEBP</p>
                </label>
              </SectionCard>
            )}

            {/* Generate mode */}
            {referenceMode === "generate" && (
              <SectionCard subtitle="输入角色描述，使用 Illustrious-XL 等模型生成参考图。">
                <div className="space-y-4">
                  <FormGroup label="角色描述" desc="用自然语言描述你想要的角色外观">
                    <textarea
                      className="form-input h-24 resize-none"
                      placeholder="例：1girl, long pink hair, blue eyes, maid outfit, frills, white apron, headband..."
                      value={referenceGenForm.prompt}
                      onChange={(e) =>
                        setReferenceGenForm((f) => ({ ...f, prompt: e.target.value }))
                      }
                    />
                  </FormGroup>

                  <FormGroup label="反向提示词">
                    <textarea
                      className="form-input h-16 resize-none text-xs"
                      value={referenceGenForm.negative_prompt}
                      onChange={(e) =>
                        setReferenceGenForm((f) => ({ ...f, negative_prompt: e.target.value }))
                      }
                    />
                  </FormGroup>

                  {/* Advanced toggle */}
                  <button
                    type="button"
                    onClick={() => setShowAdvanced(!showAdvanced)}
                    className="flex items-center gap-1 text-xs text-indigo-400 hover:text-indigo-300"
                  >
                    {showAdvanced ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
                    高级设置
                  </button>

                  {showAdvanced && (
                    <div className="grid grid-cols-3 gap-3 rounded-lg border border-zinc-800/60 bg-zinc-950/50 p-4">
                      <FormGroup label="分辨率">
                        <select
                          className="form-input text-xs"
                          value={`${referenceGenForm.width}x${referenceGenForm.height}`}
                          onChange={(e) => {
                            const [w, h] = e.target.value.split("x").map(Number);
                            setReferenceGenForm((f) => ({ ...f, width: w, height: h }));
                          }}
                        >
                          <option value="1024x1024">1024x1024</option>
                          <option value="832x1216">832x1216</option>
                          <option value="896x1152">896x1152</option>
                          <option value="1216x832">1216x832</option>
                        </select>
                      </FormGroup>
                      <FormGroup label="推理步数">
                        <input
                          type="number"
                          className="form-input text-xs"
                          value={referenceGenForm.num_inference_steps}
                          onChange={(e) =>
                            setReferenceGenForm((f) => ({
                              ...f,
                              num_inference_steps: Number(e.target.value),
                            }))
                          }
                          min={1}
                          max={150}
                        />
                      </FormGroup>
                      <FormGroup label="引导系数">
                        <input
                          type="number"
                          className="form-input text-xs"
                          value={referenceGenForm.guidance_scale}
                          onChange={(e) =>
                            setReferenceGenForm((f) => ({
                              ...f,
                              guidance_scale: Number(e.target.value),
                            }))
                          }
                          min={1}
                          max={30}
                          step={0.5}
                        />
                      </FormGroup>
                      <FormGroup label="种子 (-1=随机)">
                        <input
                          type="number"
                          className="form-input text-xs"
                          value={referenceGenForm.seed}
                          onChange={(e) =>
                            setReferenceGenForm((f) => ({ ...f, seed: Number(e.target.value) }))
                          }
                        />
                      </FormGroup>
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

            {/* Reference gallery */}
            {workspace && workspace.references.length > 0 && (
              <SectionCard title={`已有参考图 (${workspace.references.length})`}>
                <div className="grid grid-cols-4 gap-3">
                  {workspace.references.map((ref, idx) => (
                    <div
                      key={ref.name}
                      className="group relative aspect-square overflow-hidden rounded-lg border border-zinc-800"
                    >
                      <img
                        src={ref.url}
                        alt={ref.name}
                        className="h-full w-full cursor-pointer object-cover"
                        onDoubleClick={() =>
                          openLightbox(
                            workspace.references.map((r) => ({ url: r.url, name: r.name })),
                            idx,
                          )
                        }
                      />
                      {/* Hover overlay */}
                      <div className="absolute inset-0 flex items-end bg-gradient-to-t from-black/60 to-transparent opacity-0 transition-opacity group-hover:opacity-100">
                        <span className="w-full truncate px-2 py-1 text-[10px] text-white">
                          {ref.name}
                        </span>
                      </div>
                      {/* Delete button */}
                      <button
                        type="button"
                        onClick={() => void deleteReference(ref.name)}
                        disabled={deletingFileName === ref.name}
                        className="absolute right-1.5 top-1.5 flex h-6 w-6 items-center justify-center rounded-full bg-red-500/80 text-white opacity-0 transition-opacity hover:bg-red-500 group-hover:opacity-100 disabled:opacity-50"
                        title="删除"
                      >
                        {deletingFileName === ref.name ? (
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

            {/* Status & next */}
            {workspace && (
              <div className="flex items-center gap-4 rounded-lg border border-zinc-800/60 bg-zinc-900/50 p-4">
                <div className="flex items-center gap-2 text-sm">
                  {workspace.references.length > 0 ? (
                    <CheckCircle2 className="h-4 w-4 text-emerald-500" />
                  ) : (
                    <ImagePlus className="h-4 w-4 text-zinc-500" />
                  )}
                  <span className="text-zinc-300">参考图: {workspace.references.length} 张</span>
                </div>
                <div className="flex items-center gap-2 text-sm text-zinc-500">
                  <span>生成: {workspace.counts.generated}</span>
                  <span>数据集: {workspace.counts.dataset}</span>
                </div>
                <div className="ml-auto">
                  <button
                    type="button"
                    onClick={() => setActiveView("generation")}
                    disabled={workspace.references.length === 0}
                    className="flex items-center gap-2 rounded-md bg-indigo-600 px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-indigo-500 disabled:opacity-50"
                  >
                    下一步：生成视角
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
