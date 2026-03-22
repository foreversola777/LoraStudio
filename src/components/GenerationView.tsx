import {
  AlertCircle,
  ArrowRight,
  Check,
  CheckCircle2,
  Loader2,
  Sparkles,
} from "lucide-react";
import { useMemo } from "react";
import type { ViewTemplate } from "../lib/api";
import type { StudioStore } from "../hooks/useStudio";
import { cn } from "../lib/utils";
import { EmptyState, FormGroup, PrimaryButton, SectionCard } from "./ui";

const CATEGORY_LABELS: Record<string, string> = {
  core: "核心站姿",
  pose: "姿态变化",
  close_up: "面部特写",
  expression: "表情变化",
  detail: "服装细节",
};

const CATEGORY_ORDER = ["core", "pose", "close_up", "expression", "detail"];

export default function GenerationView({ store }: { store: StudioStore }) {
  const {
    workspace,
    selectedProject,
    viewTemplates,
    generationForm,
    setGenerationForm,
    selectedTemplateIds,
    setSelectedTemplateIds,
    selectedGeneratedNames,
    toggleGeneratedSelection,
    selectAllGenerated,
    clearGeneratedSelection,
    isGenerating,
    isImporting,
    generate,
    importSelected,
    setActiveView,
    openLightbox,
  } = store;

  const groupedTemplates = useMemo(() => {
    const groups: Record<string, ViewTemplate[]> = {};
    for (const t of viewTemplates) {
      (groups[t.category] ??= []).push(t);
    }
    return CATEGORY_ORDER.filter((c) => groups[c]).map((c) => ({
      category: c,
      label: CATEGORY_LABELS[c] ?? c,
      templates: groups[c],
    }));
  }, [viewTemplates]);

  const toggleTemplate = (id: string) => {
    setSelectedTemplateIds((cur) =>
      cur.includes(id) ? cur.filter((t) => t !== id) : [...cur, id],
    );
  };

  const toggleGroup = (templates: ViewTemplate[]) => {
    const ids = templates.map((t) => t.id);
    const allSelected = ids.every((id) => selectedTemplateIds.includes(id));
    if (allSelected) {
      setSelectedTemplateIds((cur) => cur.filter((id) => !ids.includes(id)));
    } else {
      setSelectedTemplateIds((cur) => [...new Set([...cur, ...ids])]);
    }
  };

  if (!selectedProject || !workspace) {
    return (
      <div className="flex flex-1 items-center justify-center">
        <EmptyState icon={<Sparkles />} title="请先选择项目并上传参考图" description="返回第一步选择项目" />
      </div>
    );
  }

  const noRefs = workspace.references.length === 0;

  return (
    <div className="flex flex-1 overflow-hidden">
      {/* Left: Templates + params */}
      <div className="w-[400px] shrink-0 overflow-y-auto border-r border-zinc-800/60 p-6">
        <div className="space-y-5">
          <div>
            <h2 className="text-lg font-semibold text-zinc-100">生成白底训练视角</h2>
            <p className="mt-1 text-xs text-zinc-500">
              选择要生成的视角模板，然后点击生成
            </p>
          </div>

          {noRefs && (
            <div className="flex items-center gap-2 rounded-lg border border-yellow-500/20 bg-yellow-500/5 p-3 text-xs text-yellow-300">
              <AlertCircle className="h-4 w-4 shrink-0" />
              请先上传参考图再生成视角
            </div>
          )}

          {/* Template selection */}
          <SectionCard
            title="视角模板"
            subtitle={`已选 ${selectedTemplateIds.length} / ${viewTemplates.length} 个`}
          >
            <div className="space-y-4">
              {groupedTemplates.map((group) => {
                const groupIds = group.templates.map((t) => t.id);
                const allChecked = groupIds.every((id) => selectedTemplateIds.includes(id));
                const someChecked = groupIds.some((id) => selectedTemplateIds.includes(id));

                return (
                  <div key={group.category}>
                    {/* Group header */}
                    <button
                      type="button"
                      onClick={() => toggleGroup(group.templates)}
                      className="mb-2 flex w-full items-center gap-2 text-left"
                    >
                      <div
                        className={cn(
                          "flex h-4 w-4 items-center justify-center rounded border transition-colors",
                          allChecked
                            ? "border-indigo-500 bg-indigo-600"
                            : someChecked
                              ? "border-indigo-500/50 bg-indigo-600/30"
                              : "border-zinc-700",
                        )}
                      >
                        {(allChecked || someChecked) && <Check className="h-3 w-3 text-white" />}
                      </div>
                      <span className="text-xs font-semibold uppercase tracking-wider text-indigo-400">
                        {group.label} ({group.templates.length})
                      </span>
                    </button>
                    {/* Templates */}
                    <div className="space-y-1 pl-6">
                      {group.templates.map((t) => {
                        const checked = selectedTemplateIds.includes(t.id);
                        return (
                          <button
                            key={t.id}
                            type="button"
                            onClick={() => toggleTemplate(t.id)}
                            className={cn(
                              "flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left transition-colors",
                              checked ? "bg-indigo-500/10" : "hover:bg-zinc-800/50",
                            )}
                          >
                            <div
                              className={cn(
                                "flex h-3.5 w-3.5 items-center justify-center rounded border transition-colors",
                                checked ? "border-indigo-500 bg-indigo-600" : "border-zinc-700",
                              )}
                            >
                              {checked && <Check className="h-2.5 w-2.5 text-white" />}
                            </div>
                            <span className="text-xs text-zinc-300">{t.label}</span>
                            <span className="ml-auto rounded bg-zinc-800 px-1.5 py-0.5 text-[10px] text-zinc-500">
                              {t.shot_type}
                            </span>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                );
              })}
            </div>
          </SectionCard>

          {/* Generation parameters */}
          <SectionCard title="生成参数">
            <div className="space-y-3">
              <FormGroup label="反向提示词">
                <textarea
                  className="form-input h-20 resize-none text-xs"
                  value={generationForm.negative_prompt}
                  onChange={(e) => setGenerationForm((f) => ({ ...f, negative_prompt: e.target.value }))}
                />
              </FormGroup>
              <div className="grid grid-cols-3 gap-3">
                <FormGroup label="推理步数">
                  <input
                    type="number"
                    className="form-input text-xs"
                    value={generationForm.num_inference_steps}
                    onChange={(e) => setGenerationForm((f) => ({ ...f, num_inference_steps: Number(e.target.value) }))}
                    min={1}
                    max={100}
                  />
                </FormGroup>
                <FormGroup label="引导系数">
                  <input
                    type="number"
                    className="form-input text-xs"
                    value={generationForm.guidance_scale}
                    onChange={(e) => setGenerationForm((f) => ({ ...f, guidance_scale: Number(e.target.value) }))}
                    min={0}
                    max={30}
                    step={0.5}
                  />
                </FormGroup>
                <FormGroup label="True CFG">
                  <input
                    type="number"
                    className="form-input text-xs"
                    value={generationForm.true_cfg_scale}
                    onChange={(e) => setGenerationForm((f) => ({ ...f, true_cfg_scale: Number(e.target.value) }))}
                    min={0}
                    max={30}
                    step={0.5}
                  />
                </FormGroup>
              </div>
            </div>
          </SectionCard>

          <PrimaryButton
            loading={isGenerating}
            disabled={noRefs || selectedTemplateIds.length === 0}
            onClick={() => void generate()}
            className="w-full"
          >
            <Sparkles className="h-4 w-4" />
            {isGenerating ? "生成中..." : `生成 ${selectedTemplateIds.length} 个视角`}
          </PrimaryButton>
          <p className="text-center text-xs text-zinc-600">参考图: {workspace.references.length} 张</p>
        </div>
      </div>

      {/* Right: Generated results */}
      <div className="flex-1 overflow-y-auto p-6">
        {workspace.generated.length === 0 ? (
          isGenerating ? (
            <div className="flex flex-col items-center justify-center py-20">
              <div className="relative mb-6">
                <div className="h-20 w-20 animate-spin rounded-full border-4 border-zinc-800 border-t-indigo-500" />
                <Sparkles className="absolute left-1/2 top-1/2 h-6 w-6 -translate-x-1/2 -translate-y-1/2 text-indigo-400" />
              </div>
              <p className="text-sm font-medium text-zinc-300">正在生成白底训练视角...</p>
              <p className="mt-1 text-xs text-zinc-600">这可能需要几分钟</p>
            </div>
          ) : (
            <EmptyState icon={<Sparkles />} title="还没有生成结果" description="配置模板和参数后点击「生成」" />
          )
        ) : (
          <div className="space-y-4">
            {/* Toolbar */}
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-3">
                <h3 className="text-sm font-semibold text-zinc-100">
                  生成结果 ({workspace.generated.length})
                </h3>
                <span className="text-xs text-zinc-500">已选 {selectedGeneratedNames.length} 张</span>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={selectAllGenerated}
                  className="rounded-md border border-zinc-800 px-3 py-1.5 text-xs text-zinc-400 hover:bg-zinc-800"
                >
                  全选
                </button>
                <button
                  type="button"
                  onClick={clearGeneratedSelection}
                  className="rounded-md border border-zinc-800 px-3 py-1.5 text-xs text-zinc-400 hover:bg-zinc-800"
                >
                  清除
                </button>
              </div>
            </div>

            {/* Image grid */}
            <div className="grid grid-cols-3 gap-3 xl:grid-cols-4">
              {workspace.generated.map((img, idx) => {
                const selected = selectedGeneratedNames.includes(img.name);
                return (
                  <button
                    key={img.name}
                    type="button"
                    onClick={() => toggleGeneratedSelection(img.name)}
                    onDoubleClick={() =>
                      openLightbox(
                        workspace.generated.map((g) => ({ url: g.url, name: g.name })),
                        idx,
                      )
                    }
                    className={cn(
                      "group relative aspect-square overflow-hidden rounded-lg border-2 transition-colors",
                      selected
                        ? "border-indigo-500 shadow-lg shadow-indigo-500/20"
                        : "border-zinc-800 hover:border-zinc-600",
                    )}
                  >
                    <img src={img.url} alt={img.name} className="h-full w-full object-cover" />
                    <div
                      className={cn(
                        "absolute left-2 top-2 flex h-5 w-5 items-center justify-center rounded-full border transition-colors",
                        selected ? "border-indigo-500 bg-indigo-600" : "border-zinc-600 bg-zinc-900/80",
                      )}
                    >
                      {selected && <Check className="h-3 w-3 text-white" />}
                    </div>
                    <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/60 to-transparent px-2 py-1">
                      <span className="text-[10px] text-white/80">{img.name}</span>
                    </div>
                  </button>
                );
              })}
            </div>

            {/* Import bar */}
            <div className="flex items-center justify-between rounded-lg border border-zinc-800/60 bg-zinc-900/50 p-4">
              <div className="text-sm text-zinc-400">
                选中 {selectedGeneratedNames.length} 张 → 加入训练数据集
              </div>
              <div className="flex items-center gap-3">
                <PrimaryButton
                  loading={isImporting}
                  disabled={selectedGeneratedNames.length === 0}
                  onClick={() => void importSelected()}
                >
                  <CheckCircle2 className="h-4 w-4" />
                  加入数据集
                </PrimaryButton>
                <button
                  type="button"
                  onClick={() => setActiveView("dataset")}
                  className="flex items-center gap-2 rounded-md border border-zinc-800 px-4 py-2 text-sm text-zinc-400 transition-colors hover:bg-zinc-800"
                >
                  下一步
                  <ArrowRight className="h-4 w-4" />
                </button>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
