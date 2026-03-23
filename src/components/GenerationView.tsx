import {
  AlertCircle,
  ArrowRight,
  Check,
  CheckCircle2,
  Sparkles,
} from "lucide-react";
import { useMemo } from "react";
import type { ViewTemplate } from "../lib/api";
import type { StudioStore } from "../hooks/useStudio";
import { cn } from "../lib/utils";
import { EmptyState, FormGroup, PrimaryButton, SectionCard } from "./ui";

const categoryLabels: Record<string, string> = {
  core: "核心视图",
  pose: "姿势变化",
  close_up: "特写",
  expression: "表情",
  detail: "细节",
};

const categoryOrder = ["core", "pose", "close_up", "expression", "detail"];

function isLightningModel(modelPath: string | null | undefined) {
  return modelPath ? modelPath.toLowerCase().includes("lightning") : false;
}

function isLightningLora(loraPath: string | null | undefined) {
  return loraPath ? /lightning/i.test(loraPath) && /qwen[-_]?image[-_]?edit/i.test(loraPath) : false;
}

function isOfficialScaledFp8Base(modelPath: string | null | undefined) {
  return modelPath ? /qwen_image_edit_2511_fp8_e4m3fn_scaled\.safetensors/i.test(modelPath) : false;
}

function isUnsupportedNativeLightningSingleFile(modelPath: string | null | undefined) {
  return modelPath
    ? /lightning/i.test(modelPath) && /fp8/i.test(modelPath) && /scaled/i.test(modelPath) && /\.safetensors$/i.test(modelPath)
    : false;
}

function lightningStepCount(path: string | null | undefined) {
  const match = path?.match(/(\d+)steps/i);
  return match ? Number(match[1]) : 8;
}

function isMultiAnglesLora(loraPath: string | null | undefined) {
  return loraPath ? /multiple-angles|multi-angle/i.test(loraPath) : false;
}

export default function GenerationView({ store }: { store: StudioStore }) {
  const {
    catalog,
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
    for (const template of viewTemplates) {
      (groups[template.category] ??= []).push(template);
    }
    return categoryOrder
      .filter((category) => groups[category])
      .map((category) => ({
        category,
        label: categoryLabels[category] ?? category,
        templates: groups[category],
      }));
  }, [viewTemplates]);

  const toggleTemplate = (id: string) => {
    setSelectedTemplateIds((current) =>
      current.includes(id) ? current.filter((item) => item !== id) : [...current, id],
    );
  };

  const toggleGroup = (templates: ViewTemplate[]) => {
    const ids = templates.map((template) => template.id);
    const allSelected = ids.every((id) => selectedTemplateIds.includes(id));
    if (allSelected) {
      setSelectedTemplateIds((current) => current.filter((id) => !ids.includes(id)));
    } else {
      setSelectedTemplateIds((current) => [...new Set([...current, ...ids])]);
    }
  };

  if (!selectedProject || !workspace) {
    return (
      <div className="flex flex-1 items-center justify-center">
        <EmptyState icon={<Sparkles />} title="先选择一个项目" description="先准备好参考图，再进入视图生成。" />
      </div>
    );
  }

  const noReferences = workspace.references.length === 0;
  const selectedLightning = isLightningModel(generationForm.qwen_model_id) || isLightningLora(generationForm.qwen_edit_lora_path);
  const selectedLightningSteps = lightningStepCount(generationForm.qwen_edit_lora_path ?? generationForm.qwen_model_id);
  const selectedMultiAnglesLora = isMultiAnglesLora(generationForm.qwen_edit_lora_path);
  const unsupportedNativeLightning = isUnsupportedNativeLightningSingleFile(generationForm.qwen_model_id);
  const selectedOfficialScaledFp8Base = isOfficialScaledFp8Base(generationForm.qwen_model_id);

  return (
    <div className="flex flex-1 overflow-hidden">
      <div className="w-[420px] shrink-0 overflow-y-auto border-r border-zinc-800/60 p-6">
        <div className="space-y-5">
          <div>
            <h2 className="text-lg font-semibold text-zinc-100">基于参考图生成白底训练图</h2>
            <p className="mt-1 text-xs text-zinc-500">
              这里会使用你选择的 Qwen Edit 模型，根据参考图和视图模板批量生成训练图。
            </p>
          </div>

          {noReferences && (
            <div className="flex items-center gap-2 rounded-lg border border-yellow-500/20 bg-yellow-500/5 p-3 text-xs text-yellow-300">
              <AlertCircle className="h-4 w-4 shrink-0" />
              当前项目还没有参考图，先去上传或生成参考图。
            </div>
          )}

          <SectionCard title="Qwen Edit 模型">
            <FormGroup label="当前模型">
              <select
                className="form-input text-xs"
                value={generationForm.qwen_model_id ?? ""}
                onChange={(event) =>
                  setGenerationForm((current) => {
                    const nextModelId = event.target.value || null;
                    if (!nextModelId) {
                      return { ...current, qwen_model_id: null };
                    }
                    if (!isLightningModel(nextModelId)) {
                      return { ...current, qwen_model_id: nextModelId };
                    }
                    return {
                      ...current,
                      qwen_model_id: nextModelId,
                      num_inference_steps: lightningStepCount(nextModelId),
                      guidance_scale: 1,
                      true_cfg_scale: 1,
                    };
                  })
                }
              >
                {catalog?.qwen_edit_models.map((item) => (
                  <option key={item.path} value={item.path}>
                    {item.source === "configured" ? item.label : item.relative_path}
                  </option>
                ))}
              </select>
            </FormGroup>
            {selectedOfficialScaledFp8Base && (
              <div className="rounded-lg border border-emerald-500/20 bg-emerald-500/5 p-3 text-[11px] leading-5 text-emerald-200">
                当前选中的是官方 scaled FP8 base。对于“保留 FP8、同时走官方兼容 Lightning 路线”，推荐组合是：
                `qwen_image_edit_2511_fp8_e4m3fn_scaled.safetensors` +
                `Qwen-Image-Edit-2511-Lightning-8steps-V1.0-fp32.safetensors`。
              </div>
            )}
            {selectedLightning && (
              <div className="rounded-lg border border-emerald-500/20 bg-emerald-500/5 p-3 text-[11px] leading-5 text-emerald-200">
                当前是 Lightning 加速流程。项目会按官方推荐自动套用：`{selectedLightningSteps}` steps / Guidance 1 /
                True CFG 1。推荐搭配官方 scaled FP8 base 或 `Qwen/Qwen-Image-Edit-2511` 基础模型使用，而不是 fused Lightning 单文件。
              </div>
            )}
            {unsupportedNativeLightning && (
              <div className="rounded-lg border border-red-500/20 bg-red-500/5 p-3 text-[11px] leading-5 text-red-200">
                当前选中的是 fused scaled FP8 Lightning 单文件。这个模型在本项目当前的原生 Diffusers 后端里不作为稳定支持路径，
                可能在 Windows 上直接把 Python 进程带崩。请改用基础模型 `Qwen/Qwen-Image-Edit-2511` 加 Lightning LoRA，
                或改用 LightX2V 运行该单文件模型。
              </div>
            )}
          </SectionCard>

          <SectionCard title="Qwen Edit LoRA">
            <div className="space-y-3">
              <FormGroup label="编辑 LoRA">
                <select
                  className="form-input text-xs"
                  value={generationForm.qwen_edit_lora_path ?? ""}
                  onChange={(event) =>
                    setGenerationForm((current) => {
                      const nextPath = event.target.value || null;
                      const nextIsLightning = isLightningLora(nextPath);
                      return {
                        ...current,
                        qwen_edit_lora_path: nextPath,
                        qwen_edit_lora_scale: isMultiAnglesLora(nextPath) ? 0.9 : current.qwen_edit_lora_scale,
                        num_inference_steps: nextIsLightning ? lightningStepCount(nextPath) : current.num_inference_steps,
                        guidance_scale: nextIsLightning ? 1 : current.guidance_scale,
                        true_cfg_scale: nextIsLightning ? 1 : current.true_cfg_scale,
                      };
                    })
                  }
                >
                  <option value="">不使用</option>
                  {catalog?.qwen_edit_loras.map((item) => (
                    <option key={item.path} value={item.path}>
                      {item.relative_path}
                    </option>
                  ))}
                </select>
              </FormGroup>

              {generationForm.qwen_edit_lora_path && (
                <FormGroup label="LoRA 强度">
                  <input
                    type="number"
                    className="form-input text-xs"
                    value={generationForm.qwen_edit_lora_scale}
                    onChange={(event) =>
                      setGenerationForm((current) => ({
                        ...current,
                        qwen_edit_lora_scale: Number(event.target.value),
                      }))
                    }
                    min={0}
                    max={2}
                    step={0.05}
                  />
                </FormGroup>
              )}

              {isLightningLora(generationForm.qwen_edit_lora_path) && (
                <div className="rounded-lg border border-emerald-500/20 bg-emerald-500/5 p-3 text-[11px] leading-5 text-emerald-200">
                  当前选中的是 Qwen Edit Lightning LoRA。这是本项目当前对齐官方资料的规范路径：
                  基础模型使用 `Qwen/Qwen-Image-Edit-2511`，或者官方 scaled FP8 base；Lightning 则通过 LoRA 挂载。
                </div>
              )}

              {selectedMultiAnglesLora && (
                <div className="rounded-lg border border-sky-500/20 bg-sky-500/5 p-3 text-[11px] leading-5 text-sky-200">
                  当前 LoRA 会自动把每个模板转成官方推荐的 camera prompt，例如
                  `&lt;sks&gt; front-left quarter view eye-level shot wide shot`，再拼回原模板 prompt。
                  推荐强度是 `0.8-1.0`，默认 `0.9`。官方示例基于基础 `Qwen/Qwen-Image-Edit-2511`，不是
                  Lightning。
                </div>
              )}

              {selectedMultiAnglesLora && selectedLightning && (
                <div className="rounded-lg border border-amber-500/20 bg-amber-500/5 p-3 text-[11px] leading-5 text-amber-200">
                  当前同时选择了 Lightning 和 Multiple-Angles LoRA。这个组合在本项目里允许使用，但官方 LoRA
                  示例是基于基础 Qwen Edit 模型验证的；如果你更看重角度控制稳定性，优先用 FP8 基础模型。
                </div>
              )}
            </div>
          </SectionCard>

          <SectionCard
            title="视图模板"
            subtitle={`已选择 ${selectedTemplateIds.length} / ${viewTemplates.length} 个模板`}
          >
            <div className="space-y-4">
              {groupedTemplates.map((group) => {
                const groupIds = group.templates.map((template) => template.id);
                const allSelected = groupIds.every((id) => selectedTemplateIds.includes(id));
                const partiallySelected = groupIds.some((id) => selectedTemplateIds.includes(id));

                return (
                  <div key={group.category}>
                    <button
                      type="button"
                      onClick={() => toggleGroup(group.templates)}
                      className="mb-2 flex w-full items-center gap-2 text-left"
                    >
                      <div
                        className={cn(
                          "flex h-4 w-4 items-center justify-center rounded border transition-colors",
                          allSelected
                            ? "border-indigo-500 bg-indigo-600"
                            : partiallySelected
                              ? "border-indigo-500/50 bg-indigo-600/30"
                              : "border-zinc-700",
                        )}
                      >
                        {(allSelected || partiallySelected) && <Check className="h-3 w-3 text-white" />}
                      </div>
                      <span className="text-xs font-semibold uppercase tracking-wider text-indigo-400">
                        {group.label} ({group.templates.length})
                      </span>
                    </button>
                    <div className="space-y-1 pl-6">
                      {group.templates.map((template) => {
                        const checked = selectedTemplateIds.includes(template.id);
                        return (
                          <button
                            key={template.id}
                            type="button"
                            onClick={() => toggleTemplate(template.id)}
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
                            <span className="text-xs text-zinc-300">{template.label}</span>
                            <span className="ml-auto rounded bg-zinc-800 px-1.5 py-0.5 text-[10px] text-zinc-500">
                              {template.shot_type}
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

          <SectionCard title="生成参数">
            <div className="space-y-3">
              <FormGroup label="Negative Prompt">
                <textarea
                  className="form-input h-20 resize-none text-xs"
                  value={generationForm.negative_prompt}
                  onChange={(event) =>
                    setGenerationForm((current) => ({ ...current, negative_prompt: event.target.value }))
                  }
                />
              </FormGroup>
              <div className="grid grid-cols-3 gap-3">
                <FormGroup label="Steps">
                  <input
                    type="number"
                    className="form-input text-xs"
                    value={generationForm.num_inference_steps}
                    onChange={(event) =>
                      setGenerationForm((current) => ({
                        ...current,
                        num_inference_steps: Number(event.target.value),
                      }))
                    }
                    min={1}
                    max={100}
                  />
                </FormGroup>
                <FormGroup label="Guidance">
                  <input
                    type="number"
                    className="form-input text-xs"
                    value={generationForm.guidance_scale}
                    onChange={(event) =>
                      setGenerationForm((current) => ({
                        ...current,
                        guidance_scale: Number(event.target.value),
                      }))
                    }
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
                    onChange={(event) =>
                      setGenerationForm((current) => ({
                        ...current,
                        true_cfg_scale: Number(event.target.value),
                      }))
                    }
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
            disabled={noReferences || selectedTemplateIds.length === 0 || unsupportedNativeLightning}
            onClick={() => void generate()}
            className="w-full"
          >
            <Sparkles className="h-4 w-4" />
            {isGenerating ? "生成中..." : unsupportedNativeLightning ? "当前模型不支持原生生成" : `生成 ${selectedTemplateIds.length} 个视图模板`}
          </PrimaryButton>
          <p className="text-center text-xs text-zinc-600">当前参考图：{workspace.references.length} 张</p>
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-6">
        {workspace.generated.length === 0 ? (
          <EmptyState
            icon={<Sparkles />}
            title="还没有生成结果"
            description={isGenerating ? "Qwen Edit 正在生成图像，请稍等。" : "选择模板并开始生成。"}
          />
        ) : (
          <div className="space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-3">
                <h3 className="text-sm font-semibold text-zinc-100">生成结果 ({workspace.generated.length})</h3>
                <span className="text-xs text-zinc-500">已选择 {selectedGeneratedNames.length} 张</span>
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
                  清空
                </button>
              </div>
            </div>

            <div className="grid grid-cols-3 gap-3 xl:grid-cols-4">
              {workspace.generated.map((image, index) => {
                const selected = selectedGeneratedNames.includes(image.name);
                return (
                  <button
                    key={image.name}
                    type="button"
                    onClick={() => toggleGeneratedSelection(image.name)}
                    onDoubleClick={() =>
                      openLightbox(
                        workspace.generated.map((item) => ({ url: item.url, name: item.name })),
                        index,
                      )
                    }
                    className={cn(
                      "group relative aspect-square overflow-hidden rounded-lg border-2 transition-colors",
                      selected ? "border-indigo-500 shadow-lg shadow-indigo-500/20" : "border-zinc-800 hover:border-zinc-600",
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
                  </button>
                );
              })}
            </div>

            <div className="flex items-center justify-between rounded-lg border border-zinc-800/60 bg-zinc-900/50 p-4">
              <div className="text-sm text-zinc-400">选中的图像会复制到数据集目录，并保留 caption 编辑流程。</div>
              <div className="flex items-center gap-3">
                <PrimaryButton
                  loading={isImporting}
                  disabled={selectedGeneratedNames.length === 0}
                  onClick={() => void importSelected()}
                >
                  <CheckCircle2 className="h-4 w-4" />
                  导入数据集
                </PrimaryButton>
                <button
                  type="button"
                  onClick={() => setActiveView("dataset")}
                  className="flex items-center gap-2 rounded-md border border-zinc-800 px-4 py-2 text-sm text-zinc-400 transition-colors hover:bg-zinc-800"
                >
                  进入打标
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
