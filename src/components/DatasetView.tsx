import {
  ArrowRight,
  Check,
  Loader2,
  Save,
  Search,
  Sparkles,
  Tags,
  Trash2,
} from "lucide-react";
import { useMemo, useState } from "react";
import type { MediaItem } from "../lib/api";
import type { StudioStore } from "../hooks/useStudio";
import { cn } from "../lib/utils";
import { EmptyState, FormGroup, PrimaryButton, SectionCard } from "./ui";

export default function DatasetView({ store }: { store: StudioStore }) {
  const {
    workspace,
    selectedProject,
    guidance,
    captionDrafts,
    setCaptionDrafts,
    savingCaptionName,
    saveCaption,
    deleteDatasetImage,
    deletingFileName,
    batchCaption,
    isBatchingCaption,
    completionPercent,
    setActiveView,
    openLightbox,
  } = store;

  const [searchQuery, setSearchQuery] = useState("");
  const [selectedImageName, setSelectedImageName] = useState<string | null>(null);
  const [batchTag, setBatchTag] = useState("");
  const [batchMode, setBatchMode] = useState<"prepend" | "append" | "replace">("prepend");

  const dataset = workspace?.dataset ?? [];

  const filteredDataset = useMemo(() => {
    if (!searchQuery) return dataset;
    const q = searchQuery.toLowerCase();
    return dataset.filter(
      (img) =>
        img.name.toLowerCase().includes(q) ||
        (img.caption && img.caption.toLowerCase().includes(q)),
    );
  }, [dataset, searchQuery]);

  const selectedImage = dataset.find((d) => d.name === selectedImageName);
  const recommendedTarget = guidance?.recommended_target ?? 20;

  if (!selectedProject || !workspace) {
    return (
      <div className="flex flex-1 items-center justify-center">
        <EmptyState
          icon={<Tags />}
          title="请先选择项目"
          description="返回第一步选择项目并生成数据集"
        />
      </div>
    );
  }

  const handleAddTriggerWord = () => {
    if (!selectedProject) return;
    void batchCaption(
      { caption: selectedProject.trigger_word, mode: "prepend" },
    );
  };

  const handleBatchApply = () => {
    if (!batchTag.trim()) return;
    void batchCaption({ caption: batchTag.trim(), mode: batchMode });
    setBatchTag("");
  };

  return (
    <div className="flex flex-1 overflow-hidden">
      {/* Main grid */}
      <div className="flex flex-1 flex-col overflow-hidden">
        {/* Toolbar */}
        <div className="flex items-center justify-between border-b border-zinc-800/60 px-6 py-3">
          <div className="flex items-center gap-4">
            <h3 className="text-sm font-semibold text-zinc-100">
              数据集 ({dataset.length})
            </h3>
            {/* Progress */}
            <div className="flex items-center gap-2">
              <div className="h-1.5 w-32 overflow-hidden rounded-full bg-zinc-800">
                <div
                  className="h-full rounded-full bg-indigo-500 transition-all"
                  style={{ width: `${completionPercent}%` }}
                />
              </div>
              <span className="text-xs text-zinc-500">
                {dataset.length} / {recommendedTarget} 张
              </span>
            </div>
          </div>
          <div className="flex items-center gap-3">
            <div className="relative">
              <Search className="absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-zinc-600" />
              <input
                type="text"
                className="form-input w-48 pl-8 text-xs"
                placeholder="搜索..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
              />
            </div>
            <button
              type="button"
              onClick={() => setActiveView("training")}
              disabled={dataset.length === 0}
              className="flex items-center gap-2 rounded-md bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
            >
              下一步：训练
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        {/* Batch operations bar */}
        <div className="flex items-center gap-3 border-b border-zinc-800/60 px-6 py-2">
          <button
            type="button"
            onClick={handleAddTriggerWord}
            disabled={isBatchingCaption || dataset.length === 0}
            className="flex items-center gap-1.5 rounded-md border border-indigo-500/30 bg-indigo-500/10 px-3 py-1.5 text-xs text-indigo-400 hover:bg-indigo-500/20 disabled:opacity-50"
          >
            <Sparkles className="h-3 w-3" />
            全部添加触发词
          </button>
          <div className="flex items-center gap-2">
            <select
              className="form-input py-1 text-xs"
              value={batchMode}
              onChange={(e) => setBatchMode(e.target.value as "prepend" | "append" | "replace")}
            >
              <option value="prepend">前置</option>
              <option value="append">追加</option>
              <option value="replace">替换</option>
            </select>
            <input
              type="text"
              className="form-input w-48 py-1 text-xs"
              placeholder="批量标签..."
              value={batchTag}
              onChange={(e) => setBatchTag(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && handleBatchApply()}
            />
            <button
              type="button"
              onClick={handleBatchApply}
              disabled={isBatchingCaption || !batchTag.trim() || dataset.length === 0}
              className="rounded-md border border-zinc-700 px-3 py-1.5 text-xs text-zinc-400 hover:bg-zinc-800 disabled:opacity-50"
            >
              {isBatchingCaption ? (
                <Loader2 className="h-3 w-3 animate-spin" />
              ) : (
                "应用"
              )}
            </button>
          </div>
        </div>

        {/* Image grid */}
        <div className="flex-1 overflow-y-auto p-6">
          {filteredDataset.length === 0 ? (
            <EmptyState
              icon={<Tags />}
              title={dataset.length === 0 ? "数据集为空" : "没有匹配的结果"}
              description={
                dataset.length === 0
                  ? "返回生成步骤，选择图片加入数据集"
                  : "尝试其他搜索关键词"
              }
            />
          ) : (
            <div className="grid grid-cols-4 gap-3 xl:grid-cols-6">
              {filteredDataset.map((img, idx) => (
                <div
                  key={img.name}
                  className={cn(
                    "group relative aspect-square overflow-hidden rounded-lg border-2 transition-colors",
                    selectedImageName === img.name
                      ? "border-indigo-500"
                      : "border-zinc-800 hover:border-zinc-600",
                  )}
                >
                  <button
                    type="button"
                    onClick={() => setSelectedImageName(img.name)}
                    onDoubleClick={() =>
                      openLightbox(
                        dataset.map((d) => ({ url: d.url, name: d.name })),
                        idx,
                      )
                    }
                    className="h-full w-full"
                  >
                    <img
                      src={img.url}
                      alt={img.name}
                      className="h-full w-full object-cover"
                    />
                  </button>
                  {/* Caption indicator */}
                  <div className="absolute inset-x-0 bottom-0 flex items-center gap-1 bg-gradient-to-t from-black/70 to-transparent px-2 py-1.5">
                    <Tags className="h-3 w-3 text-zinc-400" />
                    <span className="truncate text-[10px] text-zinc-300">
                      {img.caption
                        ? img.caption.split(",").length + " tags"
                        : "无 caption"}
                    </span>
                  </div>
                  {/* Delete button */}
                  <button
                    type="button"
                    onClick={() => void deleteDatasetImage(img.name)}
                    disabled={deletingFileName === img.name}
                    className="absolute right-1.5 top-1.5 flex h-6 w-6 items-center justify-center rounded-full bg-red-500/80 text-white opacity-0 transition-opacity hover:bg-red-500 group-hover:opacity-100 disabled:opacity-50"
                    title="删除"
                  >
                    {deletingFileName === img.name ? (
                      <Loader2 className="h-3 w-3 animate-spin" />
                    ) : (
                      <Trash2 className="h-3 w-3" />
                    )}
                  </button>
                  {/* Selected indicator */}
                  {selectedImageName === img.name && (
                    <div className="absolute left-1.5 top-1.5 flex h-5 w-5 items-center justify-center rounded-full border border-indigo-500 bg-indigo-600">
                      <Check className="h-3 w-3 text-white" />
                    </div>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Right sidebar: Tag editor */}
      <div className="w-[360px] shrink-0 overflow-y-auto border-l border-zinc-800/60 bg-[#0c0c0e] p-5">
        {selectedImage ? (
          <div className="space-y-4">
            {/* Preview */}
            <div className="overflow-hidden rounded-lg border border-zinc-800">
              <img
                src={selectedImage.url}
                alt={selectedImage.name}
                className="w-full cursor-pointer object-contain"
                onDoubleClick={() => {
                  const idx = dataset.findIndex((d) => d.name === selectedImage.name);
                  openLightbox(
                    dataset.map((d) => ({ url: d.url, name: d.name })),
                    idx >= 0 ? idx : 0,
                  );
                }}
              />
            </div>

            {/* File info */}
            <div className="flex items-center justify-between">
              <div className="space-y-1">
                <p className="text-xs font-medium text-zinc-300">
                  {selectedImage.name}
                </p>
                <p className="text-[11px] text-zinc-600">
                  {(selectedImage.size_bytes / 1024).toFixed(0)} KB
                </p>
              </div>
              <button
                type="button"
                onClick={() => void deleteDatasetImage(selectedImage.name)}
                disabled={deletingFileName === selectedImage.name}
                className="flex items-center gap-1 rounded-md border border-red-500/30 px-2 py-1 text-xs text-red-400 hover:bg-red-500/10 disabled:opacity-50"
                title="删除此图"
              >
                {deletingFileName === selectedImage.name ? (
                  <Loader2 className="h-3 w-3 animate-spin" />
                ) : (
                  <Trash2 className="h-3 w-3" />
                )}
                删除
              </button>
            </div>

            {/* Caption editor */}
            <div>
              <label className="mb-1.5 flex items-center justify-between">
                <span className="text-xs font-medium text-zinc-400">
                  Caption / Tags
                </span>
                <button
                  type="button"
                  onClick={() => void saveCaption(selectedImage.name)}
                  disabled={savingCaptionName === selectedImage.name}
                  className="flex items-center gap-1 rounded-md bg-indigo-600 px-2.5 py-1 text-xs text-white hover:bg-indigo-500 disabled:opacity-50"
                >
                  {savingCaptionName === selectedImage.name ? (
                    <Loader2 className="h-3 w-3 animate-spin" />
                  ) : (
                    <Save className="h-3 w-3" />
                  )}
                  保存
                </button>
              </label>
              <textarea
                className="form-input h-40 resize-none text-xs leading-relaxed"
                placeholder="输入逗号分隔的标签..."
                value={captionDrafts[selectedImage.name] ?? ""}
                onChange={(e) =>
                  setCaptionDrafts((cur) => ({
                    ...cur,
                    [selectedImage.name]: e.target.value,
                  }))
                }
              />
            </div>

            {/* Tag pills */}
            {captionDrafts[selectedImage.name] && (
              <div className="flex flex-wrap gap-1">
                {captionDrafts[selectedImage.name]
                  .split(",")
                  .map((t) => t.trim())
                  .filter(Boolean)
                  .map((tag, i) => (
                    <span
                      key={`${tag}-${i}`}
                      className="rounded-full border border-zinc-800 bg-zinc-900 px-2 py-0.5 text-[10px] text-zinc-400"
                    >
                      {tag}
                    </span>
                  ))}
              </div>
            )}

            {/* Global tag frequency */}
            <SectionCard title="数据集全局标签频率" className="mt-4">
              <TagFrequencyList dataset={dataset} />
            </SectionCard>
          </div>
        ) : (
          <div className="flex h-full items-center justify-center">
            <p className="text-xs text-zinc-600">点击图片编辑 caption</p>
          </div>
        )}
      </div>
    </div>
  );
}

function TagFrequencyList({ dataset }: { dataset: MediaItem[] }) {
  const frequencies = useMemo(() => {
    const freq: Record<string, number> = {};
    for (const img of dataset) {
      if (!img.caption) continue;
      for (const tag of img.caption.split(",")) {
        const t = tag.trim();
        if (t) freq[t] = (freq[t] || 0) + 1;
      }
    }
    return Object.entries(freq)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 30);
  }, [dataset]);

  if (frequencies.length === 0) {
    return <p className="text-xs text-zinc-600">暂无标签</p>;
  }

  return (
    <div className="flex flex-wrap gap-1">
      {frequencies.map(([tag, count]) => (
        <span
          key={tag}
          className="rounded-full border border-zinc-800 bg-zinc-900 px-2 py-0.5 text-[10px] text-zinc-400"
        >
          {tag}{" "}
          <span className="text-zinc-600">{count}</span>
        </span>
      ))}
    </div>
  );
}
