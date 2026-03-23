import {
  ArrowRight,
  Check,
  CheckSquare,
  ExternalLink,
  FolderOpen,
  ImagePlus,
  Loader2,
  Minus,
  Plus,
  RefreshCw,
  Save,
  Search,
  Sparkles,
  Square,
  Tags,
  Trash2,
} from "lucide-react";
import { useCallback, useMemo, useRef, useState } from "react";
import type { MediaItem } from "../lib/api";
import type { StudioStore } from "../hooks/useStudio";
import { cn } from "../lib/utils";
import { EmptyState, FormGroup, PrimaryButton, SectionCard } from "./ui";

type EditOp = "prepend" | "append" | "search_replace" | "delete";

function captionModelLabel(path: string, source?: "local" | "configured", relativePath?: string, label?: string) {
  if (source === "configured" && label) {
    return label;
  }
  return relativePath || path;
}

export default function DatasetView({ store }: { store: StudioStore }) {
  const {
    catalog,
    workspace,
    selectedProject,
    guidance,
    captionDrafts,
    setCaptionDrafts,
    savingCaptionName,
    saveCaption,
    deleteDatasetImage,
    removeDatasetImageFromView,
    refreshWorkspace,
    openProjectFolder,
    deletingFileName,
    batchCaption,
    autoCaption,
    autoCaptionForm,
    setAutoCaptionForm,
    isAutoCaptioning,
    isBatchingCaption,
    isUploadingDataset,
    uploadDatasetImages,
    isImportingFolder,
    importDatasetFolder,
    completionPercent,
    setActiveView,
    openLightbox,
  } = store;

  const [searchQuery, setSearchQuery] = useState("");
  const [selectedImageNames, setSelectedImageNames] = useState<Set<string>>(new Set());
  const [focusedImageName, setFocusedImageName] = useState<string | null>(null);
  const [showAutoCaptionConfig, setShowAutoCaptionConfig] = useState(false);
  const [isSavingSelected, setIsSavingSelected] = useState(false);
  const datasetUploadInputRef = useRef<HTMLInputElement | null>(null);
  const lastClickedRef = useRef<string | null>(null);

  // Edit operations state
  const [editOp, setEditOp] = useState<EditOp>("prepend");
  const [editValue, setEditValue] = useState("");
  const [editSearch, setEditSearch] = useState("");

  const dataset = workspace?.dataset ?? [];

  const filteredDataset = useMemo(() => {
    if (!searchQuery) {
      return dataset;
    }
    const query = searchQuery.toLowerCase();
    return dataset.filter(
      (image) =>
        image.name.toLowerCase().includes(query) ||
        (image.caption && image.caption.toLowerCase().includes(query)),
    );
  }, [dataset, searchQuery]);

  const focusedImage = dataset.find((image) => image.name === focusedImageName);
  const recommendedTarget = guidance?.recommended_target ?? 20;
  const isGgufCaptionModel = (autoCaptionForm.model_id ?? "").toLowerCase().endsWith(".gguf");

  const selectedCount = selectedImageNames.size;
  const allSelected = dataset.length > 0 && selectedCount === dataset.length;
  const someSelected = selectedCount > 0;

  // Target names for batch operations: selected if any, otherwise all
  const targetNames = someSelected ? Array.from(selectedImageNames) : undefined;
  const targetLabel = someSelected ? `选中 ${selectedCount} 张` : "全部";

  const handleImageClick = useCallback(
    (imageName: string, event: React.MouseEvent) => {
      setFocusedImageName(imageName);

      if (event.ctrlKey || event.metaKey) {
        setSelectedImageNames((current) => {
          const next = new Set(current);
          if (next.has(imageName)) {
            next.delete(imageName);
          } else {
            next.add(imageName);
          }
          return next;
        });
      } else if (event.shiftKey && lastClickedRef.current) {
        const names = filteredDataset.map((item) => item.name);
        const start = names.indexOf(lastClickedRef.current);
        const end = names.indexOf(imageName);
        if (start >= 0 && end >= 0) {
          const from = Math.min(start, end);
          const to = Math.max(start, end);
          setSelectedImageNames((current) => {
            const next = new Set(current);
            for (let i = from; i <= to; i++) {
              next.add(names[i]);
            }
            return next;
          });
        }
      } else {
        // Click same image again → deselect
        if (selectedImageNames.size === 1 && selectedImageNames.has(imageName)) {
          setSelectedImageNames(new Set());
          setFocusedImageName(null);
          lastClickedRef.current = null;
          return;
        }
        setSelectedImageNames(new Set([imageName]));
      }

      lastClickedRef.current = imageName;
    },
    [filteredDataset, selectedImageNames],
  );

  const toggleSelectAll = () => {
    if (allSelected) {
      setSelectedImageNames(new Set());
    } else {
      setSelectedImageNames(new Set(dataset.map((item) => item.name)));
    }
  };

  const handleImportProjectDataset = () => {
    if (!selectedProject) return;
    void refreshWorkspace();
  };

  const handleEditApply = () => {
    if (editOp === "search_replace") {
      if (!editSearch.trim()) return;
      void batchCaption({ caption: editValue, mode: "search_replace", search: editSearch }, targetNames);
    } else if (editOp === "delete") {
      if (!editValue.trim()) return;
      void batchCaption({ caption: editValue.trim(), mode: "delete" }, targetNames);
      setEditValue("");
    } else {
      if (!editValue.trim()) return;
      void batchCaption({ caption: editValue.trim(), mode: editOp }, targetNames);
      setEditValue("");
    }
  };

  const handleAutoCaption = () => {
    void autoCaption(targetNames);
  };

  const handleRemoveSelected = () => {
    removeDatasetImageFromView(Array.from(selectedImageNames));
    setSelectedImageNames(new Set());
    setFocusedImageName(null);
  };

  const handleSaveSelected = async () => {
    const names = someSelected ? Array.from(selectedImageNames) : [];
    if (names.length === 0) return;
    setIsSavingSelected(true);
    for (const name of names) {
      await saveCaption(name);
    }
    setIsSavingSelected(false);
  };

  const handleCaptionModelChange = (value: string) => {
    setAutoCaptionForm((current) => {
      const nextModelId = value || null;
      const nextIsGguf = (nextModelId ?? "").toLowerCase().endsWith(".gguf");
      return {
        ...current,
        model_id: nextModelId,
        quantization: nextIsGguf ? "none" : current.quantization,
      };
    });
  };

  if (!selectedProject || !workspace) {
    return (
      <div className="flex flex-1 items-center justify-center">
        <EmptyState icon={<Tags />} title="先选择项目" description="在这里整理数据集并进行自动打标。" />
      </div>
    );
  }

  const uncaptionedCount = dataset.filter((item) => !item.caption).length;
  const captionedCount = dataset.length - uncaptionedCount;

  return (
    <div className="flex flex-1 overflow-hidden">
      <div className="flex flex-1 flex-col overflow-hidden">
        {/* Header: Title + Import + Search */}
        <div className="flex items-center justify-between border-b border-zinc-800/60 px-5 py-2.5">
          <div className="flex items-center gap-3">
            <h3 className="text-sm font-semibold text-zinc-100">数据集</h3>
            <div className="flex items-center gap-1.5">
              <div className="h-1.5 w-24 overflow-hidden rounded-full bg-zinc-800">
                <div className="h-full rounded-full bg-indigo-500 transition-all" style={{ width: `${completionPercent}%` }} />
              </div>
              <span className="text-[11px] text-zinc-500">{dataset.length}/{recommendedTarget}</span>
            </div>
            {dataset.length > 0 && (
              <>
                <span className="text-[11px] text-emerald-500">{captionedCount} 已打标</span>
                {uncaptionedCount > 0 && <span className="text-[11px] text-amber-500">{uncaptionedCount} 未打标</span>}
              </>
            )}
          </div>
          <div className="flex items-center gap-1.5">
            <input
              ref={datasetUploadInputRef}
              type="file"
              className="hidden"
              accept="image/*"
              multiple
              onChange={(event) => void uploadDatasetImages(event)}
              disabled={isUploadingDataset}
            />
            <button
              type="button"
              onClick={() => void openProjectFolder("dataset")}
              className="flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-xs text-zinc-500 hover:bg-zinc-800 hover:text-zinc-300"
              title="在资源管理器中打开项目数据集目录"
            >
              <ExternalLink className="h-3 w-3" />
              打开项目数据集目录
            </button>
            <button
              type="button"
              onClick={handleImportProjectDataset}
              disabled={isImportingFolder}
              className="flex items-center gap-1.5 rounded-md border border-zinc-700 px-2.5 py-1.5 text-xs text-zinc-300 hover:bg-zinc-800 disabled:opacity-50"
            >
              {isImportingFolder ? <Loader2 className="h-3 w-3 animate-spin" /> : <FolderOpen className="h-3 w-3" />}
              导入项目数据集
            </button>
            <button
              type="button"
              onClick={() => datasetUploadInputRef.current?.click()}
              disabled={isUploadingDataset}
              className="flex items-center gap-1.5 rounded-md border border-zinc-700 px-2.5 py-1.5 text-xs text-zinc-300 hover:bg-zinc-800 disabled:opacity-50"
            >
              {isUploadingDataset ? <Loader2 className="h-3 w-3 animate-spin" /> : <ImagePlus className="h-3 w-3" />}
              导入外部图片
            </button>
            <div className="mx-0.5 h-4 w-px bg-zinc-800" />
            <div className="relative">
              <Search className="absolute left-2.5 top-1/2 h-3 w-3 -translate-y-1/2 text-zinc-600" />
              <input
                type="text"
                className="form-input w-36 py-1.5 pl-7 text-xs"
                placeholder="搜索..."
                value={searchQuery}
                onChange={(event) => setSearchQuery(event.target.value)}
              />
            </div>
            <button
              type="button"
              onClick={() => setActiveView("training")}
              disabled={dataset.length === 0}
              className="flex items-center gap-1.5 rounded-md bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
            >
              进入训练 <ArrowRight className="h-3 w-3" />
            </button>
          </div>
        </div>

        {/* Toolbar: Selection + Tag editing + Auto caption */}
        {dataset.length > 0 && (
          <div className="flex h-9 flex-nowrap items-center border-b border-zinc-800/60 px-5">
            {/* Left group: selection */}
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={toggleSelectAll}
                className="flex items-center gap-1 rounded px-2 py-1 text-[11px] text-zinc-400 hover:bg-zinc-800"
              >
                {allSelected ? <CheckSquare className="h-3 w-3 text-indigo-400" /> : <Square className="h-3 w-3" />}
                {someSelected ? `${selectedCount}/${dataset.length}` : "全选"}
              </button>
              {someSelected && (
                <>
                  <button
                    type="button"
                    onClick={() => handleSaveSelected()}
                    disabled={isSavingSelected}
                    className="flex items-center gap-1 rounded px-2 py-1 text-[11px] text-emerald-400 hover:bg-emerald-500/10 disabled:opacity-50"
                  >
                    {isSavingSelected ? <Loader2 className="h-3 w-3 animate-spin" /> : <Save className="h-3 w-3" />}
                    保存
                  </button>
                  <button
                    type="button"
                    onClick={handleRemoveSelected}
                    className="flex items-center gap-1 rounded px-2 py-1 text-[11px] text-zinc-500 hover:bg-zinc-800"
                  >
                    <Minus className="h-3 w-3" />
                    移除
                  </button>
                </>
              )}
            </div>

            <div className="mx-2 h-4 w-px bg-zinc-800/60" />

            {/* Center group: tag editing */}
            <div className="flex items-center gap-1.5">
              <select
                className="form-input h-7 border-zinc-800 bg-zinc-900 py-0 text-[11px] text-zinc-400"
                value={editOp}
                onChange={(event) => setEditOp(event.target.value as EditOp)}
              >
                <option value="prepend">前置添加</option>
                <option value="append">后置添加</option>
                <option value="delete">删除标签</option>
                <option value="search_replace">查找替换</option>
              </select>

              {editOp === "search_replace" ? (
                <div className="flex items-center gap-1">
                  <input
                    type="text"
                    className="form-input h-7 w-24 border-zinc-800 bg-zinc-900 py-0 text-[11px]"
                    placeholder="查找"
                    value={editSearch}
                    onChange={(event) => setEditSearch(event.target.value)}
                  />
                  <span className="text-zinc-700">→</span>
                  <input
                    type="text"
                    className="form-input h-7 w-24 border-zinc-800 bg-zinc-900 py-0 text-[11px]"
                    placeholder="替换为"
                    value={editValue}
                    onChange={(event) => setEditValue(event.target.value)}
                    onKeyDown={(event) => event.key === "Enter" && handleEditApply()}
                  />
                </div>
              ) : (
                <input
                  type="text"
                  className="form-input h-7 w-32 border-zinc-800 bg-zinc-900 py-0 text-[11px]"
                  placeholder={editOp === "delete" ? "要删除的标签" : "标签内容"}
                  value={editValue}
                  onChange={(event) => setEditValue(event.target.value)}
                  onKeyDown={(event) => event.key === "Enter" && handleEditApply()}
                />
              )}

              <button
                type="button"
                onClick={handleEditApply}
                disabled={isBatchingCaption || (editOp === "search_replace" ? !editSearch.trim() : !editValue.trim())}
                className="flex h-7 shrink-0 items-center gap-1 whitespace-nowrap rounded border border-zinc-700 px-2 text-[11px] text-zinc-300 hover:bg-zinc-800 disabled:opacity-40"
              >
                {isBatchingCaption && <Loader2 className="h-3 w-3 animate-spin" />}
                执行
              </button>

              {someSelected && (
                <span className="whitespace-nowrap text-[10px] text-zinc-600">作用于选中 {selectedCount} 张</span>
              )}
            </div>

            {/* Right group: auto caption */}
            <div className="ml-auto flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => setShowAutoCaptionConfig((current) => !current)}
                className={cn(
                  "rounded px-2 py-1 text-[11px]",
                  showAutoCaptionConfig
                    ? "bg-indigo-500/10 text-indigo-400"
                    : "text-zinc-500 hover:bg-zinc-800",
                )}
              >
                打标配置
              </button>
              <PrimaryButton
                loading={isAutoCaptioning}
                disabled={dataset.length === 0}
                onClick={handleAutoCaption}
                className="px-2.5 py-1 text-[11px]"
              >
                <Sparkles className="h-3 w-3" />
                {someSelected ? `打标选中(${selectedCount})` : "自动打标全部"}
              </PrimaryButton>
            </div>
          </div>
        )}

        {showAutoCaptionConfig && (
          <div className="border-b border-zinc-800/60 px-6 py-4">
            <div className="grid grid-cols-5 gap-3">
              <FormGroup label="打标模型">
                <select
                  className="form-input text-xs"
                  value={autoCaptionForm.model_id ?? ""}
                  onChange={(event) => handleCaptionModelChange(event.target.value)}
                >
                  {catalog?.qwen_caption_models.map((item) => (
                    <option key={item.path} value={item.path}>
                      {captionModelLabel(item.path, item.source, item.relative_path, item.label)}
                    </option>
                  ))}
                </select>
              </FormGroup>
              <FormGroup label="量化">
                <select
                  className="form-input text-xs"
                  value={autoCaptionForm.quantization}
                  disabled={isGgufCaptionModel}
                  onChange={(event) =>
                    setAutoCaptionForm((current) => ({
                      ...current,
                      quantization: event.target.value as "none" | "4bit" | "8bit",
                    }))
                  }
                >
                  {isGgufCaptionModel ? (
                    <option value="none">GGUF 内置量化</option>
                  ) : (
                    <>
                      <option value="none">Full Precision</option>
                      <option value="4bit">4bit</option>
                      <option value="8bit">8bit</option>
                    </>
                  )}
                </select>
              </FormGroup>
              <FormGroup label="Batch Size">
                <input
                  type="number"
                  className="form-input text-xs"
                  min={1}
                  max={16}
                  value={autoCaptionForm.batch_size}
                  onChange={(event) =>
                    setAutoCaptionForm((current) => ({
                      ...current,
                      batch_size: Number(event.target.value),
                    }))
                  }
                />
              </FormGroup>
              <FormGroup label="图像尺寸">
                <input
                  type="number"
                  className="form-input text-xs"
                  min={256}
                  max={2048}
                  value={autoCaptionForm.image_size}
                  onChange={(event) =>
                    setAutoCaptionForm((current) => ({
                      ...current,
                      image_size: Number(event.target.value),
                    }))
                  }
                />
              </FormGroup>
              <FormGroup label="Max Tokens">
                <input
                  type="number"
                  className="form-input text-xs"
                  min={64}
                  max={4096}
                  value={autoCaptionForm.max_new_tokens}
                  onChange={(event) =>
                    setAutoCaptionForm((current) => ({
                      ...current,
                      max_new_tokens: Number(event.target.value),
                    }))
                  }
                />
              </FormGroup>
            </div>

            <div className="mt-3 grid grid-cols-2 gap-3">
              <FormGroup label="System Prompt">
                <textarea
                  className="form-input h-24 resize-none text-xs"
                  value={autoCaptionForm.system_prompt}
                  onChange={(event) =>
                    setAutoCaptionForm((current) => ({ ...current, system_prompt: event.target.value }))
                  }
                />
              </FormGroup>
              <FormGroup label="User Prompt">
                <textarea
                  className="form-input h-24 resize-none text-xs"
                  value={autoCaptionForm.user_prompt}
                  onChange={(event) =>
                    setAutoCaptionForm((current) => ({ ...current, user_prompt: event.target.value }))
                  }
                />
              </FormGroup>
            </div>

            {isGgufCaptionModel && (
              <p className="mt-3 text-xs text-amber-400/90">
                GGUF 打标会通过本地 llama.cpp 启动，并要求模型目录内同时存在匹配的 `mmproj*.gguf` 文件。
              </p>
            )}

            <p className="mt-3 text-xs text-sky-300/90">
              默认提示词会输出适合训练的逗号分隔标签，不是自然语言描述。后端还会再做一次标签清洗，尽量统一成训练 caption 格式。
            </p>

            <div className="mt-3 flex items-center gap-6 text-xs text-zinc-400">
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={autoCaptionForm.overwrite_existing}
                  onChange={(event) =>
                    setAutoCaptionForm((current) => ({
                      ...current,
                      overwrite_existing: event.target.checked,
                    }))
                  }
                />
                覆盖已有 caption
              </label>
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={autoCaptionForm.use_sdpa}
                  onChange={(event) =>
                    setAutoCaptionForm((current) => ({ ...current, use_sdpa: event.target.checked }))
                  }
                />
                使用 SDPA
              </label>
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={autoCaptionForm.disable_think}
                  onChange={(event) =>
                    setAutoCaptionForm((current) => ({ ...current, disable_think: event.target.checked }))
                  }
                />
                去除 think 标签
              </label>
            </div>
          </div>
        )}

        {/* Image grid */}
        <div className="flex-1 overflow-y-auto p-4">
          {filteredDataset.length === 0 ? (
            dataset.length === 0 ? (
              <div className="flex flex-1 flex-col items-center justify-center gap-6 py-20">
                <div className="flex flex-col items-center gap-2">
                  <Tags className="h-10 w-10 text-zinc-700" />
                  <h3 className="text-sm font-medium text-zinc-400">数据集为空</h3>
                  <p className="text-xs text-zinc-600">将图片放入项目数据集文件夹后点击「导入项目数据集」，或直接选择外部图片。</p>
                </div>
                <div className="flex items-center gap-3">
                  <button
                    type="button"
                    onClick={handleImportProjectDataset}
                    disabled={isImportingFolder}
                    className="flex items-center gap-2 rounded-lg border border-indigo-500/40 bg-indigo-500/10 px-5 py-2.5 text-sm text-indigo-400 hover:bg-indigo-500/20 disabled:opacity-50"
                  >
                    {isImportingFolder ? <Loader2 className="h-4 w-4 animate-spin" /> : <FolderOpen className="h-4 w-4" />}
                    导入项目数据集
                  </button>
                  <button
                    type="button"
                    onClick={() => datasetUploadInputRef.current?.click()}
                    disabled={isUploadingDataset}
                    className="flex items-center gap-2 rounded-lg border border-zinc-700 px-5 py-2.5 text-sm text-zinc-300 hover:bg-zinc-800 disabled:opacity-50"
                  >
                    {isUploadingDataset ? <Loader2 className="h-4 w-4 animate-spin" /> : <ImagePlus className="h-4 w-4" />}
                    导入外部图片
                  </button>
                </div>
                <p className="max-w-md text-center text-[11px] leading-relaxed text-zinc-600">
                  支持 .png / .jpg / .webp / .bmp 格式。同名 .txt 文件会作为已有 caption 一并导入。
                </p>
              </div>
            ) : (
              <EmptyState icon={<Tags />} title="没有匹配结果" description="换一个关键词试试。" />
            )
          ) : (
            <div className="grid grid-cols-3 gap-3 xl:grid-cols-4 2xl:grid-cols-5">
              {filteredDataset.map((image, index) => {
                const isSelected = selectedImageNames.has(image.name);
                const isFocused = focusedImageName === image.name;
                const draft = captionDrafts[image.name] ?? "";
                const isDirty = draft !== (image.caption ?? "");
                const isSaving = savingCaptionName === image.name;
                return (
                  <div
                    key={image.name}
                    className={cn(
                      "group relative overflow-hidden rounded-lg border-2 transition-colors",
                      isFocused
                        ? "border-indigo-500"
                        : isSelected
                          ? "border-indigo-500/50"
                          : "border-zinc-800 hover:border-zinc-600",
                    )}
                  >
                    {/* Thumbnail */}
                    <button
                      type="button"
                      onClick={(e) => handleImageClick(image.name, e)}
                      onDoubleClick={() =>
                        openLightbox(
                          dataset.map((item) => ({ url: item.url, name: item.name })),
                          index,
                        )
                      }
                      className="aspect-square w-full"
                    >
                      <img src={image.url} alt={image.name} className="h-full w-full object-cover" />
                    </button>

                    {/* Selection checkbox */}
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        setSelectedImageNames((current) => {
                          const next = new Set(current);
                          if (next.has(image.name)) {
                            next.delete(image.name);
                          } else {
                            next.add(image.name);
                          }
                          return next;
                        });
                      }}
                      className={cn(
                        "absolute left-1.5 top-1.5 flex h-5 w-5 items-center justify-center rounded transition-opacity",
                        isSelected
                          ? "border border-indigo-500 bg-indigo-600 opacity-100"
                          : "border border-zinc-500 bg-black/50 opacity-0 group-hover:opacity-100",
                      )}
                    >
                      {isSelected && <Check className="h-3 w-3 text-white" />}
                    </button>

                    {/* Remove from view button */}
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        removeDatasetImageFromView(image.name);
                      }}
                      className="absolute right-1.5 top-1.5 flex h-5 w-5 items-center justify-center rounded-full bg-black/60 text-zinc-400 opacity-0 transition-opacity hover:bg-zinc-600 hover:text-white group-hover:opacity-100"
                      title="从列表移除（不删除文件）"
                    >
                      <Minus className="h-2.5 w-2.5" />
                    </button>

                    {/* Save button on image */}
                    {isDirty && (
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          void saveCaption(image.name);
                        }}
                        disabled={isSaving}
                        className="absolute bottom-[calc(100%-4.5rem)] right-1.5 flex h-7 w-7 items-center justify-center rounded-lg bg-indigo-600 text-white shadow-lg shadow-indigo-500/30 transition-transform hover:scale-110 hover:bg-indigo-500 disabled:opacity-50"
                        title="保存打标"
                      >
                        {isSaving ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Save className="h-3.5 w-3.5" />}
                      </button>
                    )}

                    {/* Caption area */}
                    <div className="border-t border-zinc-800 bg-[#0c0c0e] px-2 py-1.5">
                      <div className="mb-1 flex items-center justify-between">
                        <span className="truncate text-[10px] text-zinc-500" title={image.name}>
                          {image.name}
                        </span>
                        <span
                          className={cn(
                            "ml-1 shrink-0 rounded px-1 py-0.5 text-[9px] font-medium",
                            image.caption
                              ? "bg-emerald-500/10 text-emerald-500"
                              : "bg-amber-500/10 text-amber-500",
                          )}
                        >
                          {image.caption ? `${image.caption.split(",").length} tags` : "未打标"}
                        </span>
                      </div>
                      <textarea
                        className="w-full resize-none rounded border border-zinc-800 bg-zinc-900/50 px-1.5 py-1 text-[11px] leading-relaxed text-zinc-300 placeholder-zinc-700 focus:border-indigo-500/50 focus:outline-none"
                        rows={2}
                        placeholder="输入标签，逗号分隔..."
                        value={draft}
                        onClick={(e) => e.stopPropagation()}
                        onChange={(event) =>
                          setCaptionDrafts((current) => ({
                            ...current,
                            [image.name]: event.target.value,
                          }))
                        }
                        onKeyDown={(event) => {
                          if (event.key === "Enter" && !event.shiftKey) {
                            event.preventDefault();
                            void saveCaption(image.name);
                          }
                        }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {/* Right panel: focused image detail */}
      <div className="w-[360px] shrink-0 overflow-y-auto border-l border-zinc-800/60 bg-[#0c0c0e] p-5">
        {focusedImage ? (
          <div className="space-y-4">
            <div className="overflow-hidden rounded-lg border border-zinc-800">
              <img
                src={focusedImage.url}
                alt={focusedImage.name}
                className="w-full cursor-pointer object-contain"
                onDoubleClick={() => {
                  const index = dataset.findIndex((item) => item.name === focusedImage.name);
                  openLightbox(
                    dataset.map((item) => ({ url: item.url, name: item.name })),
                    index >= 0 ? index : 0,
                  );
                }}
              />
            </div>

            <div className="flex items-center justify-between">
              <div className="space-y-1">
                <p className="text-xs font-medium text-zinc-300">{focusedImage.name}</p>
                <p className="text-[11px] text-zinc-600">{(focusedImage.size_bytes / 1024).toFixed(0)} KB</p>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => void autoCaption([focusedImage.name])}
                  disabled={isAutoCaptioning}
                  className="flex items-center gap-1 rounded-md border border-indigo-500/30 px-2 py-1 text-xs text-indigo-400 hover:bg-indigo-500/10 disabled:opacity-50"
                >
                  {isAutoCaptioning ? <Loader2 className="h-3 w-3 animate-spin" /> : <Sparkles className="h-3 w-3" />}
                  自动打标
                </button>
                <button
                  type="button"
                  onClick={() => void deleteDatasetImage(focusedImage.name)}
                  disabled={deletingFileName === focusedImage.name}
                  className="flex items-center gap-1 rounded-md border border-red-500/30 px-2 py-1 text-xs text-red-400 hover:bg-red-500/10 disabled:opacity-50"
                >
                  {deletingFileName === focusedImage.name ? (
                    <Loader2 className="h-3 w-3 animate-spin" />
                  ) : (
                    <Trash2 className="h-3 w-3" />
                  )}
                  删除
                </button>
              </div>
            </div>

            <div>
              <label className="mb-1.5 flex items-center justify-between">
                <span className="text-xs font-medium text-zinc-400">Caption / Tags</span>
                <button
                  type="button"
                  onClick={() => void saveCaption(focusedImage.name)}
                  disabled={savingCaptionName === focusedImage.name}
                  className="flex items-center gap-1 rounded-md bg-indigo-600 px-2.5 py-1 text-xs text-white hover:bg-indigo-500 disabled:opacity-50"
                >
                  {savingCaptionName === focusedImage.name ? (
                    <Loader2 className="h-3 w-3 animate-spin" />
                  ) : (
                    <Save className="h-3 w-3" />
                  )}
                  保存
                </button>
              </label>
              <textarea
                className="form-input h-40 resize-none text-xs leading-relaxed"
                placeholder="例如：1girl, long hair, maid outfit, white background..."
                value={captionDrafts[focusedImage.name] ?? ""}
                onChange={(event) =>
                  setCaptionDrafts((current) => ({
                    ...current,
                    [focusedImage.name]: event.target.value,
                  }))
                }
              />
            </div>

            {captionDrafts[focusedImage.name] && (
              <div className="flex flex-wrap gap-1">
                {captionDrafts[focusedImage.name]
                  .split(",")
                  .map((tag) => tag.trim())
                  .filter(Boolean)
                  .map((tag, tagIndex) => (
                    <span
                      key={`${tag}-${tagIndex}`}
                      className="rounded-full border border-zinc-800 bg-zinc-900 px-2 py-0.5 text-[10px] text-zinc-400"
                    >
                      {tag}
                    </span>
                  ))}
              </div>
            )}

            <SectionCard title="高频标签">
              <TagFrequencyList dataset={dataset} />
            </SectionCard>
          </div>
        ) : (
          <div className="flex h-full flex-col items-center justify-center gap-2">
            <Tags className="h-8 w-8 text-zinc-800" />
            <p className="text-xs text-zinc-600">点击图片查看详情</p>
            <p className="text-[11px] text-zinc-700">Ctrl+点击多选 / Shift+点击范围选</p>
          </div>
        )}
      </div>
    </div>
  );
}

function TagFrequencyList({ dataset }: { dataset: MediaItem[] }) {
  const frequencies = useMemo(() => {
    const map: Record<string, number> = {};
    for (const image of dataset) {
      if (!image.caption) {
        continue;
      }
      for (const tag of image.caption.split(",")) {
        const normalized = tag.trim();
        if (normalized) {
          map[normalized] = (map[normalized] || 0) + 1;
        }
      }
    }
    return Object.entries(map)
      .sort((left, right) => right[1] - left[1])
      .slice(0, 30);
  }, [dataset]);

  if (frequencies.length === 0) {
    return <p className="text-xs text-zinc-600">还没有统计数据。</p>;
  }

  return (
    <div className="flex flex-wrap gap-1">
      {frequencies.map(([tag, count]) => (
        <span
          key={tag}
          className="rounded-full border border-zinc-800 bg-zinc-900 px-2 py-0.5 text-[10px] text-zinc-400"
        >
          {tag} <span className="text-zinc-600">{count}</span>
        </span>
      ))}
    </div>
  );
}
