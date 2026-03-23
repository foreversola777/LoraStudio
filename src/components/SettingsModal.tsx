import { Loader2, Save, X } from "lucide-react";
import type { StudioSettings } from "../lib/api";
import type { StudioStore } from "../hooks/useStudio";
import { FormGroup } from "./ui";

const fields: { key: keyof StudioSettings; label: string }[] = [
  { key: "studio_root", label: "工作室根目录" },
  { key: "models_root", label: "模型总目录" },
  { key: "txt2img_models_root", label: "文生图模型目录" },
  { key: "loras_root", label: "LoRA 目录" },
  { key: "embeddings_root", label: "Embeddings 目录" },
  { key: "qwen_edit_models_root", label: "Qwen Edit 模型目录" },
  { key: "qwen_edit_loras_root", label: "Qwen Edit LoRA 目录" },
  { key: "qwen_caption_models_root", label: "Qwen 打标模型目录" },
  { key: "training_output_root", label: "训练输出目录" },
  { key: "cache_root", label: "缓存目录" },
  { key: "sd_scripts_root", label: "sd-scripts 目录" },
  { key: "llama_cpp_root", label: "llama.cpp 目录" },
  { key: "logs_root", label: "日志目录" },
  { key: "qwen_image_model_id", label: "默认 Qwen Edit 模型" },
  { key: "qwen_caption_model_id", label: "默认打标模型" },
  { key: "txt2img_model_id", label: "默认文生图模型" },
];

export default function SettingsModal({
  store,
  onClose,
}: {
  store: StudioStore;
  onClose: () => void;
}) {
  const { settings, setSettings, saveSettings, isSavingSettings } = store;

  if (!settings) {
    return null;
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm">
      <div className="relative w-full max-w-3xl rounded-xl border border-zinc-800 bg-[#0f0f11] p-6 shadow-2xl">
        <button
          type="button"
          onClick={onClose}
          className="absolute right-4 top-4 text-zinc-500 hover:text-zinc-200"
        >
          <X className="h-5 w-5" />
        </button>

        <h2 className="mb-1 text-lg font-semibold text-zinc-100">工作室设置</h2>
        <p className="mb-5 text-xs text-zinc-500">保存位置：`.studio/state/settings.json`</p>

        <div className="grid max-h-[68vh] grid-cols-2 gap-4 overflow-y-auto pr-1">
          {fields.map(({ key, label }) => (
            <div key={String(key)}>
              <FormGroup label={label}>
                <input
                  type="text"
                  className="form-input font-mono text-xs"
                  value={String(settings[key] ?? "")}
                  onChange={(event) =>
                    setSettings((current) =>
                      current ? { ...current, [key]: event.target.value } : current,
                    )
                  }
                />
              </FormGroup>
            </div>
          ))}
        </div>

        <div className="mt-6 flex justify-end gap-3">
          <button
            type="button"
            onClick={onClose}
            className="rounded-md border border-zinc-800 px-4 py-2 text-sm text-zinc-400 hover:bg-zinc-800"
          >
            关闭
          </button>
          <button
            type="button"
            onClick={async () => {
              await saveSettings();
              onClose();
            }}
            disabled={isSavingSettings}
            className="flex items-center gap-2 rounded-md bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
          >
            {isSavingSettings ? <Loader2 className="h-4 w-4 animate-spin" /> : <Save className="h-4 w-4" />}
            保存
          </button>
        </div>
      </div>
    </div>
  );
}
