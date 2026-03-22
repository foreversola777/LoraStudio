import { Cpu, HardDrive, Layers, Settings2 } from "lucide-react";
import type { StudioStore, ViewState } from "../hooks/useStudio";
import { StatBadge, StepIndicator } from "./ui";

const steps: { key: ViewState; label: string }[] = [
  { key: "reference", label: "参考图" },
  { key: "generation", label: "生成" },
  { key: "dataset", label: "数据集" },
  { key: "training", label: "训练" },
];

const viewOrder: ViewState[] = [
  "reference",
  "generation",
  "dataset",
  "training",
  "completed",
];

export default function Header({
  store,
  onOpenSettings,
}: {
  store: StudioStore;
  onOpenSettings: () => void;
}) {
  const { activeView, setActiveView, setup, settings } = store;
  const currentIndex = viewOrder.indexOf(activeView);

  return (
    <header className="flex h-14 shrink-0 items-center justify-between border-b border-zinc-800/60 bg-[#0f0f11] px-4">
      {/* Logo */}
      <div className="flex items-center gap-3">
        <div className="flex h-8 w-8 items-center justify-center rounded bg-gradient-to-br from-indigo-500 to-violet-600 shadow-lg shadow-indigo-500/20">
          <Layers className="h-4 w-4 text-white" />
        </div>
        <div className="flex flex-col">
          <h1 className="text-sm font-semibold leading-tight text-zinc-100">
            Illustrious LoRA Studio
          </h1>
          <span className="font-mono text-[10px] text-zinc-500">
            v1.0.0-local
          </span>
        </div>
      </div>

      {/* Step indicators */}
      <div className="flex items-center gap-2">
        {steps.map((s, i) => (
          <div key={s.key} className="flex items-center gap-2">
            {i > 0 && <div className="h-px w-8 bg-zinc-800" />}
            <StepIndicator
              step={i + 1}
              label={s.label}
              active={activeView === s.key}
              completed={currentIndex > i}
              onClick={() => setActiveView(s.key)}
            />
          </div>
        ))}
      </div>

      {/* Right side */}
      <div className="flex items-center gap-6">
        <div className="flex items-center gap-4">
          <StatBadge
            icon={<Cpu className="h-3.5 w-3.5 text-emerald-500" />}
            label="GPU"
            value={setup?.gpu_name ?? "未检测到"}
          />
          <StatBadge
            icon={<HardDrive className="h-3.5 w-3.5 text-blue-500" />}
            label="后端"
            value={settings?.generator_backend ?? "qwen_edit"}
          />
        </div>
        <button
          type="button"
          onClick={onOpenSettings}
          className="text-zinc-400 transition-colors hover:text-zinc-200"
          title="设置"
        >
          <Settings2 className="h-5 w-5" />
        </button>
      </div>
    </header>
  );
}
