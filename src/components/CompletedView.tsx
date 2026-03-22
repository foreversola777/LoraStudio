import { CheckCircle2, Download, RotateCcw, Sparkles } from "lucide-react";
import type { StudioStore } from "../hooks/useStudio";
import { PrimaryButton, SecondaryButton } from "./ui";

export default function CompletedView({ store }: { store: StudioStore }) {
  const { selectedProject, workspace, setActiveView } = store;

  return (
    <div className="flex flex-1 items-center justify-center">
      <div className="mx-auto max-w-md space-y-8 text-center">
        {/* Success icon */}
        <div className="flex justify-center">
          <div className="flex h-20 w-20 items-center justify-center rounded-full bg-emerald-500/10 ring-1 ring-emerald-500/20">
            <CheckCircle2 className="h-10 w-10 text-emerald-500" />
          </div>
        </div>

        {/* Title */}
        <div>
          <h2 className="text-2xl font-semibold text-zinc-100">
            训练完成
          </h2>
          <p className="mt-2 text-sm text-zinc-400">
            LoRA 模型已训练完成，可以导出使用
          </p>
        </div>

        {/* Model info */}
        {selectedProject && (
          <div className="rounded-lg border border-zinc-800 bg-zinc-900/50 p-5 text-left">
            <div className="space-y-3">
              <InfoRow label="项目" value={selectedProject.name} />
              <InfoRow
                label="触发词"
                value={selectedProject.trigger_word}
                mono
              />
              <InfoRow
                label="数据集"
                value={`${workspace?.counts.dataset ?? 0} 张`}
              />
              <InfoRow label="状态" value="已完成" accent />
            </div>
          </div>
        )}

        {/* Actions */}
        <div className="flex flex-col gap-3">
          <PrimaryButton className="w-full">
            <Download className="h-4 w-4" />
            下载 LoRA 模型包
          </PrimaryButton>
          <SecondaryButton
            onClick={() => setActiveView("training")}
            className="w-full"
          >
            <RotateCcw className="h-4 w-4" />
            返回训练设置
          </SecondaryButton>
          <SecondaryButton
            onClick={() => setActiveView("reference")}
            className="w-full"
          >
            <Sparkles className="h-4 w-4" />
            开始新项目
          </SecondaryButton>
        </div>
      </div>
    </div>
  );
}

function InfoRow({
  label,
  value,
  mono,
  accent,
}: {
  label: string;
  value: string;
  mono?: boolean;
  accent?: boolean;
}) {
  return (
    <div className="flex items-center justify-between">
      <span className="text-xs text-zinc-500">{label}</span>
      <span
        className={
          accent
            ? "text-sm font-medium text-emerald-400"
            : mono
              ? "font-mono text-sm text-indigo-400"
              : "text-sm text-zinc-200"
        }
      >
        {value}
      </span>
    </div>
  );
}
