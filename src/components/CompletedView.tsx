import { CheckCircle2, FolderOpen, RotateCcw, Sparkles } from "lucide-react";
import type { StudioStore } from "../hooks/useStudio";
import { PrimaryButton, SecondaryButton } from "./ui";

export default function CompletedView({ store }: { store: StudioStore }) {
  const { selectedProject, workspace, trainingStatus, setActiveView } = store;

  return (
    <div className="flex flex-1 items-center justify-center p-8">
      <div className="mx-auto max-w-2xl space-y-8 text-center">
        <div className="flex justify-center">
          <div className="flex h-20 w-20 items-center justify-center rounded-full bg-emerald-500/10 ring-1 ring-emerald-500/20">
            <CheckCircle2 className="h-10 w-10 text-emerald-500" />
          </div>
        </div>

        <div>
          <h2 className="text-2xl font-semibold text-zinc-100">训练完成</h2>
          <p className="mt-2 text-sm text-zinc-400">LoRA 已导出，下面是当前项目的输出信息。</p>
        </div>

        {selectedProject && (
          <div className="rounded-lg border border-zinc-800 bg-zinc-900/50 p-5 text-left">
            <div className="space-y-3">
              <InfoRow label="项目" value={selectedProject.name} />
              <InfoRow label="数据集图片" value={`${workspace?.counts.dataset ?? 0} 张`} />
              <InfoRow label="训练状态" value={trainingStatus?.status === "succeeded" ? "已完成" : trainingStatus?.status ?? "未知"} accent />
              {trainingStatus?.output_dir && <InfoRow label="输出目录" value={trainingStatus.output_dir} mono />}
            </div>
          </div>
        )}

        {trainingStatus?.produced_files.length ? (
          <div className="space-y-3 rounded-lg border border-zinc-800 bg-zinc-900/50 p-5 text-left">
            <h3 className="text-sm font-semibold text-zinc-100">导出的 LoRA 文件</h3>
            {trainingStatus.produced_files.map((file) => (
              <div
                key={file}
                className="flex items-center gap-2 rounded-md border border-zinc-800 bg-zinc-950/70 px-3 py-2 text-sm text-zinc-300"
              >
                <FolderOpen className="h-4 w-4 text-indigo-400" />
                <span className="break-all font-mono text-xs">{file}</span>
              </div>
            ))}
          </div>
        ) : null}

        <div className="flex flex-col gap-3">
          <PrimaryButton onClick={() => setActiveView("training")} className="w-full">
            <RotateCcw className="h-4 w-4" />
            返回训练页
          </PrimaryButton>
          <SecondaryButton onClick={() => setActiveView("reference")} className="w-full">
            <Sparkles className="h-4 w-4" />
            新建或切换项目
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
    <div className="flex items-center justify-between gap-4">
      <span className="text-xs text-zinc-500">{label}</span>
      <span
        className={
          accent
            ? "text-sm font-medium text-emerald-400"
            : mono
              ? "break-all font-mono text-xs text-indigo-400"
              : "text-sm text-zinc-200"
        }
      >
        {value}
      </span>
    </div>
  );
}

