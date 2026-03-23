import { type ReactNode } from "react";
import { Activity, AlertCircle, FolderOpen, Play, Terminal } from "lucide-react";
import type { StudioStore } from "../hooks/useStudio";
import { cn } from "../lib/utils";
import { EmptyState, FormGroup, PrimaryButton, SectionCard } from "./ui";

export default function TrainingView({ store }: { store: StudioStore }) {
  const {
    catalog,
    workspace,
    selectedProject,
    guidance,
    trainingForm,
    setTrainingForm,
    trainingStatus,
    isStartingTraining,
    startTraining,
    setActiveView,
  } = store;

  if (!selectedProject || !workspace) {
    return (
      <div className="flex flex-1 items-center justify-center">
        <EmptyState icon={<Activity />} title="先选择项目" description="准备好数据集后再进入训练页面。" />
      </div>
    );
  }

  const datasetCount = workspace.counts.dataset;
  const recommendedTarget = guidance?.recommended_target ?? 20;
  const status = trainingStatus?.status ?? "idle";
  const isRunning = status === "running" || status === "starting";

  return (
    <div className="flex-1 overflow-y-auto p-8">
      <div className="mx-auto grid max-w-6xl grid-cols-[420px,1fr] gap-6">
        <div className="space-y-6">
          <div>
            <h2 className="text-lg font-semibold text-zinc-100">sd-scripts LoRA 训练</h2>
            <p className="mt-1 text-xs text-zinc-500">
              使用 sd-scripts 在本地进行 SDXL LoRA 训练，参数已针对 RTX 4090 优化。
            </p>
          </div>

          {datasetCount === 0 && (
            <WarnCard color="red">数据集为空，至少导入一张图片后才能训练。</WarnCard>
          )}
          {datasetCount > 0 && datasetCount < 12 && (
            <WarnCard color={datasetCount < 6 ? "red" : "yellow"}>
              当前只有 {datasetCount} 张图。实验能跑，但稳定训练建议至少 12 张，推荐 {recommendedTarget} 张左右。
            </WarnCard>
          )}

          <SectionCard title="基础设置">
            <div className="space-y-3">
              <FormGroup label="基础模型">
                <select
                  className="form-input text-xs"
                  value={trainingForm.base_model ?? ""}
                  onChange={(event) =>
                    setTrainingForm((current) => ({ ...current, base_model: event.target.value || null }))
                  }
                >
                  {catalog?.txt2img_models.map((item) => (
                    <option key={item.path} value={item.path}>
                      {item.source === "configured" ? item.label : item.relative_path}
                    </option>
                  ))}
                </select>
              </FormGroup>

              <FormGroup label="输出目录">
                <input
                  type="text"
                  className="form-input font-mono text-xs"
                  value={trainingForm.output_dir ?? ""}
                  onChange={(event) =>
                    setTrainingForm((current) => ({ ...current, output_dir: event.target.value }))
                  }
                />
              </FormGroup>

              <div className="grid grid-cols-2 gap-3">
                <FormGroup label="分辨率">
                  <input
                    type="number"
                    className="form-input text-xs"
                    min={256}
                    step={8}
                    value={trainingForm.resolution}
                    onChange={(event) =>
                      setTrainingForm((current) => ({
                        ...current,
                        resolution: Number(event.target.value),
                      }))
                    }
                  />
                </FormGroup>
                <FormGroup label="Epochs">
                  <input
                    type="number"
                    className="form-input text-xs"
                    min={1}
                    max={1000}
                    value={trainingForm.epochs}
                    onChange={(event) =>
                      setTrainingForm((current) => ({ ...current, epochs: Number(event.target.value) }))
                    }
                  />
                </FormGroup>
                <FormGroup label="Batch Size">
                  <input
                    type="number"
                    className="form-input text-xs"
                    min={1}
                    max={32}
                    value={trainingForm.batch_size}
                    onChange={(event) =>
                      setTrainingForm((current) => ({ ...current, batch_size: Number(event.target.value) }))
                    }
                  />
                </FormGroup>
                <FormGroup label="图片重复次数">
                  <input
                    type="number"
                    className="form-input text-xs"
                    min={1}
                    max={100}
                    value={trainingForm.num_repeats}
                    onChange={(event) =>
                      setTrainingForm((current) => ({ ...current, num_repeats: Number(event.target.value) }))
                    }
                  />
                </FormGroup>
              </div>
            </div>
          </SectionCard>

          <SectionCard title="LoRA 网络参数">
            <div className="grid grid-cols-2 gap-3">
              <FormGroup label="Network Dim">
                <input
                  type="number"
                  className="form-input text-xs"
                  min={1}
                  max={256}
                  value={trainingForm.network_dim}
                  onChange={(event) =>
                    setTrainingForm((current) => ({ ...current, network_dim: Number(event.target.value) }))
                  }
                />
              </FormGroup>
              <FormGroup label="Network Alpha">
                <input
                  type="number"
                  className="form-input text-xs"
                  min={1}
                  max={256}
                  value={trainingForm.network_alpha}
                  onChange={(event) =>
                    setTrainingForm((current) => ({ ...current, network_alpha: Number(event.target.value) }))
                  }
                />
              </FormGroup>
            </div>
          </SectionCard>

          <SectionCard title="优化器与学习率">
            <div className="grid grid-cols-2 gap-3">
              <FormGroup label="Optimizer">
                <select
                  className="form-input text-xs"
                  value={trainingForm.optimizer_type}
                  onChange={(event) =>
                    setTrainingForm((current) => ({ ...current, optimizer_type: event.target.value }))
                  }
                >
                  <option value="Prodigy">Prodigy</option>
                  <option value="AdamW8bit">AdamW8bit</option>
                  <option value="Adafactor">Adafactor</option>
                  <option value="AdamW">AdamW</option>
                </select>
              </FormGroup>
              <FormGroup label="Learning Rate">
                <input
                  type="number"
                  className="form-input text-xs"
                  step={0.000001}
                  value={trainingForm.learning_rate}
                  onChange={(event) =>
                    setTrainingForm((current) => ({ ...current, learning_rate: Number(event.target.value) }))
                  }
                />
              </FormGroup>
              <FormGroup label="LR Scheduler">
                <select
                  className="form-input text-xs"
                  value={trainingForm.lr_scheduler}
                  onChange={(event) =>
                    setTrainingForm((current) => ({ ...current, lr_scheduler: event.target.value }))
                  }
                >
                  <option value="cosine">cosine</option>
                  <option value="constant">constant</option>
                  <option value="constant_with_warmup">constant_with_warmup</option>
                  <option value="cosine_with_restarts">cosine_with_restarts</option>
                  <option value="polynomial">polynomial</option>
                </select>
              </FormGroup>
              <FormGroup label="Warmup Steps">
                <input
                  type="number"
                  className="form-input text-xs"
                  min={0}
                  value={trainingForm.lr_warmup_steps}
                  onChange={(event) =>
                    setTrainingForm((current) => ({ ...current, lr_warmup_steps: Number(event.target.value) }))
                  }
                />
              </FormGroup>
              <FormGroup label="保存间隔（epoch）">
                <input
                  type="number"
                  className="form-input text-xs"
                  min={1}
                  max={100}
                  value={trainingForm.save_every_n_epochs}
                  onChange={(event) =>
                    setTrainingForm((current) => ({
                      ...current,
                      save_every_n_epochs: Number(event.target.value),
                    }))
                  }
                />
              </FormGroup>
              <FormGroup label="Seed">
                <input
                  type="number"
                  className="form-input text-xs"
                  value={trainingForm.seed}
                  onChange={(event) =>
                    setTrainingForm((current) => ({ ...current, seed: Number(event.target.value) }))
                  }
                />
              </FormGroup>
            </div>
          </SectionCard>

          <SectionCard title="高级训练参数">
            <div className="grid grid-cols-2 gap-3">
              <FormGroup label="Clip Skip">
                <input
                  type="number"
                  className="form-input text-xs"
                  min={0}
                  max={12}
                  value={trainingForm.clip_skip}
                  onChange={(event) =>
                    setTrainingForm((current) => ({ ...current, clip_skip: Number(event.target.value) }))
                  }
                />
              </FormGroup>
              <FormGroup label="Max Token Length">
                <input
                  type="number"
                  className="form-input text-xs"
                  min={75}
                  max={225}
                  step={75}
                  value={trainingForm.max_token_length}
                  onChange={(event) =>
                    setTrainingForm((current) => ({ ...current, max_token_length: Number(event.target.value) }))
                  }
                />
              </FormGroup>
              <FormGroup label="Min SNR Gamma">
                <input
                  type="number"
                  className="form-input text-xs"
                  min={0}
                  max={20}
                  step={0.5}
                  value={trainingForm.min_snr_gamma}
                  onChange={(event) =>
                    setTrainingForm((current) => ({ ...current, min_snr_gamma: Number(event.target.value) }))
                  }
                />
              </FormGroup>
              <FormGroup label="Noise Offset">
                <input
                  type="number"
                  className="form-input text-xs"
                  min={0}
                  max={1}
                  step={0.001}
                  value={trainingForm.noise_offset}
                  onChange={(event) =>
                    setTrainingForm((current) => ({ ...current, noise_offset: Number(event.target.value) }))
                  }
                />
              </FormGroup>
              <FormGroup label="Keep Tokens">
                <input
                  type="number"
                  className="form-input text-xs"
                  min={0}
                  max={10}
                  value={trainingForm.keep_tokens}
                  onChange={(event) =>
                    setTrainingForm((current) => ({ ...current, keep_tokens: Number(event.target.value) }))
                  }
                />
              </FormGroup>
              <FormGroup label="Mixed Precision">
                <select
                  className="form-input text-xs"
                  value={trainingForm.mixed_precision}
                  onChange={(event) =>
                    setTrainingForm((current) => ({
                      ...current,
                      mixed_precision: event.target.value as "no" | "fp16" | "bf16",
                    }))
                  }
                >
                  <option value="bf16">bf16</option>
                  <option value="fp16">fp16</option>
                  <option value="no">no</option>
                </select>
              </FormGroup>
            </div>

            <div className="mt-4 grid grid-cols-2 gap-3 text-xs text-zinc-400">
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={trainingForm.shuffle_caption}
                  onChange={(event) =>
                    setTrainingForm((current) => ({ ...current, shuffle_caption: event.target.checked }))
                  }
                />
                Shuffle Caption
              </label>
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={trainingForm.train_unet_only}
                  onChange={(event) =>
                    setTrainingForm((current) => ({ ...current, train_unet_only: event.target.checked }))
                  }
                />
                仅训练 U-Net
              </label>
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={trainingForm.cache_latents}
                  onChange={(event) =>
                    setTrainingForm((current) => ({ ...current, cache_latents: event.target.checked }))
                  }
                />
                Cache Latents
              </label>
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={trainingForm.cache_latents_to_disk}
                  onChange={(event) =>
                    setTrainingForm((current) => ({ ...current, cache_latents_to_disk: event.target.checked }))
                  }
                />
                Cache Latents to Disk
              </label>
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={trainingForm.cache_text_encoder_outputs}
                  onChange={(event) =>
                    setTrainingForm((current) => ({
                      ...current,
                      cache_text_encoder_outputs: event.target.checked,
                    }))
                  }
                />
                Cache Text Encoder
              </label>
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={trainingForm.cache_text_encoder_outputs_to_disk}
                  onChange={(event) =>
                    setTrainingForm((current) => ({
                      ...current,
                      cache_text_encoder_outputs_to_disk: event.target.checked,
                    }))
                  }
                />
                Cache TE to Disk
              </label>
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={trainingForm.gradient_checkpointing}
                  onChange={(event) =>
                    setTrainingForm((current) => ({
                      ...current,
                      gradient_checkpointing: event.target.checked,
                    }))
                  }
                />
                Gradient Checkpointing
              </label>
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={trainingForm.sdpa}
                  onChange={(event) =>
                    setTrainingForm((current) => ({ ...current, sdpa: event.target.checked }))
                  }
                />
                SDPA
              </label>
            </div>
          </SectionCard>

          <PrimaryButton
            loading={isStartingTraining}
            disabled={datasetCount === 0 || isRunning}
            onClick={() => void startTraining()}
            className="w-full"
          >
            <Play className="h-4 w-4" />
            {isRunning ? "训练进行中" : "启动训练"}
          </PrimaryButton>
        </div>

        <div className="space-y-6">
          <div className="grid grid-cols-4 gap-3">
            <StatCard
              label="状态"
              value={
                status === "running"
                  ? "运行中"
                  : status === "starting"
                    ? "启动中"
                    : status === "succeeded"
                      ? "已完成"
                      : status === "failed"
                        ? "失败"
                        : "空闲"
              }
              color={
                status === "succeeded"
                  ? "text-emerald-400"
                  : status === "failed"
                    ? "text-red-400"
                    : status === "running" || status === "starting"
                      ? "text-indigo-400"
                      : "text-zinc-300"
              }
            />
            <StatCard label="数据集" value={`${datasetCount} 张`} color="text-zinc-200" />
            <StatCard label="输出文件" value={`${trainingStatus?.produced_files.length ?? 0}`} color="text-zinc-200" />
            <StatCard label="项目" value={selectedProject.slug} color="text-indigo-400" mono />
          </div>

          <SectionCard
            title="训练状态"
            subtitle={trainingStatus?.message ?? "还没有启动训练。"}
            action={<Terminal className="h-4 w-4 text-zinc-600" />}
          >
            <div className="space-y-4">
              {trainingStatus?.output_dir && (
                <InfoRow label="输出目录" value={trainingStatus.output_dir} />
              )}
              {trainingStatus?.dataset_config_path && (
                <InfoRow label="Dataset Config" value={trainingStatus.dataset_config_path} />
              )}
              {trainingStatus?.log_path && <InfoRow label="日志文件" value={trainingStatus.log_path} />}
              {trainingStatus?.command.length ? (
                <div className="rounded-md border border-zinc-800 bg-zinc-950 p-3 font-mono text-[11px] text-zinc-400">
                  {trainingStatus.command.join(" ")}
                </div>
              ) : (
                <p className="text-sm text-zinc-500">启动后这里会显示执行命令。</p>
              )}
            </div>
          </SectionCard>

          <SectionCard title="日志">
            <div className="max-h-72 overflow-y-auto rounded-md bg-zinc-950 p-3 font-mono text-xs leading-relaxed text-zinc-400">
              {trainingStatus?.latest_log_lines.length ? (
                trainingStatus.latest_log_lines.map((line, index) => <div key={`${line}-${index}`}>{line}</div>)
              ) : (
                <div>还没有日志输出。</div>
              )}
            </div>
          </SectionCard>

          <SectionCard title="训练产物">
            {trainingStatus?.produced_files.length ? (
              <div className="space-y-2">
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
            ) : (
              <p className="text-sm text-zinc-500">训练完成后会在这里列出导出的 LoRA 文件。</p>
            )}

            {status === "succeeded" && (
              <button
                type="button"
                onClick={() => setActiveView("completed")}
                className="mt-4 rounded-md border border-zinc-700 px-4 py-2 text-sm text-zinc-300 hover:bg-zinc-800"
              >
                查看完成页
              </button>
            )}
          </SectionCard>
        </div>
      </div>
    </div>
  );
}

function WarnCard({
  children,
  color,
}: {
  children: ReactNode;
  color: "red" | "yellow";
}) {
  return (
    <div
      className={cn(
        "flex items-center gap-2 rounded-lg p-4 text-sm",
        color === "red"
          ? "border border-red-500/20 bg-red-500/5 text-red-300"
          : "border border-yellow-500/20 bg-yellow-500/5 text-yellow-300",
      )}
    >
      <AlertCircle className="h-4 w-4 shrink-0" />
      {children}
    </div>
  );
}

function StatCard({
  label,
  value,
  color,
  mono,
}: {
  label: string;
  value: string;
  color: string;
  mono?: boolean;
}) {
  return (
    <div className="rounded-lg border border-zinc-800/60 bg-zinc-900/50 p-4">
      <div className="text-[10px] uppercase tracking-wider text-zinc-600">{label}</div>
      <div className={cn("mt-1 text-lg font-semibold", color, mono && "font-mono text-sm")}>{value}</div>
    </div>
  );
}

function InfoRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-md border border-zinc-800 bg-zinc-950/70 px-3 py-2">
      <div className="mb-1 text-[10px] uppercase tracking-wider text-zinc-600">{label}</div>
      <div className="break-all font-mono text-[11px] text-zinc-300">{value}</div>
    </div>
  );
}
