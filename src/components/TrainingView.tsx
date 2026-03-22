import {
  Activity,
  AlertCircle,
  Play,
  Terminal,
} from "lucide-react";
import { useState } from "react";
import type { StudioStore } from "../hooks/useStudio";
import { EmptyState, FormGroup, PrimaryButton, SectionCard } from "./ui";
import { cn } from "../lib/utils";

type TrainingPhase = "config" | "training" | "done";

export default function TrainingView({ store }: { store: StudioStore }) {
  const { workspace, selectedProject, guidance, setActiveView } = store;

  /* ── local training config state ─────────────────── */
  const [projectName, setProjectName] = useState(
    selectedProject?.slug ?? "my_character_lora",
  );
  const [triggerWord] = useState(selectedProject?.trigger_word ?? "");
  const [epochs, setEpochs] = useState(10);
  const [batchSize, setBatchSize] = useState(4);
  const [resolution, setResolution] = useState("1024");
  const [networkDim, setNetworkDim] = useState(32);
  const [networkAlpha, setNetworkAlpha] = useState(16);
  const [optimizerType, setOptimizerType] = useState("Prodigy");
  const [learningRate, setLearningRate] = useState("1.0");
  const [lrScheduler, setLrScheduler] = useState("cosine");

  /* ── simulated training state ────────────────────── */
  const [phase, setPhase] = useState<TrainingPhase>("config");
  const [currentEpoch, setCurrentEpoch] = useState(0);
  const [currentStep, setCurrentStep] = useState(0);
  const [totalSteps, setTotalSteps] = useState(0);
  const [lossHistory, setLossHistory] = useState<number[]>([]);
  const [logs, setLogs] = useState<string[]>([]);

  if (!selectedProject || !workspace) {
    return (
      <div className="flex flex-1 items-center justify-center">
        <EmptyState
          icon={<Activity />}
          title="请先选择项目并准备数据集"
          description="返回前面的步骤准备训练数据"
        />
      </div>
    );
  }

  const datasetCount = workspace.counts.dataset;
  const recommendedTarget = guidance?.recommended_target ?? 20;

  const addLog = (msg: string) =>
    setLogs((prev) => [
      ...prev,
      `[${new Date().toLocaleTimeString()}] ${msg}`,
    ]);

  /* ── simulated training ──────────────────────────── */
  const startTraining = async () => {
    if (datasetCount === 0) return;
    setPhase("training");
    setLossHistory([]);
    setCurrentEpoch(0);
    setCurrentStep(0);
    addLog("正在初始化训练环境...");
    await sleep(1500);

    const stepsPerEpoch = Math.ceil(datasetCount / batchSize);
    const total = stepsPerEpoch * epochs;
    setTotalSteps(total);
    addLog("正在缓存 latents...");
    await sleep(1000);
    addLog("开始训练...");

    let loss = 0.15;
    let step = 0;

    for (let e = 1; e <= epochs; e++) {
      setCurrentEpoch(e);
      for (let s = 1; s <= stepsPerEpoch; s++) {
        step++;
        setCurrentStep(step);
        loss = loss * 0.98 + Math.random() * 0.005;
        setLossHistory((prev) => {
          const next = [...prev, loss];
          return next.length > 100 ? next.slice(-100) : next;
        });
        if (step % 5 === 0 || s === stepsPerEpoch) {
          addLog(
            `Epoch ${e}/${epochs} | Step ${step}/${total} | Loss: ${loss.toFixed(4)} | LR: ${learningRate}`,
          );
        }
        await sleep(80);
      }
      addLog(`已保存 epoch ${e} 中间模型`);
    }

    addLog("训练完成！");
    setPhase("done");
    setActiveView("completed");
  };

  /* ── render ──────────────────────────────────────── */
  if (phase === "config") {
    return (
      <div className="flex-1 overflow-y-auto p-8">
        <div className="mx-auto max-w-4xl space-y-6">
          <div>
            <h2 className="text-lg font-semibold text-zinc-100">
              训练配置
            </h2>
            <p className="mt-1 text-xs text-zinc-500">
              配置 LoRA 训练参数，当前数据集 {datasetCount} 张图
            </p>
          </div>

          {datasetCount === 0 && (
            <div className="flex items-center gap-2 rounded-lg border border-red-500/20 bg-red-500/5 p-4 text-sm text-red-300">
              <AlertCircle className="h-4 w-4 shrink-0" />
              数据集为空，请先在前面的步骤中准备训练图片。
            </div>
          )}

          {datasetCount > 0 && datasetCount < 6 && (
            <div className="flex items-center gap-2 rounded-lg border border-red-500/20 bg-red-500/5 p-4 text-sm text-red-300">
              <AlertCircle className="h-4 w-4 shrink-0" />
              数据集仅 {datasetCount} 张图，少于最低要求 6 张，训练效果可能很差。
            </div>
          )}

          {datasetCount >= 6 && datasetCount < 12 && (
            <div className="flex items-center gap-2 rounded-lg border border-yellow-500/20 bg-yellow-500/5 p-4 text-sm text-yellow-300">
              <AlertCircle className="h-4 w-4 shrink-0" />
              数据集 {datasetCount} 张图，建议至少 12 张以获得较好效果。推荐目标: {recommendedTarget} 张。
            </div>
          )}

          {datasetCount >= 12 && datasetCount < recommendedTarget && (
            <div className="flex items-center gap-2 rounded-lg border border-blue-500/20 bg-blue-500/5 p-4 text-sm text-blue-300">
              <AlertCircle className="h-4 w-4 shrink-0" />
              当前 {datasetCount} 张图，推荐目标 {recommendedTarget} 张。可以开始训练，但增加数据量可提升稳定性。
            </div>
          )}

          <div className="grid grid-cols-2 gap-6">
            {/* Basic */}
            <SectionCard title="基础设置">
              <div className="space-y-3">
                <FormGroup label="项目名 (输出文件名)">
                  <input
                    type="text"
                    className="form-input"
                    value={projectName}
                    onChange={(e) => setProjectName(e.target.value)}
                  />
                </FormGroup>
                <FormGroup label="触发词">
                  <input
                    type="text"
                    className="form-input"
                    value={triggerWord}
                    readOnly
                  />
                </FormGroup>
                <FormGroup label="训练分辨率">
                  <select
                    className="form-input"
                    value={resolution}
                    onChange={(e) => setResolution(e.target.value)}
                  >
                    <option value="512">512</option>
                    <option value="768">768</option>
                    <option value="1024">1024</option>
                  </select>
                </FormGroup>
                <div className="grid grid-cols-2 gap-3">
                  <FormGroup label="Epochs">
                    <input
                      type="number"
                      className="form-input"
                      value={epochs}
                      onChange={(e) => setEpochs(Number(e.target.value))}
                      min={1}
                      max={100}
                    />
                  </FormGroup>
                  <FormGroup label="Batch Size">
                    <input
                      type="number"
                      className="form-input"
                      value={batchSize}
                      onChange={(e) => setBatchSize(Number(e.target.value))}
                      min={1}
                      max={16}
                    />
                  </FormGroup>
                </div>
              </div>
            </SectionCard>

            {/* Network */}
            <SectionCard title="LoRA 网络设置">
              <div className="space-y-3">
                <div className="grid grid-cols-2 gap-3">
                  <FormGroup label="Network Dim">
                    <input
                      type="number"
                      className="form-input"
                      value={networkDim}
                      onChange={(e) => setNetworkDim(Number(e.target.value))}
                      min={1}
                      max={256}
                    />
                  </FormGroup>
                  <FormGroup label="Network Alpha">
                    <input
                      type="number"
                      className="form-input"
                      value={networkAlpha}
                      onChange={(e) => setNetworkAlpha(Number(e.target.value))}
                      min={1}
                      max={256}
                    />
                  </FormGroup>
                </div>
                <FormGroup label="优化器">
                  <select
                    className="form-input"
                    value={optimizerType}
                    onChange={(e) => setOptimizerType(e.target.value)}
                  >
                    <option value="Prodigy">Prodigy (推荐)</option>
                    <option value="Adafactor">Adafactor</option>
                    <option value="AdamW8bit">AdamW8bit</option>
                  </select>
                </FormGroup>
                <FormGroup label="学习率">
                  <input
                    type="text"
                    className="form-input"
                    value={learningRate}
                    onChange={(e) => setLearningRate(e.target.value)}
                  />
                </FormGroup>
                <FormGroup label="LR 调度器">
                  <select
                    className="form-input"
                    value={lrScheduler}
                    onChange={(e) => setLrScheduler(e.target.value)}
                  >
                    <option value="cosine">Cosine</option>
                    <option value="constant">Constant</option>
                    <option value="cosine_with_restarts">
                      Cosine with Restarts
                    </option>
                    <option value="polynomial">Polynomial</option>
                  </select>
                </FormGroup>
              </div>
            </SectionCard>
          </div>

          <PrimaryButton
            disabled={datasetCount === 0}
            onClick={() => void startTraining()}
            className="w-full"
          >
            <Play className="h-4 w-4" />
            开始训练
          </PrimaryButton>
        </div>
      </div>
    );
  }

  /* ── Training in progress / done ──────────────────── */
  return (
    <div className="flex-1 overflow-y-auto p-8">
      <div className="mx-auto max-w-4xl space-y-6">
        <h2 className="text-lg font-semibold text-zinc-100">
          {phase === "done" ? "训练完成" : "训练进行中..."}
        </h2>

        {/* Stats */}
        <div className="grid grid-cols-4 gap-3">
          <StatCard
            label="状态"
            value={phase === "done" ? "已完成" : "训练中"}
            color={phase === "done" ? "text-emerald-400" : "text-indigo-400"}
          />
          <StatCard
            label="Epoch"
            value={`${currentEpoch}/${epochs}`}
            color="text-zinc-200"
          />
          <StatCard
            label="Step"
            value={`${currentStep}/${totalSteps}`}
            color="text-zinc-200"
          />
          <StatCard
            label="Loss"
            value={
              lossHistory.length > 0
                ? lossHistory[lossHistory.length - 1].toFixed(4)
                : "–"
            }
            color="text-zinc-200"
          />
        </div>

        {/* Loss chart */}
        {lossHistory.length > 1 && (
          <SectionCard title="Loss 曲线">
            <div className="h-40">
              <LossChart data={lossHistory} />
            </div>
          </SectionCard>
        )}

        {/* Terminal log */}
        <SectionCard
          title="训练日志"
          action={
            <Terminal className="h-4 w-4 text-zinc-600" />
          }
        >
          <div className="max-h-60 overflow-y-auto rounded-md bg-zinc-950 p-3 font-mono text-xs leading-relaxed text-zinc-400">
            {logs.map((line, i) => (
              <div key={i}>{line}</div>
            ))}
          </div>
        </SectionCard>
      </div>
    </div>
  );
}

/* ── Sub components ─────────────────────────────────── */

function StatCard({
  label,
  value,
  color,
}: {
  label: string;
  value: string;
  color: string;
}) {
  return (
    <div className="rounded-lg border border-zinc-800/60 bg-zinc-900/50 p-4">
      <div className="text-[10px] uppercase tracking-wider text-zinc-600">
        {label}
      </div>
      <div className={cn("mt-1 text-lg font-semibold", color)}>{value}</div>
    </div>
  );
}

function LossChart({ data }: { data: number[] }) {
  if (data.length < 2) return null;
  const max = Math.max(...data);
  const min = Math.min(...data);
  const range = max - min || 1;

  const points = data
    .map((v, i) => {
      const x = (i / (data.length - 1)) * 100;
      const y = 100 - ((v - min) / range) * 100;
      return `${x},${y}`;
    })
    .join(" ");

  return (
    <svg
      className="h-full w-full overflow-visible"
      preserveAspectRatio="none"
      viewBox="0 0 100 100"
    >
      <polyline
        points={points}
        fill="none"
        stroke="#6366f1"
        strokeWidth="2"
        vectorEffect="non-scaling-stroke"
      />
    </svg>
  );
}

function sleep(ms: number) {
  return new Promise((r) => setTimeout(r, ms));
}
