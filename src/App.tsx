import { useState } from "react";
import { AlertTriangle, CheckCircle2, Layers, Loader2 } from "lucide-react";
import { useStudio } from "./hooks/useStudio";
import Header from "./components/Header";
import Sidebar from "./components/Sidebar";
import SettingsModal from "./components/SettingsModal";
import ReferenceView from "./components/ReferenceView";
import GenerationView from "./components/GenerationView";
import DatasetView from "./components/DatasetView";
import TrainingView from "./components/TrainingView";
import CompletedView from "./components/CompletedView";
import ImageLightbox from "./components/ImageLightbox";

export default function App() {
  const store = useStudio();
  const [settingsOpen, setSettingsOpen] = useState(false);

  /* ── Loading splash ──────────────────────────────── */
  if (store.isLoading) {
    return (
      <div className="flex h-screen flex-col items-center justify-center bg-[#0a0a0a]">
        <div className="mb-6 flex h-14 w-14 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-500 to-violet-600 shadow-lg shadow-indigo-500/20">
          <Layers className="h-7 w-7 text-white" />
        </div>
        <Loader2 className="mb-3 h-6 w-6 animate-spin text-indigo-500" />
        <p className="text-sm text-zinc-500">正在加载工作台...</p>
      </div>
    );
  }

  /* ── Main layout ─────────────────────────────────── */
  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-[#0a0a0a] font-sans text-zinc-300">
      {/* Header */}
      <Header store={store} onOpenSettings={() => setSettingsOpen(true)} />

      {/* Notifications */}
      {(store.error || store.notice) && (
        <div className="shrink-0 border-b border-zinc-800/60 px-4 py-2">
          {store.error && (
            <div className="flex items-center gap-2 text-sm text-red-400">
              <AlertTriangle className="h-4 w-4 shrink-0" />
              {store.error}
              <button
                type="button"
                onClick={() => store.setError(null)}
                className="ml-auto text-xs text-zinc-500 hover:text-zinc-300"
              >
                关闭
              </button>
            </div>
          )}
          {store.notice && !store.error && (
            <div className="flex items-center gap-2 text-sm text-emerald-400">
              <CheckCircle2 className="h-4 w-4 shrink-0" />
              {store.notice}
              <button
                type="button"
                onClick={() => store.setNotice(null)}
                className="ml-auto text-xs text-zinc-500 hover:text-zinc-300"
              >
                关闭
              </button>
            </div>
          )}
        </div>
      )}

      {/* Body: Sidebar + Content */}
      <div className="flex flex-1 overflow-hidden">
        <Sidebar store={store} />

        <main className="relative flex flex-1 flex-col overflow-hidden bg-[#0a0a0a]">
          {store.activeView === "reference" && (
            <ReferenceView store={store} />
          )}
          {store.activeView === "generation" && (
            <GenerationView store={store} />
          )}
          {store.activeView === "dataset" && <DatasetView store={store} />}
          {store.activeView === "training" && <TrainingView store={store} />}
          {store.activeView === "completed" && (
            <CompletedView store={store} />
          )}
        </main>
      </div>

      {/* Footer */}
      <footer className="flex h-6 shrink-0 items-center justify-between border-t border-zinc-800/60 bg-[#0f0f11] px-4 text-[10px] text-zinc-600">
        <div className="flex items-center gap-4">
          <span>
            数据集: {store.workspace?.counts.dataset ?? 0} 张
          </span>
          {store.selectedProject && (
            <span>
              触发词:{" "}
              <span className="text-indigo-400">
                {store.selectedProject.trigger_word}
              </span>
            </span>
          )}
        </div>
        <div className="flex items-center gap-4">
          {store.isGenerating && (
            <span className="flex items-center gap-1 text-indigo-400">
              <Loader2 className="h-3 w-3 animate-spin" />
              生成中
            </span>
          )}
          <span>Illustrious LoRA Studio</span>
        </div>
      </footer>

      {/* Lightbox */}
      <ImageLightbox
        images={store.lightboxImages}
        index={store.lightboxIndex}
        onClose={store.closeLightbox}
        onChangeIndex={store.setLightboxIndex}
      />

      {/* Settings modal */}
      {settingsOpen && (
        <SettingsModal store={store} onClose={() => setSettingsOpen(false)} />
      )}
    </div>
  );
}
