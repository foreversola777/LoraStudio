import { type ReactNode } from "react";
import { Activity, ImageIcon, Tags, Wand2 } from "lucide-react";
import type { StudioStore, ViewState } from "../hooks/useStudio";
import { NavButton } from "./ui";

const navItems: { key: ViewState; icon: ReactNode; label: string }[] = [
  { key: "reference", icon: <ImageIcon />, label: "参考图" },
  { key: "generation", icon: <Wand2 />, label: "生成" },
  { key: "dataset", icon: <Tags />, label: "数据集" },
  { key: "training", icon: <Activity />, label: "训练" },
];

export default function Sidebar({ store }: { store: StudioStore }) {
  const { activeView, setActiveView } = store;

  return (
    <aside className="z-10 flex w-16 shrink-0 flex-col items-center gap-3 border-r border-zinc-800/60 bg-[#0f0f11] py-4">
      {navItems.map((item) => (
        <div key={item.key}>
          <NavButton
            icon={item.icon}
            label={item.label}
            active={activeView === item.key}
            onClick={() => setActiveView(item.key)}
          />
        </div>
      ))}
    </aside>
  );
}
