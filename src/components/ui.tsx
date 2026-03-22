import { type ReactNode } from "react";
import { Loader2 } from "lucide-react";
import { cn } from "../lib/utils";

/* ── Step indicator (header) ─────────────────────────── */
export function StepIndicator({
  step,
  label,
  active,
  completed,
  onClick,
}: {
  step: number;
  label: string;
  active: boolean;
  completed: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={cn(
        "flex items-center gap-2 text-xs font-medium transition-colors",
        active
          ? "text-indigo-400"
          : completed
            ? "text-zinc-400 hover:text-zinc-200"
            : "text-zinc-600 hover:text-zinc-400",
      )}
    >
      <span
        className={cn(
          "flex h-6 w-6 items-center justify-center rounded-full text-[11px] font-semibold transition-colors",
          active
            ? "bg-indigo-600 text-white shadow-lg shadow-indigo-500/20"
            : completed
              ? "bg-zinc-700 text-zinc-200"
              : "bg-zinc-800 text-zinc-500",
        )}
      >
        {step}
      </span>
      <span className="hidden sm:inline">{label}</span>
    </button>
  );
}

/* ── Sidebar nav button ─────────────────────────────── */
export function NavButton({
  icon,
  label,
  active,
  onClick,
}: {
  icon: ReactNode;
  label: string;
  active: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      title={label}
      className={cn(
        "flex h-10 w-10 items-center justify-center rounded-lg transition-colors [&_svg]:h-[18px] [&_svg]:w-[18px]",
        active
          ? "bg-indigo-600/20 text-indigo-400"
          : "text-zinc-500 hover:bg-zinc-800 hover:text-zinc-300",
      )}
    >
      {icon}
    </button>
  );
}

/* ── Form group ─────────────────────────────────────── */
export function FormGroup({
  label,
  desc,
  className,
  children,
}: {
  label: string;
  desc?: string;
  className?: string;
  children: ReactNode;
}) {
  return (
    <div className={className}>
      <label className="mb-1.5 block text-xs font-medium text-zinc-400">
        {label}
      </label>
      {desc && (
        <p className="mb-1.5 text-[11px] text-zinc-600">{desc}</p>
      )}
      {children}
    </div>
  );
}

/* ── Primary button ─────────────────────────────────── */
export function PrimaryButton({
  children,
  loading,
  disabled,
  onClick,
  className,
}: {
  children: ReactNode;
  loading?: boolean;
  disabled?: boolean;
  onClick?: () => void;
  className?: string;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled || loading}
      className={cn(
        "flex items-center justify-center gap-2 rounded-md bg-indigo-600 px-4 py-2.5 text-sm font-medium text-white transition-colors hover:bg-indigo-500 disabled:opacity-50",
        className,
      )}
    >
      {loading && <Loader2 className="h-4 w-4 animate-spin" />}
      {children}
    </button>
  );
}

/* ── Secondary button ───────────────────────────────── */
export function SecondaryButton({
  children,
  onClick,
  disabled,
  className,
}: {
  children: ReactNode;
  onClick?: () => void;
  disabled?: boolean;
  className?: string;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      className={cn(
        "flex items-center justify-center gap-2 rounded-md border border-zinc-800 bg-zinc-900 px-4 py-2 text-sm text-zinc-300 transition-colors hover:bg-zinc-800 disabled:opacity-50",
        className,
      )}
    >
      {children}
    </button>
  );
}

/* ── Empty state placeholder ────────────────────────── */
export function EmptyState({
  icon,
  title,
  description,
}: {
  icon: ReactNode;
  title: string;
  description?: string;
}) {
  return (
    <div className="flex flex-col items-center justify-center py-16 text-center">
      <div className="mb-4 text-zinc-600 [&_svg]:h-12 [&_svg]:w-12">{icon}</div>
      <h3 className="text-sm font-medium text-zinc-400">{title}</h3>
      {description && (
        <p className="mt-1 max-w-sm text-xs text-zinc-600">{description}</p>
      )}
    </div>
  );
}

/* ── Stat card (header area) ────────────────────────── */
export function StatBadge({
  icon,
  label,
  value,
}: {
  icon: ReactNode;
  label: string;
  value: string;
}) {
  return (
    <span className="flex items-center gap-1.5 text-xs font-mono text-zinc-400">
      {icon}
      <span className="hidden xl:inline text-zinc-600">{label}</span>
      {value}
    </span>
  );
}

/* ── Section card used inside views ─────────────────── */
export function SectionCard({
  title,
  subtitle,
  action,
  children,
  className,
}: {
  title?: string;
  subtitle?: string;
  action?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <div
      className={cn(
        "rounded-lg border border-zinc-800/60 bg-zinc-900/50 p-5",
        className,
      )}
    >
      {(title || action) && (
        <div className="mb-4 flex items-start justify-between gap-3">
          <div>
            {title && (
              <h3 className="text-sm font-semibold text-zinc-100">{title}</h3>
            )}
            {subtitle && (
              <p className="mt-0.5 text-xs text-zinc-500">{subtitle}</p>
            )}
          </div>
          {action}
        </div>
      )}
      {children}
    </div>
  );
}
