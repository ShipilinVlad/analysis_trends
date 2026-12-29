import type { ButtonHTMLAttributes, ReactNode } from "react";

import type { JobStatus, RunStatus } from "../types";

const dateFormat = new Intl.DateTimeFormat("ru-RU", {
  dateStyle: "medium",
  timeStyle: "short",
});
const dayFormat = new Intl.DateTimeFormat("ru-RU", { dateStyle: "medium" });

export const formatDate = (value: string | null | undefined) =>
  value ? dateFormat.format(new Date(value)) : "-";
export const formatDay = (value: string | null | undefined) =>
  value ? dayFormat.format(new Date(value)) : "-";
export const formatNumber = (value: number | null | undefined) =>
  value === null || value === undefined ? "-" : value.toLocaleString("ru-RU");

const STATUS: Record<RunStatus | JobStatus, { text: string; tone: string }> = {
  running: { text: "выполняется", tone: "bg-sky-100 text-sky-800 dark:bg-sky-950 dark:text-sky-300" },
  completed: { text: "завершён", tone: "bg-emerald-100 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-300" },
  partial: { text: "частично", tone: "bg-amber-100 text-amber-800 dark:bg-amber-950 dark:text-amber-300" },
  interrupted: { text: "прерван", tone: "bg-amber-100 text-amber-800 dark:bg-amber-950 dark:text-amber-300" },
  cancelled: { text: "отменён", tone: "bg-slate-200 text-slate-700 dark:bg-slate-800 dark:text-slate-300" },
  failed: { text: "ошибка", tone: "bg-red-100 text-red-800 dark:bg-red-950 dark:text-red-300" },
};

export function StatusBadge({ status }: { status: RunStatus | JobStatus | null }) {
  if (status === null) {
    return <Badge tone="bg-slate-200 text-slate-700 dark:bg-slate-800 dark:text-slate-300">устарел</Badge>;
  }
  const { text, tone } = STATUS[status];
  return <Badge tone={tone}>{text}</Badge>;
}

export function Badge({ tone, children }: { tone: string; children: ReactNode }) {
  return (
    <span className={`inline-flex items-center rounded-full px-2 py-0.5 text-xs font-medium ${tone}`}>
      {children}
    </span>
  );
}

export function Card({ title, actions, children }: { title?: ReactNode; actions?: ReactNode; children: ReactNode }) {
  return (
    <section className="rounded-2xl bg-white p-4 shadow-sm ring-1 ring-slate-200 sm:p-5 dark:bg-slate-900 dark:ring-slate-800">
      {(title || actions) && (
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          {title && <h2 className="text-base font-semibold">{title}</h2>}
          {actions}
        </div>
      )}
      {children}
    </section>
  );
}

type ButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & { variant?: "primary" | "secondary" | "danger" };

export function Button({ variant = "secondary", className = "", ...props }: ButtonProps) {
  const tone = {
    primary: "bg-sky-600 text-white hover:bg-sky-700",
    secondary: "ring-1 ring-slate-300 hover:bg-slate-100 dark:ring-slate-700 dark:hover:bg-slate-800",
    danger: "ring-1 ring-red-300 text-red-700 hover:bg-red-50 dark:ring-red-900 dark:text-red-300 dark:hover:bg-red-950",
  }[variant];
  return (
    <button
      type="button"
      className={`rounded-lg px-3 py-1.5 text-sm font-medium disabled:cursor-not-allowed disabled:opacity-50 ${tone} ${className}`}
      {...props}
    />
  );
}

export function ErrorText({ error }: { error: Error | null }) {
  if (!error) return null;
  return (
    <p className="text-sm text-red-600 dark:text-red-400" role="alert">
      {error.message}
    </p>
  );
}

export function Loading() {
  return <p className="py-8 text-center text-slate-500">Загрузка…</p>;
}

export const inputClass =
  "w-full rounded-lg border border-slate-300 bg-transparent px-3 py-2 text-sm outline-none focus:border-sky-500 focus:ring-2 focus:ring-sky-500/30 dark:border-slate-700";
