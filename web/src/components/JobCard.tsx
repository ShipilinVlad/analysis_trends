import { Link } from "react-router";

import { useCancelJob } from "../queries";
import type { Job } from "../types";
import { Button, ErrorText, StatusBadge, formatDate, formatNumber } from "./ui";

const PHASES: Record<string, string> = {
  sentiment: "тональность",
  preparation: "предобработка",
  index: "предобработка: поиск дублей",
  names: "предобработка: частые имена",
};

function progressText(job: Job): string[] {
  const progress = job.progress;
  const lines: string[] = [];
  if ("videos_found" in progress) {
    lines.push(
      `Видео: найдено ${formatNumber(Number(progress.videos_found))}, обработано ${formatNumber(Number(progress.videos_processed))}`,
      `Комментариев: ${formatNumber(Number(progress.top_level_comments))}, ответов: ${formatNumber(Number(progress.replies))}`,
    );
  }
  if ("phase" in progress && Number(progress.total) > 0) {
    const phase = PHASES[String(progress.phase)] ?? String(progress.phase);
    lines.push(`Этап «${phase}»: ${formatNumber(Number(progress.records))} из ${formatNumber(Number(progress.total))}`);
  }
  return lines;
}

export function JobCard({ job }: { job: Job }) {
  const cancel = useCancelJob();
  const runId = job.result.run_id ?? job.progress.run_id;
  const total = Number(job.progress.total);
  const share = job.status === "running" && total > 0 ? Number(job.progress.records) / total : null;
  return (
    <div className="space-y-2 rounded-xl p-3 ring-1 ring-slate-200 dark:ring-slate-800">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="min-w-0">
          <p className="truncate font-medium">{job.description}</p>
          <p className="text-xs text-slate-500">
            {formatDate(job.created_at)} · {job.requested_by}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <StatusBadge status={job.status} />
          {job.status === "running" && (
            <Button
              variant="danger"
              disabled={job.cancel_requested || cancel.isPending}
              onClick={() => cancel.mutate(job.job_id)}
            >
              {job.cancel_requested ? "Отменяется…" : "Отменить"}
            </Button>
          )}
        </div>
      </div>
      {progressText(job).map((line) => (
        <p key={line} className="text-sm text-slate-600 dark:text-slate-400">
          {line}
        </p>
      ))}
      {share !== null && (
        <div className="h-1.5 overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800" role="progressbar" aria-valuenow={Math.round(share * 100)} aria-valuemin={0} aria-valuemax={100}>
          <div className="h-full bg-sky-500 transition-all" style={{ width: `${share * 100}%` }} />
        </div>
      )}
      {job.error && <p className="text-sm text-red-600 dark:text-red-400">{job.error}</p>}
      <ErrorText error={cancel.error} />
      {runId && job.status !== "running" && (
        <Link className="text-sm text-sky-700 hover:underline dark:text-sky-400" to={`/runs/${runId}`}>
          Открыть сбор
        </Link>
      )}
    </div>
  );
}
