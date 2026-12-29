import { Link } from "react-router";

import { Badge, Card, ErrorText, Loading, StatusBadge, formatDate, formatDay, formatNumber } from "../components/ui";
import { useJobs, useRuns } from "../queries";
import type { RunSummary } from "../types";
import { JobCard } from "../components/JobCard";

const DAY = 24 * 60 * 60 * 1000;

function runTitle(run: RunSummary) {
  if (run.queries.length > 0) {
    return run.queries.map((query) => query.text).join(" · ");
  }
  return `Видео: ${run.requested_videos || run.videos_processed}`;
}

function Retention({ run }: { run: RunSummary }) {
  if (run.expired) {
    return <Badge tone="bg-red-100 text-red-800 dark:bg-red-950 dark:text-red-300">срок хранения истёк</Badge>;
  }
  const left = Math.ceil((new Date(run.review_due_at).getTime() - Date.now()) / DAY);
  if (left <= 7) {
    return (
      <Badge tone="bg-amber-100 text-amber-800 dark:bg-amber-950 dark:text-amber-300">
        удалить до {formatDay(run.review_due_at)}
      </Badge>
    );
  }
  return <span className="text-xs text-slate-500">хранить до {formatDay(run.review_due_at)}</span>;
}

export function RunsPage() {
  const runs = useRuns();
  const jobs = useJobs();
  const recent = jobs.data?.filter((job) => job.status !== "running").slice(0, 3) ?? [];
  if (runs.isPending) return <Loading />;
  if (runs.isError) return <ErrorText error={runs.error} />;
  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <h1 className="text-xl font-semibold">Сборы</h1>
        <Link to="/new" className="rounded-lg bg-sky-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-sky-700">
          Новый сбор
        </Link>
      </div>
      {recent.length > 0 && (
        <Card title="Последние задачи">
          <div className="space-y-2">
            {recent.map((job) => (
              <JobCard key={job.job_id} job={job} />
            ))}
          </div>
        </Card>
      )}
      {runs.data.runs.length === 0 && (
        <Card>
          <p className="text-slate-500">Сборов пока нет. Начните с нового сбора.</p>
        </Card>
      )}
      <ul className="space-y-2">
        {runs.data.runs.map((run) => (
          <li key={run.run_id}>
            <Link
              to={`/runs/${run.run_id}`}
              className="block rounded-2xl bg-white p-4 shadow-sm ring-1 ring-slate-200 hover:ring-sky-400 dark:bg-slate-900 dark:ring-slate-800"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="font-medium">{runTitle(run)}</p>
                <StatusBadge status={run.status} />
              </div>
              <div className="mt-1 flex flex-wrap items-center gap-x-4 gap-y-1 text-sm text-slate-500">
                <span>{formatDate(run.started_at)}</span>
                <span>видео: {formatNumber(run.videos_processed)}</span>
                <span>комментариев: {formatNumber(run.top_level_comments)}</span>
                <span>ответов: {formatNumber(run.replies)}</span>
                <Retention run={run} />
              </div>
            </Link>
          </li>
        ))}
      </ul>
      {runs.data.issues.length > 0 && (
        <Card title="Повреждённые папки">
          <ul className="space-y-1 text-sm">
            {runs.data.issues.map((issue) => (
              <li key={issue.run_id}>
                <span className="font-mono text-xs">{issue.run_id}</span>: {issue.message}
              </li>
            ))}
          </ul>
        </Card>
      )}
    </div>
  );
}
