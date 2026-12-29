import { type FormEvent, useState } from "react";
import { Link, useParams } from "react-router";

import { Button, Card, ErrorText, Loading, StatusBadge, formatDate, formatDay, formatNumber, inputClass } from "../components/ui";
import {
  type CommentFilter,
  useComments,
  useJobs,
  useRun,
  useSettings,
  useStartPreprocess,
  useStartSentiment,
} from "../queries";
import type { PreprocessingSummary, RunDetail } from "../types";

const PAGE = 50;

function Summary({ run }: { run: RunDetail }) {
  const summary = run.summary;
  const items: [string, string][] = [
    ["Начат", formatDate(summary.started_at)],
    ["Закончен", formatDate(summary.finished_at)],
    ["Видео", formatNumber(summary.videos_processed)],
    ["Комментариев", formatNumber(summary.top_level_comments)],
    ["Ответов", formatNumber(summary.replies)],
    ["Хранить до", formatDay(summary.review_due_at)],
  ];
  return (
    <dl className="grid grid-cols-2 gap-3 sm:grid-cols-3">
      {items.map(([term, value]) => (
        <div key={term}>
          <dt className="text-xs text-slate-500">{term}</dt>
          <dd className="font-medium">{value}</dd>
        </div>
      ))}
    </dl>
  );
}

function Processing({ item, runId }: { item: PreprocessingSummary; runId: string }) {
  return (
    <li className="space-y-1 rounded-xl p-3 ring-1 ring-slate-200 dark:ring-slate-800">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="min-w-0 break-all font-mono text-xs">{item.processing_id}</span>
        <StatusBadge status={item.current ? item.status : null} />
      </div>
      {item.current ? (
        <p className="text-sm text-slate-600 dark:text-slate-400">
          {formatDate(item.started_at)} · записей {formatNumber(item.output_records)} · для тональности{" "}
          {formatNumber(item.sentiment_included)}
          {item.language_counts &&
            ` · ${Object.entries(item.language_counts)
              .sort((a, b) => b[1] - a[1])
              .slice(0, 4)
              .map(([language, count]) => `${language} ${count}`)
              .join(", ")}`}
        </p>
      ) : (
        <p className="text-sm text-slate-500">Создана старой версией программы, повторите предобработку.</p>
      )}
      {item.analyses.length > 0 && (
        <ul className="space-y-1 pt-1">
          {item.analyses.map((analysis) => (
            <li key={analysis.analysis_id} className="flex flex-wrap items-center gap-2 text-sm">
              <StatusBadge status={analysis.current ? analysis.status : null} />
              <span className="min-w-0 break-all">{analysis.model_id ?? analysis.analysis_id}</span>
              <span className="text-slate-500">
                {formatDate(analysis.started_at)} · {formatNumber(analysis.analyzed_records)} комм.
              </span>
              {analysis.current && (
                <Link
                  to={`/runs/${runId}/sentiment/${analysis.analysis_id}`}
                  className="font-medium text-sky-700 hover:underline dark:text-sky-400"
                >
                  Графики
                </Link>
              )}
            </li>
          ))}
        </ul>
      )}
    </li>
  );
}

function Actions({ run }: { run: RunDetail }) {
  const settings = useSettings();
  const jobs = useJobs();
  const preprocess = useStartPreprocess();
  const sentiment = useStartSentiment();
  const [model, setModel] = useState("");
  const busy = jobs.data?.some((job) => job.status === "running") ?? false;
  const hasCurrent = run.preprocessing.some((item) => item.current);
  const runId = run.summary.run_id;
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-2">
        <Button disabled={busy || preprocess.isPending} onClick={() => preprocess.mutate({ run_id: runId })}>
          Повторить предобработку
        </Button>
        <select
          aria-label="Модель тональности"
          className={inputClass.replace("w-full", "w-auto")}
          value={model}
          onChange={(event) => setModel(event.target.value)}
        >
          <option value="">по умолчанию{settings.data ? ` (${settings.data.default_sentiment_model})` : ""}</option>
          {settings.data?.sentiment_models.map((name) => (
            <option key={name} value={name}>
              {name}
            </option>
          ))}
        </select>
        <Button
          variant="primary"
          disabled={busy || !hasCurrent || sentiment.isPending}
          title={hasCurrent ? undefined : "Сначала нужна предобработка текущей версии"}
          onClick={() => sentiment.mutate({ run_id: runId, model: model || undefined })}
        >
          Оценить тональность
        </Button>
      </div>
      {busy && <p className="text-xs text-slate-500">Дождитесь окончания текущей задачи.</p>}
      <ErrorText error={preprocess.error ?? sentiment.error} />
    </div>
  );
}

function Comments({ run }: { run: RunDetail }) {
  const [filter, setFilter] = useState<CommentFilter>({ offset: 0, limit: PAGE, search: "", videoId: "", replies: "" });
  const [search, setSearch] = useState("");
  const comments = useComments(run.summary.run_id, filter);
  const titles = new Map(run.videos.map((video) => [video.video_id, video.title]));
  const update = (changes: Partial<CommentFilter>) => setFilter((current) => ({ ...current, offset: 0, ...changes }));
  const submit = (event: FormEvent) => {
    event.preventDefault();
    update({ search: search.trim() });
  };
  const total = comments.data?.total ?? 0;
  return (
    <Card title={`Комментарии${comments.data ? `: ${formatNumber(total)}` : ""}`}>
      <form className="mb-3 grid gap-2 sm:grid-cols-[1fr_auto_auto_auto]" onSubmit={submit}>
        <input
          className={inputClass}
          placeholder="Поиск по тексту"
          aria-label="Поиск по тексту"
          value={search}
          onChange={(event) => setSearch(event.target.value)}
        />
        <select aria-label="Видео" className={`${inputClass} sm:w-56`} value={filter.videoId} onChange={(event) => update({ videoId: event.target.value })}>
          <option value="">все видео</option>
          {run.videos.map((video) => (
            <option key={video.video_id} value={video.video_id}>
              {video.title}
            </option>
          ))}
        </select>
        <select
          aria-label="Тип"
          className={inputClass}
          value={filter.replies}
          onChange={(event) => update({ replies: event.target.value as CommentFilter["replies"] })}
        >
          <option value="">все</option>
          <option value="false">к видео</option>
          <option value="true">ответы</option>
        </select>
        <Button type="submit">Найти</Button>
      </form>
      <ErrorText error={comments.error} />
      <ul className="divide-y divide-slate-200 dark:divide-slate-800">
        {comments.data?.comments.map((comment) => (
          <li key={comment.comment_id} className="py-2">
            <p className="whitespace-pre-wrap break-words text-sm">{comment.text}</p>
            <p className="mt-0.5 text-xs text-slate-500">
              {formatDate(comment.published_at)}
              {comment.parent_id && " · ответ"}
              {titles.get(comment.video_id) && ` · ${titles.get(comment.video_id)}`}
            </p>
          </li>
        ))}
      </ul>
      {total > PAGE && (
        <div className="mt-3 flex items-center justify-between text-sm">
          <Button disabled={filter.offset === 0} onClick={() => setFilter({ ...filter, offset: Math.max(0, filter.offset - PAGE) })}>
            Назад
          </Button>
          <span className="text-slate-500">
            {filter.offset + 1}-{Math.min(filter.offset + PAGE, total)} из {formatNumber(total)}
          </span>
          <Button disabled={filter.offset + PAGE >= total} onClick={() => setFilter({ ...filter, offset: filter.offset + PAGE })}>
            Дальше
          </Button>
        </div>
      )}
    </Card>
  );
}

export function RunPage() {
  const { runId = "" } = useParams();
  const run = useRun(runId);
  if (run.isPending) return <Loading />;
  if (run.isError) {
    return (
      <div className="space-y-2">
        <ErrorText error={run.error} />
        <Link to="/" className="text-sm text-sky-700 hover:underline dark:text-sky-400">
          К списку сборов
        </Link>
      </div>
    );
  }
  const data = run.data;
  const title = data.summary.queries.map((query) => query.text).join(" · ") || `Сбор по видео (${data.summary.requested_videos || data.summary.videos_processed})`;
  return (
    <div className="space-y-4">
      <div>
        <Link to="/" className="text-sm text-sky-700 hover:underline dark:text-sky-400">
          ← Сборы
        </Link>
        <div className="mt-1 flex flex-wrap items-center gap-2">
          <h1 className="text-xl font-semibold">{title}</h1>
          <StatusBadge status={data.summary.status} />
        </div>
        <p className="break-all font-mono text-xs text-slate-500">{data.summary.run_id}</p>
      </div>
      {data.summary.expired && (
        <p className="rounded-xl bg-red-50 p-3 text-sm text-red-800 dark:bg-red-950 dark:text-red-200" role="alert">
          Срок хранения данных истёк: обновите сбор или удалите его.
        </p>
      )}
      <Card>
        <Summary run={data} />
      </Card>
      <Card title="Обработка">
        <div className="mb-3">
          <Actions run={data} />
        </div>
        {data.preprocessing.length === 0 ? (
          <p className="text-sm text-slate-500">Предобработки ещё не было.</p>
        ) : (
          <ul className="space-y-2">
            {[...data.preprocessing].reverse().map((item) => (
              <Processing key={item.processing_id} item={item} runId={data.summary.run_id} />
            ))}
          </ul>
        )}
      </Card>
      {data.videos.length > 0 && (
        <Card title={`Видео: ${data.videos.length}`}>
          <ul className="space-y-1 text-sm">
            {data.videos.map((video) => (
              <li key={video.video_id} className="flex flex-col sm:flex-row sm:justify-between sm:gap-4">
                <a
                  className="text-sky-700 hover:underline dark:text-sky-400"
                  href={`https://www.youtube.com/watch?v=${video.video_id}`}
                  target="_blank"
                  rel="noreferrer"
                >
                  {video.title}
                </a>
                <span className="shrink-0 text-xs text-slate-500 sm:text-sm">{formatDay(video.published_at)}</span>
              </li>
            ))}
          </ul>
        </Card>
      )}
      <Comments run={data} />
    </div>
  );
}
