import { useRef, useState } from "react";
import { Link, useParams } from "react-router";

import {
  IndexTrend,
  LABEL_COLORS,
  LABEL_NAMES,
  LABELS,
  type ShareRow,
  ShareBars,
  ShareTable,
  TrendTable,
  ViewToggle,
  formatIndex,
  formatShare,
  groupName,
} from "../components/charts";
import { Badge, Button, Card, ErrorText, Loading, StatusBadge, formatDate, formatNumber } from "../components/ui";
import { type LabeledFilter, useLabeledComments, useSentiment } from "../queries";
import type { SentimentLabel, SentimentOverview } from "../types";

const PERIODS: [SentimentOverview["period"], string][] = [
  ["day", "по дням"],
  ["week", "по неделям"],
  ["month", "по месяцам"],
];
const TOP_VIDEOS = 10;

function Tile({ title, value, hint }: { title: string; value: string; hint?: string }) {
  return (
    <div className="rounded-2xl bg-white p-4 shadow-sm ring-1 ring-slate-200 dark:bg-slate-900 dark:ring-slate-800">
      <p className="text-xs text-slate-500">{title}</p>
      <p className="mt-1 text-2xl font-semibold tabular-nums">{value}</p>
      {hint && <p className="text-xs text-slate-500">{hint}</p>}
    </div>
  );
}

function Comments({
  runId,
  analysisId,
  filter,
  setFilter,
  titles,
}: {
  runId: string;
  analysisId: string;
  filter: LabeledFilter;
  setFilter: (filter: LabeledFilter) => void;
  titles: Map<string, string>;
}) {
  const comments = useLabeledComments(runId, analysisId, filter);
  const total = comments.data?.total ?? 0;
  const chips = [
    filter.label && { key: "label", text: LABEL_NAMES[filter.label as SentimentLabel] },
    filter.language && { key: "language", text: groupName(filter.language) },
    filter.videoId && { key: "videoId", text: titles.get(filter.videoId) ?? filter.videoId },
  ].filter(Boolean) as { key: keyof LabeledFilter; text: string }[];
  return (
    <Card title={`Комментарии с метками${comments.data ? `: ${formatNumber(total)}` : ""}`}>
      <div className="mb-3 flex flex-wrap items-center gap-2 text-sm">
        {LABELS.map((label) => (
          <button
            key={label}
            type="button"
            aria-pressed={filter.label === label}
            onClick={() => setFilter({ ...filter, offset: 0, label: filter.label === label ? "" : label })}
            className={`flex items-center gap-1.5 rounded-full px-3 py-1 ring-1 ${
              filter.label === label ? "bg-slate-200 ring-slate-400 dark:bg-slate-800" : "ring-slate-300 dark:ring-slate-700"
            }`}
          >
            <span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: LABEL_COLORS[label] }} />
            {LABEL_NAMES[label]}
          </button>
        ))}
        {chips
          .filter((chip) => chip.key !== "label")
          .map((chip) => (
            <button
              key={chip.key}
              type="button"
              onClick={() => setFilter({ ...filter, offset: 0, [chip.key]: "" })}
              className="rounded-full bg-slate-200 px-3 py-1 dark:bg-slate-800"
              aria-label={`Убрать фильтр ${chip.text}`}
            >
              {chip.text.length > 40 ? `${chip.text.slice(0, 39)}…` : chip.text} ✕
            </button>
          ))}
      </div>
      <p className="mb-2 text-xs text-slate-500">Нажмите на полосу графика, чтобы увидеть её комментарии.</p>
      <ErrorText error={comments.error} />
      <ul className="divide-y divide-slate-200 dark:divide-slate-800">
        {comments.data?.comments.map((comment) => (
          <li key={comment.comment_id} className="flex gap-3 py-2">
            <span
              className="mt-1.5 inline-block h-2.5 w-2.5 shrink-0 rounded-sm"
              style={{ background: LABEL_COLORS[comment.label] }}
              aria-hidden
            />
            <div className="min-w-0">
              <p className="whitespace-pre-wrap break-words text-sm">{comment.text ?? "(текст недоступен)"}</p>
              <p className="mt-0.5 text-xs text-slate-500">
                {LABEL_NAMES[comment.label]} · уверенность {Math.round(comment.confidence * 100)}% ·{" "}
                {groupName(comment.language ?? "emoji")} · {formatDate(comment.published_at)}
                {comment.parent_id && " · ответ"}
              </p>
            </div>
          </li>
        ))}
      </ul>
      {total > 20 && (
        <div className="mt-3 flex items-center justify-between text-sm">
          <Button disabled={filter.offset === 0} onClick={() => setFilter({ ...filter, offset: Math.max(0, filter.offset - 20) })}>
            Назад
          </Button>
          <span className="text-slate-500">
            {filter.offset + 1}-{Math.min(filter.offset + 20, total)} из {formatNumber(total)}
          </span>
          <Button disabled={filter.offset + 20 >= total} onClick={() => setFilter({ ...filter, offset: filter.offset + 20 })}>
            Дальше
          </Button>
        </div>
      )}
    </Card>
  );
}

export function SentimentPage() {
  const { runId = "", analysisId = "" } = useParams();
  const [period, setPeriod] = useState<SentimentOverview["period"]>("month");
  const [filter, setFilter] = useState<LabeledFilter>({ offset: 0, label: "", language: "", videoId: "" });
  const sentiment = useSentiment(runId, analysisId, period);
  const commentsRef = useRef<HTMLDivElement>(null);
  if (sentiment.isPending) return <Loading />;
  if (sentiment.isError) {
    return (
      <div className="space-y-2">
        <ErrorText error={sentiment.error} />
        <Link to={`/runs/${runId}`} className="text-sm text-sky-700 hover:underline dark:text-sky-400">
          К сбору
        </Link>
      </div>
    );
  }
  const data = sentiment.data;
  const overall = data.overall;
  const languages: ShareRow[] = Object.entries(data.by_language)
    .sort((a, b) => b[1].total - a[1].total)
    .map(([key, counts]) => ({ key, name: groupName(key), counts }));
  const scopes: ShareRow[] = Object.entries(data.by_scope).map(([key, counts]) => ({ key, name: groupName(key), counts }));
  const videos: ShareRow[] = data.by_video
    .slice(0, TOP_VIDEOS)
    .map((video) => ({ key: video.video_id, name: video.title ?? video.video_id, counts: video.counts }));
  const titles = new Map(data.by_video.map((video) => [video.video_id, video.title ?? video.video_id]));
  const choose = (next: LabeledFilter) => {
    setFilter(next);
    commentsRef.current?.scrollIntoView?.({ behavior: "smooth", block: "start" });
  };
  const selectLanguage = (language: string, label: SentimentLabel) =>
    choose({ offset: 0, label, language, videoId: "" });
  const selectVideo = (videoId: string, label: SentimentLabel) =>
    choose({ offset: 0, label, language: "", videoId });
  return (
    <div className="space-y-4">
      <div>
        <Link to={`/runs/${runId}`} className="text-sm text-sky-700 hover:underline dark:text-sky-400">
          ← К сбору
        </Link>
        <div className="mt-1 flex flex-wrap items-center gap-2">
          <h1 className="text-xl font-semibold">Тональность</h1>
          <StatusBadge status={data.report.status} />
        </div>
        <p className="break-all text-xs text-slate-500">
          {data.report.model_id} · {formatDate(data.report.started_at)}
        </p>
      </div>
      {data.report.status !== "completed" && (
        <Badge tone="bg-amber-100 text-amber-800 dark:bg-amber-950 dark:text-amber-300">
          анализ или его источник неполный - доли считаются по обработанным комментариям
        </Badge>
      )}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <Tile title="Проанализировано" value={formatNumber(overall.total)} hint="комментариев" />
        <Tile title="Индекс тональности" value={formatIndex(overall.index)} hint="от -1 до +1" />
        <Tile title="Позитив" value={formatShare(overall.positive, overall.total)} hint={`${formatNumber(overall.positive)} комм.`} />
        <Tile title="Негатив" value={formatShare(overall.negative, overall.total)} hint={`${formatNumber(overall.negative)} комм.`} />
      </div>
      <Card title="По языкам">
        <ViewToggle
          chart={<ShareBars rows={languages} onSelect={selectLanguage} />}
          table={<ShareTable rows={languages} />}
        />
      </Card>
      <Card
        title="Тренд по времени"
        actions={
          <div className="flex gap-1" role="group" aria-label="Шаг времени">
            {PERIODS.map(([value, text]) => (
              <button
                key={value}
                type="button"
                aria-pressed={period === value}
                onClick={() => setPeriod(value)}
                className={`rounded-md px-2.5 py-1 text-xs ${period === value ? "bg-sky-600 text-white" : "ring-1 ring-slate-300 dark:ring-slate-700"}`}
              >
                {text}
              </button>
            ))}
          </div>
        }
      >
        <ViewToggle
          chart={<IndexTrend timeline={data.timeline} period={period} />}
          table={<TrendTable timeline={data.timeline} period={period} />}
        />
      </Card>
      <Card title="Комментарии к видео и ответы">
        <ViewToggle chart={<ShareBars rows={scopes} />} table={<ShareTable rows={scopes} />} />
      </Card>
      <Card title={`По видео${data.by_video.length > TOP_VIDEOS ? ` (${TOP_VIDEOS} самых обсуждаемых)` : ""}`}>
        <ViewToggle
          chart={<ShareBars
              rows={videos}
              labelWidth={window.matchMedia?.("(max-width: 639px)").matches ? 104 : 180}
              onSelect={selectVideo}
            />}
          table={<ShareTable rows={videos} />}
        />
      </Card>
      <div ref={commentsRef} className="scroll-mt-16">
        <Comments runId={runId} analysisId={analysisId} filter={filter} setFilter={setFilter} titles={titles} />
      </div>
    </div>
  );
}
