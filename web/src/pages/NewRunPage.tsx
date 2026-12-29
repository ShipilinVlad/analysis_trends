import { type FormEvent, useState } from "react";

import { JobCard } from "../components/JobCard";
import { Button, Card, ErrorText, inputClass } from "../components/ui";
import { useJobs, useSettings, useStartCollection } from "../queries";

export function NewRunPage() {
  const [mode, setMode] = useState<"search" | "videos">("search");
  const [ru, setRu] = useState("");
  const [en, setEn] = useState("");
  const [de, setDe] = useState("");
  const [videos, setVideos] = useState("");
  const [preprocess, setPreprocess] = useState(true);
  const [sentiment, setSentiment] = useState(true);
  const [jobId, setJobId] = useState<string | null>(null);
  const settings = useSettings();
  const start = useStartCollection();
  const jobs = useJobs();
  const job = jobs.data?.find((item) => item.job_id === jobId);
  const busy = jobs.data?.some((item) => item.status === "running") ?? false;

  const submit = (event: FormEvent) => {
    event.preventDefault();
    start.mutate(
      mode === "search"
        ? { mode, ru, en, de: de || undefined, preprocess, sentiment: preprocess && sentiment }
        : { mode, videos, preprocess, sentiment: preprocess && sentiment },
      { onSuccess: (created) => setJobId(created.job_id) },
    );
  };

  return (
    <div className="space-y-4">
      <h1 className="text-xl font-semibold">Новый сбор</h1>
      {settings.data && !settings.data.api_key_configured && (
        <p className="rounded-xl bg-amber-50 p-3 text-sm text-amber-900 dark:bg-amber-950 dark:text-amber-200" role="alert">
          На сервере не задан ключ YouTube API, сбор не запустится.
        </p>
      )}
      <Card>
        <form className="space-y-4" onSubmit={submit}>
          <div className="inline-flex rounded-lg p-1 ring-1 ring-slate-300 dark:ring-slate-700" role="tablist">
            {(
              [
                ["search", "По поисковым запросам"],
                ["videos", "По списку видео"],
              ] as const
            ).map(([value, text]) => (
              <button
                key={value}
                type="button"
                role="tab"
                aria-selected={mode === value}
                onClick={() => setMode(value)}
                className={`rounded-md px-3 py-1.5 text-sm ${mode === value ? "bg-sky-600 text-white" : ""}`}
              >
                {text}
              </button>
            ))}
          </div>
          {mode === "search" ? (
            <div className="grid gap-3 sm:grid-cols-3">
              <label className="space-y-1">
                <span className="text-sm font-medium">Русский запрос</span>
                <input className={inputClass} required maxLength={200} value={ru} onChange={(e) => setRu(e.target.value)} />
              </label>
              <label className="space-y-1">
                <span className="text-sm font-medium">Английский запрос</span>
                <input className={inputClass} required maxLength={200} value={en} onChange={(e) => setEn(e.target.value)} />
              </label>
              <label className="space-y-1">
                <span className="text-sm font-medium">Немецкий запрос (по желанию)</span>
                <input className={inputClass} maxLength={200} value={de} onChange={(e) => setDe(e.target.value)} />
              </label>
            </div>
          ) : (
            <label className="block space-y-1">
              <span className="text-sm font-medium">Ссылки или ID видео (до 50, через пробел или с новой строки)</span>
              <textarea className={`${inputClass} min-h-28 font-mono`} required value={videos} onChange={(e) => setVideos(e.target.value)} />
            </label>
          )}
          <div className="space-y-2 text-sm">
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={preprocess} onChange={(e) => setPreprocess(e.target.checked)} />
              Сразу подготовить тексты (фильтры, язык, маскировка)
            </label>
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={preprocess && sentiment} disabled={!preprocess} onChange={(e) => setSentiment(e.target.checked)} />
              Затем оценить тональность
              {settings.data && <span className="text-slate-500">({settings.data.default_sentiment_model})</span>}
            </label>
          </div>
          <p className="text-xs text-slate-500">
            Лимиты видео и комментариев берутся из настроек сервера. Данные YouTube нужно обновить или удалить в течение 30 дней.
          </p>
          <ErrorText error={start.error} />
          <Button type="submit" variant="primary" disabled={start.isPending || busy}>
            {busy ? "Уже идёт другая задача" : "Начать сбор"}
          </Button>
        </form>
      </Card>
      {job && job.status !== "running" && <JobCard job={job} />}
    </div>
  );
}
