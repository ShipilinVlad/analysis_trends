import { type FormEvent, useEffect, useState } from "react";

import { Button, Card, ErrorText, inputClass } from "../components/ui";
import { useSavePublicNames, useSettings } from "../queries";

const parse = (text: string) =>
  text
    .split("\n")
    .map((line) => line.trim().replace(/\s+/g, " "))
    .filter(Boolean);

const toNumber = (value: string) => (/^\d+$/.test(value) ? Number(value) : NaN);

export function PublicNamesPage() {
  const settings = useSettings();
  const save = useSavePublicNames();
  const stored = settings.data?.settings;
  const [text, setText] = useState("");
  const [comments, setComments] = useState("0");
  const [videos, setVideos] = useState("1");
  const [saved, setSaved] = useState(false);

  useEffect(() => {
    if (!stored) return;
    setText(stored.public_names.join("\n"));
    setComments(String(stored.frequent_names_min_comments));
    setVideos(String(stored.frequent_names_min_videos));
  }, [stored]);

  const names = parse(text);
  const minComments = toNumber(comments);
  const minVideos = toNumber(videos);
  const tooLong = names.find((name) => name.length > 100);
  const badNumbers = !(minComments >= 0 && minComments <= 10000 && minVideos >= 1 && minVideos <= 10000);
  const changed =
    stored !== undefined &&
    (names.join("\n") !== stored.public_names.join("\n") ||
      minComments !== stored.frequent_names_min_comments ||
      minVideos !== stored.frequent_names_min_videos);

  const edit = (setter: (value: string) => void) => (value: string) => {
    setter(value);
    setSaved(false);
  };

  const submit = (event: FormEvent) => {
    event.preventDefault();
    setSaved(false);
    save.mutate(
      { names, frequent_names_min_comments: minComments, frequent_names_min_videos: minVideos },
      { onSuccess: () => setSaved(true) },
    );
  };

  return (
    <div className="space-y-4">
      <h1 className="text-xl font-semibold">Публичные имена</h1>
      <Card>
        <div className="space-y-2 text-sm text-slate-600 dark:text-slate-400">
          <p>
            При предобработке имена людей заменяются на <code>[PERSON]</code>. Не скрываются имена, которые есть в
            названиях видео сбора, в списке ниже или часто встречаются в комментариях: персонажи, известные люди,
            бренды.
          </p>
          <p>Падежи учитываются: «Мадара» оставит и «Мадару». Настройки действуют для следующих предобработок.</p>
        </div>
      </Card>
      <Card>
        {settings.isPending ? (
          <p className="text-sm text-slate-500">Загрузка…</p>
        ) : (
          <form onSubmit={submit} className="space-y-4">
            <label className="block space-y-1">
              <span className="text-sm font-medium">Список, одно имя на строку ({names.length})</span>
              <textarea
                value={text}
                onChange={(event) => edit(setText)(event.target.value)}
                rows={10}
                className={`${inputClass} font-mono`}
                placeholder={"Наруто\nМадара Учиха\nLightning McQueen"}
              />
              <span className="block text-xs text-slate-500">
                Строка «Мадара Учиха» оставит и полное имя, и каждую его часть.
              </span>
            </label>
            <fieldset className="space-y-2">
              <legend className="text-sm font-medium">Частые имена</legend>
              <div className="flex flex-wrap items-center gap-2 text-sm">
                <span>не скрывать имя, если оно есть в</span>
                <input
                  aria-label="Минимум комментариев"
                  inputMode="numeric"
                  value={comments}
                  onChange={(event) => edit(setComments)(event.target.value.trim())}
                  className={`${inputClass} w-20`}
                />
                <span>разных комментариях под</span>
                <input
                  aria-label="Минимум видео"
                  inputMode="numeric"
                  value={videos}
                  onChange={(event) => edit(setVideos)(event.target.value.trim())}
                  className={`${inputClass} w-20`}
                />
                <span>видео</span>
              </div>
              <span className="block text-xs text-slate-500">
                0 комментариев - правило выключено, по умолчанию 3 и 1. Редкое имя частного человека сюда не попадёт, но частое («Саша»)
                может, поэтому порог стоит проверить на своих данных.
              </span>
            </fieldset>
            {tooLong && (
              <p className="text-sm text-red-600 dark:text-red-400" role="alert">
                Имя длиннее 100 символов: {tooLong.slice(0, 30)}…
              </p>
            )}
            {badNumbers && (
              <p className="text-sm text-red-600 dark:text-red-400" role="alert">
                Комментариев - целое число от 0, видео - от 1.
              </p>
            )}
            <ErrorText error={settings.error ?? save.error} />
            <div className="flex items-center gap-3">
              <Button
                type="submit"
                variant="primary"
                disabled={!changed || !!tooLong || badNumbers || save.isPending}
              >
                {save.isPending ? "Сохранение…" : "Сохранить"}
              </Button>
              {saved && !changed && <span className="text-sm text-emerald-700 dark:text-emerald-400">Сохранено</span>}
            </div>
          </form>
        )}
      </Card>
    </div>
  );
}
