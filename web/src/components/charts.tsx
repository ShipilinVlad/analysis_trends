import { type ReactNode, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  LabelList,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import type { LabelCounts, SentimentLabel, SentimentOverview } from "../types";
import { formatNumber } from "./ui";

export const LABELS: SentimentLabel[] = ["negative", "neutral", "positive"];

export const LABEL_NAMES: Record<SentimentLabel, string> = {
  negative: "негатив",
  neutral: "нейтрально",
  positive: "позитив",
};

export const LABEL_COLORS: Record<SentimentLabel, string> = {
  negative: "var(--viz-negative)",
  neutral: "var(--viz-neutral)",
  positive: "var(--viz-positive)",
};

export const TREND_LANGUAGES = ["ru", "en", "de"] as const;
export type TrendLanguage = (typeof TREND_LANGUAGES)[number];

const TREND_COLORS: Record<TrendLanguage, string> = {
  ru: "var(--viz-ru)",
  en: "var(--viz-en)",
  de: "var(--viz-de)",
};

const GROUP_NAMES: Record<string, string> = {
  ru: "русский",
  en: "английский",
  de: "немецкий",
  emoji: "только эмодзи",
  video: "к видео",
  reply: "ответы",
  mention: "обращения к @нику",
};

export const groupName = (key: string) => GROUP_NAMES[key] ?? key;

export const MIN_POINT = 5;

const percent = (part: number, total: number) => (total ? (part / total) * 100 : 0);
export const formatShare = (part: number, total: number) => `${Math.round(percent(part, total))}%`;
export const formatIndex = (value: number | null | undefined) =>
  value === null || value === undefined ? "-" : `${value > 0 ? "+" : ""}${value.toFixed(2)}`;

const axisTick = { fill: "var(--viz-axis)", fontSize: 12 };

function TooltipBox({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="rounded-lg bg-white px-3 py-2 text-xs shadow-md ring-1 ring-slate-200 dark:bg-slate-900 dark:ring-slate-700">
      <p className="mb-1 font-medium">{title}</p>
      {children}
    </div>
  );
}

function Swatch({ color, line = false }: { color: string; line?: boolean }) {
  return line ? (
    <span className="inline-block h-0.5 w-4 rounded" style={{ background: color }} />
  ) : (
    <span className="inline-block h-3 w-3 rounded-sm" style={{ background: color }} />
  );
}

export function SentimentLegend() {
  return (
    <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-slate-600 dark:text-slate-400">
      {LABELS.map((label) => (
        <li key={label} className="flex items-center gap-1.5">
          <Swatch color={LABEL_COLORS[label]} />
          {LABEL_NAMES[label]}
        </li>
      ))}
    </ul>
  );
}

export function ViewToggle({ chart, table }: { chart: ReactNode; table: ReactNode }) {
  const [mode, setMode] = useState<"chart" | "table">("chart");
  return (
    <div className="space-y-2">
      <div className="flex justify-end">
        <button
          type="button"
          className="text-xs text-sky-700 hover:underline dark:text-sky-400"
          onClick={() => setMode(mode === "chart" ? "table" : "chart")}
        >
          {mode === "chart" ? "Показать таблицей" : "Показать графиком"}
        </button>
      </div>
      {mode === "chart" ? chart : table}
    </div>
  );
}

export type ShareRow = { key: string; name: string; counts: LabelCounts };

export function ShareTable({ rows }: { rows: ShareRow[] }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead className="text-left text-xs text-slate-500">
          <tr>
            <th className="py-1 pr-3 font-medium">Группа</th>
            {LABELS.map((label) => (
              <th key={label} className="py-1 pr-3 text-right font-medium">
                {LABEL_NAMES[label]}
              </th>
            ))}
            <th className="py-1 pr-3 text-right font-medium">всего</th>
            <th className="py-1 text-right font-medium">индекс</th>
          </tr>
        </thead>
        <tbody className="tabular-nums">
          {rows.map((row) => (
            <tr key={row.key} className="border-t border-slate-200 dark:border-slate-800">
              <td className="py-1 pr-3">{row.name}</td>
              {LABELS.map((label) => (
                <td key={label} className="py-1 pr-3 text-right">
                  {formatNumber(row.counts[label])}{" "}
                  <span className="text-slate-500">({formatShare(row.counts[label], row.counts.total)})</span>
                </td>
              ))}
              <td className="py-1 pr-3 text-right">{formatNumber(row.counts.total)}</td>
              <td className="py-1 text-right">{formatIndex(row.counts.index)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

type ShareDatum = ShareRow & Record<SentimentLabel, number> & { display: string };

const shorten = (value: string, length: number) =>
  value.length > length ? `${value.slice(0, length - 1)}…` : value;

export function ShareBars({
  rows,
  onSelect,
  labelWidth,
}: {
  rows: ShareRow[];
  onSelect?: (key: string, label: SentimentLabel) => void;
  labelWidth?: number;
}) {
  const narrow = typeof window !== "undefined" && window.matchMedia?.("(max-width: 639px)").matches;
  const width = labelWidth ?? (narrow ? 104 : 150);
  const data: ShareDatum[] = rows.map((row) => ({
    ...row,
    display: `${shorten(row.name, narrow ? 12 : width > 150 ? 26 : 18)} · ${formatNumber(row.counts.total)}`,
    negative: percent(row.counts.negative, row.counts.total),
    neutral: percent(row.counts.neutral, row.counts.total),
    positive: percent(row.counts.positive, row.counts.total),
  }));
  return (
    <div className="space-y-2">
      <SentimentLegend />
      <div style={{ height: rows.length * 40 + 24 }}>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} layout="vertical" margin={{ top: 0, right: 8, bottom: 0, left: 0 }} barCategoryGap={8}>
            <XAxis type="number" domain={[0, 100]} hide />
            <YAxis
              type="category"
              dataKey="display"
              width={width}
              tick={axisTick}
              tickLine={false}
              axisLine={false}
            />
            <Tooltip
              cursor={{ fill: "var(--viz-grid)", opacity: 0.5 }}
              content={({ active, payload }) => {
                const row = payload?.[0]?.payload as ShareDatum | undefined;
                if (!active || !row) return null;
                return (
                  <TooltipBox title={row.name}>
                    {LABELS.map((label) => (
                      <p key={label} className="flex items-center gap-1.5">
                        <Swatch color={LABEL_COLORS[label]} />
                        {LABEL_NAMES[label]}: {formatNumber(row.counts[label])} ({formatShare(row.counts[label], row.counts.total)})
                      </p>
                    ))}
                    <p className="mt-1 text-slate-500">
                      всего {formatNumber(row.counts.total)}, индекс {formatIndex(row.counts.index)}
                    </p>
                  </TooltipBox>
                );
              }}
            />
            {LABELS.map((label, index) => (
              <Bar
                key={label}
                dataKey={label}
                stackId="share"
                fill={LABEL_COLORS[label]}
                stroke="var(--viz-surface)"
                strokeWidth={2}
                radius={index === 0 ? [4, 0, 0, 4] : index === LABELS.length - 1 ? [0, 4, 4, 0] : 0}
                cursor={onSelect ? "pointer" : undefined}
                onClick={(datum: ShareDatum) => onSelect?.(datum.key, label)}
                isAnimationActive={false}
              >
                <LabelList
                  dataKey={label}
                  position="center"
                  fill="#ffffff"
                  fontSize={11}
                  formatter={(value: number) => (value >= 12 ? `${Math.round(value)}%` : "")}
                />
              </Bar>
            ))}
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

type TrendDatum = { period: string } & Partial<Record<TrendLanguage, number | null>> &
  Partial<Record<`${TrendLanguage}_n`, number>>;

function nextPeriod(value: string, period: SentimentOverview["period"]) {
  const date = new Date(`${value}T00:00:00Z`);
  if (period === "month") date.setUTCMonth(date.getUTCMonth() + 1);
  else date.setUTCDate(date.getUTCDate() + (period === "week" ? 7 : 1));
  return date.toISOString().slice(0, 10);
}

export function trendData(timeline: SentimentOverview["timeline"], period: SentimentOverview["period"]) {
  const rows = new Map<string, TrendDatum>();
  const present = new Set<TrendLanguage>();
  for (const point of timeline) {
    const language = point.language as TrendLanguage;
    if (!TREND_LANGUAGES.includes(language)) continue;
    const row = rows.get(point.period_start) ?? { period: point.period_start };
    row[`${language}_n`] = point.counts.total;
    row[language] = point.counts.total >= MIN_POINT ? point.counts.index : null;
    if (point.counts.total >= MIN_POINT) present.add(language);
    rows.set(point.period_start, row);
  }
  const keys = [...rows.keys()].sort();
  const data: TrendDatum[] = [];
  if (keys.length > 0) {
    const last = keys[keys.length - 1] as string;
    for (let current = keys[0] as string; current <= last; current = nextPeriod(current, period)) {
      data.push(rows.get(current) ?? { period: current });
    }
  }
  return { data, languages: TREND_LANGUAGES.filter((language) => present.has(language)) };
}

const periodFormat = {
  day: new Intl.DateTimeFormat("ru-RU", { day: "numeric", month: "short", year: "2-digit" }),
  week: new Intl.DateTimeFormat("ru-RU", { day: "numeric", month: "short", year: "2-digit" }),
  month: new Intl.DateTimeFormat("ru-RU", { month: "short", year: "numeric" }),
};

export const formatPeriod = (value: string, period: SentimentOverview["period"]) =>
  periodFormat[period].format(new Date(`${value}T00:00:00Z`));

export function IndexTrend({
  timeline,
  period,
}: {
  timeline: SentimentOverview["timeline"];
  period: SentimentOverview["period"];
}) {
  const { data, languages } = trendData(timeline, period);
  if (languages.length === 0) {
    return (
      <p className="text-sm text-slate-500">
        Недостаточно данных: для точки нужно хотя бы {MIN_POINT} комментариев на языке за период.
      </p>
    );
  }
  const lastIndex = Object.fromEntries(
    languages.map((language) => [language, data.findLastIndex((row) => typeof row[language] === "number")]),
  ) as Record<TrendLanguage, number>;
  const ends = languages
    .map((language) => ({ language, value: Number(data[lastIndex[language]]?.[language] ?? 0) }))
    .sort((a, b) => b.value - a.value);
  const nudge: Partial<Record<TrendLanguage, number>> = {};
  ends.forEach((end, position) => {
    const above = ends[position - 1];
    const close = above !== undefined && above.value - end.value < 0.15;
    nudge[end.language] = close ? (nudge[above.language] ?? 0) + 14 : 0;
  });
  return (
    <div className="space-y-2">
      <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-slate-600 dark:text-slate-400">
        {languages.map((language) => (
          <li key={language} className="flex items-center gap-1.5">
            <Swatch color={TREND_COLORS[language]} line />
            {groupName(language)}
          </li>
        ))}
      </ul>
      <div className="h-72">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 8, right: 56, bottom: 0, left: 0 }}>
            <CartesianGrid stroke="var(--viz-grid)" vertical={false} />
            <XAxis
              dataKey="period"
              tick={axisTick}
              tickLine={false}
              axisLine={{ stroke: "var(--viz-grid)" }}
              tickFormatter={(value: string) => formatPeriod(value, period)}
              minTickGap={24}
            />
            <YAxis
              domain={[-1, 1]}
              ticks={[-1, -0.5, 0, 0.5, 1]}
              tick={axisTick}
              tickLine={false}
              axisLine={false}
              width={40}
              tickFormatter={(value: number) => formatIndex(value)}
            />
            <ReferenceLine y={0} stroke="var(--viz-axis)" strokeDasharray="4 4" />
            <Tooltip
              cursor={{ stroke: "var(--viz-axis)", strokeWidth: 1 }}
              content={({ active, payload, label }) => {
                const row = payload?.[0]?.payload as TrendDatum | undefined;
                if (!active || !row) return null;
                return (
                  <TooltipBox title={formatPeriod(String(label), period)}>
                    {languages.map((language) => (
                      <p key={language} className="flex items-center gap-1.5">
                        <Swatch color={TREND_COLORS[language]} line />
                        {groupName(language)}: {formatIndex(row[language])}
                        <span className="text-slate-500">({formatNumber(row[`${language}_n`] ?? 0)} комм.)</span>
                      </p>
                    ))}
                  </TooltipBox>
                );
              }}
            />
            {languages.map((language) => (
              <Line
                key={language}
                type="linear"
                dataKey={language}
                name={groupName(language)}
                stroke={TREND_COLORS[language]}
                strokeWidth={2}
                dot={{ r: 3, fill: TREND_COLORS[language], stroke: "var(--viz-surface)", strokeWidth: 2 }}
                activeDot={{ r: 5, stroke: "var(--viz-surface)", strokeWidth: 2 }}
                connectNulls={false}
                isAnimationActive={false}
              >
                <LabelList
                  dataKey={language}
                  content={({ x, y, index }) =>
                    index === lastIndex[language] ? (
                      <text
                        x={Number(x) + 8}
                        y={Number(y) + 4 + (nudge[language] ?? 0)}
                        fontSize={12}
                        fill="var(--viz-axis)"
                      >
                        {language}
                      </text>
                    ) : null
                  }
                />
              </Line>
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
      <p className="text-xs text-slate-500">
        Индекс = (позитив - негатив) / всего, от -1 до +1. Периоды, где на языке меньше {MIN_POINT} комментариев,
        пропущены. Дата - публикация комментария.
      </p>
    </div>
  );
}

export function TrendTable({
  timeline,
  period,
}: {
  timeline: SentimentOverview["timeline"];
  period: SentimentOverview["period"];
}) {
  return (
    <div className="max-h-80 overflow-auto">
      <table className="w-full text-sm">
        <thead className="sticky top-0 bg-white text-left text-xs text-slate-500 dark:bg-slate-900">
          <tr>
            <th className="py-1 pr-3 font-medium">Период</th>
            <th className="py-1 pr-3 font-medium">Группа</th>
            {LABELS.map((label) => (
              <th key={label} className="py-1 pr-3 text-right font-medium">
                {LABEL_NAMES[label]}
              </th>
            ))}
            <th className="py-1 text-right font-medium">индекс</th>
          </tr>
        </thead>
        <tbody className="tabular-nums">
          {timeline.map((point) => (
            <tr key={`${point.period_start}-${point.language}`} className="border-t border-slate-200 dark:border-slate-800">
              <td className="py-1 pr-3">{formatPeriod(point.period_start, period)}</td>
              <td className="py-1 pr-3">{groupName(point.language)}</td>
              {LABELS.map((label) => (
                <td key={label} className="py-1 pr-3 text-right">
                  {formatNumber(point.counts[label])}
                </td>
              ))}
              <td className="py-1 text-right">{formatIndex(point.counts.index)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
