import { formatIndex, formatShare, trendData } from "./charts";

const counts = (positive: number, negative: number, total: number) => ({
  positive,
  negative,
  neutral: total - positive - negative,
  total,
  index: (positive - negative) / total,
});

test("тренд: пропущенные месяцы на оси, малые точки скрыты, лишние языки не попадают", () => {
  const { data, languages } = trendData(
    [
      { period_start: "2026-01-01", language: "ru", counts: counts(6, 1, 10) },
      { period_start: "2026-01-01", language: "emoji", counts: counts(10, 0, 10) },
      { period_start: "2026-04-01", language: "ru", counts: counts(1, 1, 3) },
      { period_start: "2026-04-01", language: "en", counts: counts(4, 1, 5) },
    ],
    "month",
  );

  expect(data.map((row) => row.period)).toEqual(["2026-01-01", "2026-02-01", "2026-03-01", "2026-04-01"]);
  expect(data[0]?.ru).toBe(0.5);
  expect(data[1]?.ru).toBeUndefined();
  expect(data[3]?.ru).toBeNull();
  expect(data[3]?.ru_n).toBe(3);
  expect(data[3]?.en).toBeCloseTo(0.6);
  expect(languages).toEqual(["ru", "en"]);
});

test("тренд по неделям и дням идёт без пропусков", () => {
  const week = trendData(
    [
      { period_start: "2026-11-02", language: "de", counts: counts(5, 0, 5) },
      { period_start: "2026-11-23", language: "de", counts: counts(0, 5, 5) },
    ],
    "week",
  );
  const day = trendData(
    [
      { period_start: "2026-02-27", language: "ru", counts: counts(5, 0, 5) },
      { period_start: "2026-03-02", language: "ru", counts: counts(5, 0, 5) },
    ],
    "day",
  );

  expect(week.data.map((row) => row.period)).toEqual(["2026-11-02", "2026-11-09", "2026-11-16", "2026-11-23"]);
  expect(day.data).toHaveLength(4);
  expect(trendData([], "day")).toEqual({ data: [], languages: [] });
});

test("форматы индекса и долей", () => {
  expect(formatIndex(0.5)).toBe("+0.50");
  expect(formatIndex(-0.25)).toBe("-0.25");
  expect(formatIndex(null)).toBe("-");
  expect(formatShare(1, 3)).toBe("33%");
  expect(formatShare(0, 0)).toBe("0%");
});
