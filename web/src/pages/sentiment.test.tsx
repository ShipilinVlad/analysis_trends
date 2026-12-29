import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { mockApi, renderAt, signedIn } from "../test-utils";
import type { SentimentOverview } from "../types";

const RUN = "20261111T071334351753Z_5d4c1006e9e2";
const ANALYSIS = "sent_20261202T124323149524Z_41800dae951c";
const counts = (negative: number, neutral: number, positive: number) => {
  const total = negative + neutral + positive;
  return { negative, neutral, positive, total, index: total ? (positive - negative) / total : null };
};

const OVERVIEW: SentimentOverview = {
  report: { analysis_id: ANALYSIS, model_id: "xlmr-finetuned/x@bf16", status: "completed", started_at: "2026-12-02T12:43:23Z" },
  overall: counts(10, 20, 70),
  by_language: { ru: counts(5, 10, 35), en: counts(5, 10, 35) },
  by_scope: { video: counts(8, 15, 50), reply: counts(2, 5, 20), mention: counts(0, 0, 0) },
  by_video: [{ video_id: "v1", title: "Котята", counts: counts(10, 20, 70) }],
  period: "month",
  timeline: [{ period_start: "2026-11-01", language: "ru", counts: counts(5, 10, 35) }],
};

afterEach(() => {
  vi.unstubAllGlobals();
});

test("страница тональности: плитки, таблицы, шаг времени и комментарии", async () => {
  const calls = mockApi({
    ...signedIn,
    "GET /jobs": () => ({ status: 200, body: [] }),
    [`GET /runs/${RUN}/sentiment/${ANALYSIS}`]: (_, url) => ({
      status: 200,
      body: { ...OVERVIEW, period: url.searchParams.get("period") },
    }),
    [`GET /runs/${RUN}/sentiment/${ANALYSIS}/comments`]: (_, url) => ({
      status: 200,
      body: {
        total: 1,
        offset: 0,
        limit: 20,
        comments: [
          {
            comment_id: "c1",
            video_id: "v1",
            parent_id: null,
            published_at: "2026-11-10T00:00:00Z",
            language: "ru",
            scope: "video",
            label: url.searchParams.get("label") ?? "positive",
            confidence: 0.91,
            text: "Отличное видео",
          },
        ],
      },
    }),
  });
  const user = userEvent.setup();
  renderAt(`/runs/${RUN}/sentiment/${ANALYSIS}`);

  expect(await screen.findByText("+0.60")).toBeInTheDocument();
  expect(screen.getByText("70%")).toBeInTheDocument();
  expect(screen.getByText(/^xlmr-finetuned\/x@bf16 · /)).toBeInTheDocument();

  const [languages] = screen.getAllByRole("button", { name: "Показать таблицей" });
  await user.click(languages!);
  const table = screen.getByRole("table");
  expect(within(table).getByText("русский")).toBeInTheDocument();
  expect(within(table).getAllByText("+0.60")).toHaveLength(2);

  await user.click(screen.getByRole("button", { name: "по неделям" }));
  expect(calls.some((call) => call.url.searchParams.get("period") === "week")).toBe(true);

  expect(await screen.findByText("Отличное видео")).toBeInTheDocument();
  expect(screen.getByText(/уверенность 91%/)).toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: "негатив" }));
  const last = calls.findLast((call) => call.path.endsWith("/comments"));
  expect(last?.url.searchParams.get("label")).toBe("negative");
});

test("ссылка на графики из карточки сбора", async () => {
  mockApi({
    ...signedIn,
    "GET /jobs": () => ({ status: 200, body: [] }),
    "GET /settings": () => ({ status: 200, body: { settings: { public_names: [], frequent_names_min_comments: 0, frequent_names_min_videos: 1 }, api_key_configured: true, sentiment_models: [], default_sentiment_model: "none" } }),
    [`GET /runs/${RUN}/comments`]: () => ({ status: 200, body: { total: 0, offset: 0, limit: 50, comments: [] } }),
    [`GET /runs/${RUN}`]: () => ({
      status: 200,
      body: {
        summary: {
          run_id: RUN,
          status: "completed",
          started_at: "2026-11-11T07:13:34Z",
          finished_at: null,
          queries: [],
          requested_videos: 1,
          videos_processed: 1,
          top_level_comments: 1,
          replies: 0,
          review_due_at: "2099-01-01T00:00:00Z",
          expired: false,
        },
        videos: [],
        preprocessing: [
          {
            processing_id: "prep_1",
            current: true,
            status: "completed",
            started_at: null,
            output_records: 1,
            sentiment_included: 1,
            language_counts: {},
            analyses: [
              { analysis_id: ANALYSIS, current: true, model_id: "none", status: "completed", started_at: null, analyzed_records: 1, label_counts: null },
              { analysis_id: "sent_old", current: false, model_id: null, status: null, started_at: null, analyzed_records: null, label_counts: null },
            ],
          },
        ],
      },
    }),
  });

  renderAt(`/runs/${RUN}`);

  const links = await screen.findAllByRole("link", { name: "Графики" });
  expect(links).toHaveLength(1);
  expect(links[0]).toHaveAttribute("href", `/runs/${RUN}/sentiment/${ANALYSIS}`);
});
