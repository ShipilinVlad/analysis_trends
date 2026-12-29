import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { mockApi, renderAt, signedIn } from "../test-utils";
import type { Job, RunDetail, RunSummary } from "../types";

const RUN: RunSummary = {
  run_id: "20261111T071334351753Z_5d4c1006e9e2",
  status: "partial",
  started_at: "2026-11-11T07:13:34Z",
  finished_at: "2026-11-11T07:20:00Z",
  queries: [
    { query_id: "ru", language_hint: "ru", text: "котики" },
    { query_id: "en", language_hint: "en", text: "cats" },
  ],
  requested_videos: 0,
  videos_processed: 13,
  top_level_comments: 606,
  replies: 324,
  review_due_at: "2099-12-11T07:13:34Z",
  expired: false,
};

const DETAIL: RunDetail = {
  summary: RUN,
  videos: [{ video_id: "XAzc3bgacc8", title: "Милые котята", published_at: "2025-08-25T05:50:44Z" }],
  preprocessing: [
    {
      processing_id: "prep_old",
      current: false,
      status: null,
      started_at: null,
      output_records: null,
      sentiment_included: null,
      language_counts: null,
      analyses: [],
    },
    {
      processing_id: "prep_20261202T095146229001Z_21681dd8dcdf",
      current: true,
      status: "completed",
      started_at: "2026-12-02T09:51:46Z",
      output_records: 930,
      sentiment_included: 669,
      language_counts: { ru: 400, en: 150 },
      analyses: [
        {
          analysis_id: "sent_x",
          current: true,
          model_id: "xlmr-finetuned/xlmr_1@bf16",
          status: "completed",
          started_at: "2026-12-02T12:43:23Z",
          analyzed_records: 669,
          label_counts: null,
        },
      ],
    },
  ],
};

function job(changes: Partial<Job> = {}): Job {
  return {
    job_id: "job_1",
    kind: "collect",
    description: "Сбор по запросам: котики, cats",
    requested_by: "anna",
    status: "running",
    created_at: "2026-12-02T10:00:00Z",
    finished_at: null,
    cancel_requested: false,
    progress: {},
    result: {},
    error: null,
    ...changes,
  };
}

const settings = {
  "GET /settings": () => ({
    status: 200,
    body: {
      settings: { public_names: [], frequent_names_min_comments: 0, frequent_names_min_videos: 1 },
      api_key_configured: true,
      sentiment_models: ["xlmr-finetuned", "embeddings-logreg", "xlmr-twitter"],
      default_sentiment_model: "xlmr-finetuned",
    },
  }),
};

afterEach(() => {
  vi.unstubAllGlobals();
});

test("список сборов со статусами, сроком и повреждёнными папками", async () => {
  mockApi({
    ...signedIn,
    "GET /jobs": () => ({ status: 200, body: [] }),
    "GET /runs": () => ({
      status: 200,
      body: {
        runs: [
          RUN,
          { ...RUN, run_id: "20261111T061238931804Z_2595639f6c93", queries: [], requested_videos: 2, status: "completed", expired: true },
        ],
        issues: [{ run_id: "20260101T000000000000Z_000000000000", message: "Нет обычного файла report.json" }],
      },
    }),
  });

  renderAt("/");

  const link = await screen.findByRole("link", { name: /котики · cats/ });
  expect(link).toHaveAttribute("href", `/runs/${RUN.run_id}`);
  expect(within(link).getByText("частично")).toBeInTheDocument();
  expect(within(link).getByText("комментариев: 606")).toBeInTheDocument();
  expect(screen.getByText("Видео: 2")).toBeInTheDocument();
  expect(screen.getByText("срок хранения истёк")).toBeInTheDocument();
  expect(screen.getByText(/Нет обычного файла report.json/)).toBeInTheDocument();
});

test("новый сбор по запросам отправляет задачу и показывает прогресс", async () => {
  let created: Job | null = null;
  const calls = mockApi({
    ...signedIn,
    ...settings,
    "GET /jobs": () => ({ status: 200, body: created ? [created] : [] }),
    "POST /jobs/collect": () => {
      created = job({ progress: { videos_found: 3, videos_processed: 1, top_level_comments: 120, replies: 4 } });
      return { status: 202, body: created };
    },
  });
  const user = userEvent.setup();
  renderAt("/new");

  await user.type(await screen.findByLabelText("Русский запрос"), "котики");
  await user.type(screen.getByLabelText("Английский запрос"), "cats");
  await user.click(screen.getByLabelText(/Затем оценить тональность/));
  await user.click(screen.getByRole("button", { name: "Начать сбор" }));

  expect(calls.find((call) => call.path === "/jobs/collect")?.body).toEqual({
    mode: "search",
    ru: "котики",
    en: "cats",
    preprocess: true,
    sentiment: false,
  });
  expect(await screen.findByText("Комментариев: 120, ответов: 4")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Уже идёт другая задача" })).toBeDisabled();
});

test("сбор по видео и предупреждение о ключе", async () => {
  const calls = mockApi({
    ...signedIn,
    "GET /settings": () => ({
      status: 200,
      body: { settings: { public_names: [], frequent_names_min_comments: 0, frequent_names_min_videos: 1 }, api_key_configured: false, sentiment_models: [], default_sentiment_model: "xlmr-twitter" },
    }),
    "GET /jobs": () => ({ status: 200, body: [] }),
    "POST /jobs/collect": () => ({ status: 409, body: { detail: "На сервере не задан YOUTUBE_API_KEY" } }),
  });
  const user = userEvent.setup();
  renderAt("/new");

  expect(await screen.findByText(/не задан ключ YouTube API/)).toBeInTheDocument();
  await user.click(screen.getByRole("tab", { name: "По списку видео" }));
  await user.type(screen.getByLabelText(/Ссылки или ID видео/), "https://youtu.be/XAzc3bgacc8");
  await user.click(screen.getByLabelText(/Сразу подготовить тексты/));
  await user.click(screen.getByRole("button", { name: "Начать сбор" }));

  expect(calls.find((call) => call.path === "/jobs/collect")?.body).toEqual({
    mode: "videos",
    videos: "https://youtu.be/XAzc3bgacc8",
    preprocess: false,
    sentiment: false,
  });
  expect(await screen.findByText("На сервере не задан YOUTUBE_API_KEY")).toBeInTheDocument();
});

test("карточка сбора: обработка, запуск тональности и комментарии", async () => {
  const calls = mockApi({
    ...signedIn,
    ...settings,
    "GET /jobs": () => ({ status: 200, body: [] }),
    [`GET /runs/${RUN.run_id}`]: () => ({ status: 200, body: DETAIL }),
    [`GET /runs/${RUN.run_id}/comments`]: (_, url) => ({
      status: 200,
      body: {
        total: url.searchParams.get("search") ? 1 : 120,
        offset: Number(url.searchParams.get("offset")),
        limit: 50,
        comments: [
          {
            comment_id: "c1",
            video_id: "XAzc3bgacc8",
            parent_id: null,
            text: url.searchParams.get("search") ? "Котики лучшие" : "Первый комментарий",
            published_at: "2026-11-10T00:00:00Z",
          },
        ],
      },
    }),
    "POST /jobs/sentiment": () => ({ status: 202, body: job({ kind: "sentiment" }) }),
  });
  const user = userEvent.setup();
  renderAt(`/runs/${RUN.run_id}`);

  expect(await screen.findByRole("heading", { name: "котики · cats" })).toBeInTheDocument();
  expect(screen.getByText(/записей 930 · для тональности 669 · ru 400, en 150/)).toBeInTheDocument();
  expect(screen.getByText(/повторите предобработку/)).toBeInTheDocument();
  expect(screen.getByText("xlmr-finetuned/xlmr_1@bf16")).toBeInTheDocument();
  expect(await screen.findByText("Первый комментарий")).toBeInTheDocument();
  expect(screen.getByText("1-50 из 120")).toBeInTheDocument();

  await user.click(screen.getByRole("button", { name: "Дальше" }));
  await waitFor(() =>
    expect(calls.some((call) => call.url.searchParams.get("offset") === "50")).toBe(true),
  );
  await user.type(screen.getByLabelText("Поиск по тексту"), "кот");
  await user.click(screen.getByRole("button", { name: "Найти" }));
  expect(await screen.findByText("Котики лучшие")).toBeInTheDocument();
  const searched = calls.findLast((call) => call.path.endsWith("/comments"));
  expect(searched?.url.searchParams.get("search")).toBe("кот");
  expect(searched?.url.searchParams.get("offset")).toBe("0");

  await user.selectOptions(screen.getByLabelText("Модель тональности"), "embeddings-logreg");
  await user.click(screen.getByRole("button", { name: "Оценить тональность" }));
  expect(calls.find((call) => call.path === "/jobs/sentiment")?.body).toEqual({
    run_id: RUN.run_id,
    model: "embeddings-logreg",
  });
});

test("активная задача видна на всех страницах и отменяется", async () => {
  let cancelled = false;
  const calls = mockApi({
    ...signedIn,
    "GET /runs": () => ({ status: 200, body: { runs: [], issues: [] } }),
    "GET /jobs": () => ({
      status: 200,
      body: [job({ cancel_requested: cancelled, progress: { phase: "preparation", records: 25, total: 100 } })],
    }),
    "POST /jobs/job_1/cancel": () => {
      cancelled = true;
      return { status: 200, body: job({ cancel_requested: true }) };
    },
  });
  const user = userEvent.setup();
  renderAt("/");

  expect(await screen.findByText("Этап «предобработка»: 25 из 100")).toBeInTheDocument();
  expect(screen.getByRole("progressbar")).toHaveAttribute("aria-valuenow", "25");
  await user.click(screen.getByRole("button", { name: "Отменить" }));

  expect(await screen.findByRole("button", { name: "Отменяется…" })).toBeDisabled();
  expect(calls.some((call) => call.path === "/jobs/job_1/cancel")).toBe(true);
});

test("неизвестный сбор", async () => {
  mockApi({
    ...signedIn,
    "GET /jobs": () => ({ status: 200, body: [] }),
  });

  renderAt("/runs/missing");

  expect(await screen.findByRole("alert")).toHaveTextContent("нет /runs/missing");
  expect(screen.getByRole("link", { name: "К списку сборов" })).toBeInTheDocument();
});
