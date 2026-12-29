import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { mockApi, renderAt, signedIn } from "../test-utils";

const view = (names: string[], comments = 0, videos = 1) => ({
  settings: { public_names: names, frequent_names_min_comments: comments, frequent_names_min_videos: videos },
  api_key_configured: true,
  sentiment_models: [],
  default_sentiment_model: "xlmr-twitter",
});

afterEach(() => {
  vi.unstubAllGlobals();
});

test("список публичных имён и порог частых имён правятся и сохраняются", async () => {
  const calls = mockApi({
    ...signedIn,
    "GET /settings": () => ({ status: 200, body: view(["Наруто"]) }),
    "PUT /settings/public-names": (init) => {
      const body = JSON.parse(String(init?.body));
      return {
        status: 200,
        body: view([...body.names].sort(), body.frequent_names_min_comments, body.frequent_names_min_videos),
      };
    },
  });
  renderAt("/names");

  const field = await screen.findByRole("textbox", { name: /Список/ });
  await waitFor(() => expect(field).toHaveValue("Наруто"));
  const save = screen.getByRole("button", { name: "Сохранить" });
  expect(save).toBeDisabled();

  await userEvent.type(field, "\n  Мадара   Учиха \n\n");
  expect(screen.getByText("Список, одно имя на строку (2)")).toBeInTheDocument();
  const comments = screen.getByRole("textbox", { name: "Минимум комментариев" });
  await userEvent.clear(comments);
  await userEvent.type(comments, "5");
  await userEvent.click(save);

  expect(await screen.findByText("Сохранено")).toBeInTheDocument();
  expect(calls.find((call) => call.method === "PUT")?.body).toEqual({
    names: ["Наруто", "Мадара Учиха"],
    frequent_names_min_comments: 5,
    frequent_names_min_videos: 1,
  });
  expect(field).toHaveValue("Мадара Учиха\nНаруто");
  expect(comments).toHaveValue("5");
});

test("длинное имя и неверный порог блокируют сохранение, ошибка сервера видна", async () => {
  mockApi({
    ...signedIn,
    "GET /settings": () => ({ status: 200, body: view([]) }),
    "PUT /settings/public-names": () => ({ status: 422, body: { detail: "Слишком много имён" } }),
  });
  renderAt("/names");

  const field = await screen.findByRole("textbox", { name: /Список/ });
  const save = screen.getByRole("button", { name: "Сохранить" });
  await userEvent.click(field);
  await userEvent.paste("x".repeat(101));
  expect(screen.getByRole("alert")).toHaveTextContent("длиннее 100 символов");
  expect(save).toBeDisabled();

  await userEvent.clear(field);
  const videos = screen.getByRole("textbox", { name: "Минимум видео" });
  await userEvent.clear(videos);
  await userEvent.type(videos, "0");
  expect(screen.getByRole("alert")).toHaveTextContent("видео - от 1");
  expect(save).toBeDisabled();

  await userEvent.clear(videos);
  await userEvent.type(videos, "2");
  await userEvent.type(field, "Мадара");
  await userEvent.click(save);
  expect(await screen.findByText("Слишком много имён")).toBeInTheDocument();
});

test("в меню есть ссылка на имена", async () => {
  mockApi({
    ...signedIn,
    "GET /runs": () => ({ status: 200, body: { runs: [] } }),
    "GET /jobs": () => ({ status: 200, body: [] }),
  });
  renderAt("/");

  expect(await screen.findByRole("link", { name: "Имена" })).toHaveAttribute("href", "/names");
});
