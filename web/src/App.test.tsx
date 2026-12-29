import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { mockApi, renderAt } from "./test-utils";

afterEach(() => {
  vi.unstubAllGlobals();
});

test("гость попадает на страницу входа", async () => {
  mockApi({ "GET /auth/me": () => ({ status: 401, body: { detail: "Нужен вход" } }) });

  renderAt("/");

  expect(await screen.findByRole("button", { name: "Войти" })).toBeInTheDocument();
  expect(screen.getByText("Вход для команды проекта")).toBeInTheDocument();
});

test("успешный вход открывает главную", async () => {
  let loggedIn = false;
  const calls = mockApi({
    "GET /auth/me": () =>
      loggedIn ? { status: 200, body: { username: "anna" } } : { status: 401 },
    "POST /auth/login": () => {
      loggedIn = true;
      return { status: 200, body: { username: "anna" } };
    },
  });
  const user = userEvent.setup();
  renderAt("/");

  await user.type(await screen.findByLabelText("Имя пользователя"), "anna");
  await user.type(screen.getByLabelText("Пароль"), "correct horse battery");
  await user.click(screen.getByRole("button", { name: "Войти" }));

  expect(await screen.findByText("anna")).toBeInTheDocument();
  expect(vi.mocked(fetch).mock.calls.every(([, init]) => init?.credentials === "same-origin")).toBe(true);
  expect(screen.getByRole("button", { name: "Выйти" })).toBeInTheDocument();
  const login = calls.find((call) => call.path === "/auth/login");
  expect(login?.body).toEqual({
    username: "anna",
    password: "correct horse battery",
  });
});

test("ошибка входа показывается пользователю", async () => {
  mockApi({
    "GET /auth/me": () => ({ status: 401 }),
    "POST /auth/login": () => ({
      status: 401,
      body: { detail: "Неверное имя или пароль" },
    }),
  });
  const user = userEvent.setup();
  renderAt("/login");

  await user.type(await screen.findByLabelText("Имя пользователя"), "anna");
  await user.type(screen.getByLabelText("Пароль"), "wrong password");
  await user.click(screen.getByRole("button", { name: "Войти" }));

  expect(await screen.findByRole("alert")).toHaveTextContent("Неверное имя или пароль");
});

test("выход возвращает на страницу входа", async () => {
  let loggedIn = true;
  mockApi({
    "GET /auth/me": () =>
      loggedIn ? { status: 200, body: { username: "anna" } } : { status: 401 },
    "POST /auth/logout": () => {
      loggedIn = false;
      return { status: 204 };
    },
  });
  const user = userEvent.setup();
  renderAt("/");

  await user.click(await screen.findByRole("button", { name: "Выйти" }));

  expect(await screen.findByRole("button", { name: "Войти" })).toBeInTheDocument();
});

test("нет связи с сервером", async () => {
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => {
      throw new TypeError("network");
    }),
  );

  renderAt("/");

  expect(await screen.findByRole("alert")).toHaveTextContent("Нет связи с сервером");
});
