import { act, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { captureInstallPrompt, detectPlatform, resetInstallState, shouldOfferInstall } from "./install";
import { mockApi, renderAt, signedIn } from "./test-utils";

const routes = { ...signedIn, "GET /jobs": () => ({ status: 200, body: [] }) };

function setUserAgent(value: string) {
  vi.spyOn(window.navigator, "userAgent", "get").mockReturnValue(value);
}

beforeAll(() => {
  captureInstallPrompt();
});

beforeEach(() => {
  resetInstallState();
  window.localStorage.clear();
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

test.each([
  ["Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X)", 5, "ios"],
  ["Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)", 5, "ios"],
  ["Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)", 0, "desktop"],
  ["Mozilla/5.0 (Linux; Android 15; Pixel 9)", 5, "android"],
  ["Mozilla/5.0 (Windows NT 10.0; Win64; x64)", 0, "desktop"],
] as const)("платформа %s", (agent, touch, expected) => {
  expect(detectPlatform(agent, touch)).toBe(expected);
});

test("установку предлагаем один раз и не в установленном приложении", () => {
  expect(shouldOfferInstall()).toBe(true);
  expect(shouldOfferInstall()).toBe(false);
  window.localStorage.clear();
  vi.stubGlobal("matchMedia", (query: string) => ({ matches: query === "(display-mode: standalone)" }));
  expect(shouldOfferInstall()).toBe(false);
});

test("кнопка установки появляется по событию браузера", async () => {
  mockApi(routes);
  const user = userEvent.setup();
  renderAt("/install");
  expect(await screen.findByText(/Компьютер/)).toBeInTheDocument();

  const prompt = vi.fn(async () => undefined);
  const event = Object.assign(new Event("beforeinstallprompt", { cancelable: true }), {
    prompt,
    userChoice: Promise.resolve({ outcome: "accepted" as const }),
  });
  act(() => {
    window.dispatchEvent(event);
  });
  expect(event.defaultPrevented).toBe(true);

  await user.click(await screen.findByRole("button", { name: "Установить приложение" }));

  expect(prompt).toHaveBeenCalledOnce();
  expect(await screen.findByText(/уже установлено/)).toBeInTheDocument();
});

test("инструкция для iPhone", async () => {
  setUserAgent("Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X)");
  mockApi(routes);

  renderAt("/install");

  expect(await screen.findByText(/На экран Домой/)).toBeInTheDocument();
});

test("после первого входа открывается страница установки", async () => {
  let loggedIn = false;
  mockApi({
    ...routes,
    "GET /auth/me": () => (loggedIn ? { status: 200, body: { username: "anna" } } : { status: 401 }),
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

  expect(await screen.findByRole("heading", { name: "Установить приложение" })).toBeInTheDocument();
  expect(screen.getByRole("link", { name: "Установить" })).toBeInTheDocument();
});
