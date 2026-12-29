import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render } from "@testing-library/react";
import { MemoryRouter } from "react-router";

import { AppRoutes } from "./App";

export type Reply = { status: number; body?: unknown };
export type Handler = (init: RequestInit | undefined, url: URL) => Reply;
export type Call = { method: string; path: string; url: URL; body: unknown };

export function mockApi(routes: Record<string, Handler>) {
  const calls: Call[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: string, init?: RequestInit) => {
      const url = new URL(input, "http://localhost");
      const path = url.pathname.replace(/^\/api/, "");
      const method = init?.method ?? "GET";
      calls.push({ method, path, url, body: init?.body ? JSON.parse(String(init.body)) : undefined });
      const handler = routes[`${method} ${path}`];
      const { status, body } = handler ? handler(init, url) : { status: 404, body: { detail: `нет ${path}` } };
      return new Response(status === 204 ? null : JSON.stringify(body ?? {}), {
        status,
        headers: { "content-type": "application/json" },
      });
    }),
  );
  return calls;
}

export function renderAt(path: string) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[path]}>
        <AppRoutes />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

export const signedIn = { "GET /auth/me": () => ({ status: 200, body: { username: "anna" } }) };
