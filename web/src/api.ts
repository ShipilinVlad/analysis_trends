export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

type Detail = string | { msg?: string }[] | undefined;

function describe(detail: Detail, status: number): string {
  if (typeof detail === "string") {
    return detail;
  }
  if (Array.isArray(detail) && detail.length > 0) {
    return detail.map((item) => item.msg ?? "").join("; ");
  }
  return `Ошибка сервера (${status})`;
}

export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  if (init.body !== undefined && !headers.has("content-type")) {
    headers.set("content-type", "application/json");
  }
  let response: Response;
  try {
    response = await fetch(`/api${path}`, {
      ...init,
      headers,
      credentials: "same-origin",
    });
  } catch {
    throw new ApiError(0, "Нет связи с сервером");
  }
  if (response.status === 204) {
    return undefined as T;
  }
  const body = await response.json().catch(() => undefined);
  if (!response.ok) {
    throw new ApiError(response.status, describe(body?.detail, response.status));
  }
  return body as T;
}

export const postJson = <T>(path: string, payload: unknown) =>
  api<T>(path, { method: "POST", body: JSON.stringify(payload) });
