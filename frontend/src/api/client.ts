import { getSession, setSession } from "./session";

const BASE_URL = (import.meta.env.VITE_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
  ) {
    super(message);
  }
}

interface RequestOptions {
  method?: "GET" | "POST" | "PATCH";
  body?: unknown;
  signal?: AbortSignal;
}

async function send(path: string, { method = "GET", body, signal }: RequestOptions, token?: string) {
  try {
    return await fetch(BASE_URL + path, {
      method,
      signal,
      headers: {
        ...(body === undefined ? {} : { "Content-Type": "application/json" }),
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch (cause) {
    if (signal?.aborted) throw cause;
    throw new ApiError(0, "NETWORK", "Can't reach Twiggy. Check your connection and try again.");
  }
}

/** Errors arrive as {code, message}, {detail: string}, or FastAPI's {detail: [{loc, msg}]}. */
async function toApiError(response: Response) {
  const body = await response.json().catch(() => null);
  const detail = body?.detail;
  const message =
    body?.message ??
    (Array.isArray(detail)
      ? detail.map((d: { loc: unknown[]; msg: string }) => `${d.loc.at(-1)}: ${d.msg}`).join(". ")
      : detail) ??
    "Twiggy couldn't complete that. Try again in a moment.";
  return new ApiError(response.status, body?.code ?? "HTTP_ERROR", message);
}

let refreshing: Promise<string | null> | null = null;

/** Refresh tokens are single-use, so concurrent 401s must share one refresh call. */
function refreshAccessToken(refreshToken: string) {
  refreshing ??= (async () => {
    const response = await send("/api/auth/refresh", {
      method: "POST",
      body: { refresh_token: refreshToken },
    });
    if (response.status === 401) return null;
    if (!response.ok) throw await toApiError(response);
    const next = await response.json();
    setSession({ token: next.token, refreshToken: next.refresh_token });
    return next.token as string;
  })().finally(() => {
    refreshing = null;
  });
  return refreshing;
}

export async function apiFetch(path: string, options: RequestOptions = {}): Promise<Response> {
  const session = getSession();
  let response = await send(path, options, session?.token);

  if (response.status === 401 && session) {
    const latest = getSession();
    const token =
      latest && latest.token !== session.token
        ? latest.token
        : session.refreshToken && (await refreshAccessToken(session.refreshToken));
    if (token) response = await send(path, options, token);
    if (response.status === 401) setSession(null);
  }
  if (!response.ok) throw await toApiError(response);
  return response;
}

export async function api<T>(path: string, options?: RequestOptions): Promise<T> {
  return (await apiFetch(path, options)).json();
}
