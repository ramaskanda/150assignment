import type {
  ChatHistory,
  ChatSession,
  MemberSummary,
  SendResult,
  Today,
} from "./types";

const BASE_URL = (import.meta.env.VITE_API_URL ?? "http://localhost:8000").replace(/\/$/, "");
const API_KEY = import.meta.env.VITE_API_KEY;

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

/** Thrown when the request never got a response (offline, DNS, CORS, timeout). */
export class NetworkError extends Error {}

interface RequestOptions {
  memberId?: string;
  method?: "GET" | "POST" | "DELETE";
  body?: unknown;
  query?: Record<string, string | undefined>;
  timeoutMs?: number;
}

async function request<T>(path: string, opts: RequestOptions = {}): Promise<T> {
  const url = new URL(`${BASE_URL}/api/v1${path}`);
  for (const [k, v] of Object.entries(opts.query ?? {})) {
    if (v) url.searchParams.set(k, v);
  }
  const headers: Record<string, string> = {};
  if (API_KEY) headers["X-API-Key"] = API_KEY;
  if (opts.memberId) headers["X-Member-Id"] = opts.memberId;
  if (opts.body !== undefined) headers["Content-Type"] = "application/json";

  let res: Response;
  try {
    res = await fetch(url, {
      method: opts.method ?? "GET",
      headers,
      body: opts.body !== undefined ? JSON.stringify(opts.body) : undefined,
      signal: AbortSignal.timeout(opts.timeoutMs ?? 60_000),
    });
  } catch (err) {
    throw new NetworkError(err instanceof Error ? err.message : "Network error");
  }
  if (res.status === 204) return undefined as T;
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = typeof data?.detail === "string" ? data.detail : res.statusText;
    throw new ApiError(res.status, detail);
  }
  return data as T;
}

export const api = {
  members: () => request<MemberSummary[]>("/members"),

  today: (memberId: string, asOf: string) =>
    request<Today>("/me/today", { memberId, query: { as_of: asOf } }),

  listSessions: (memberId: string) => request<ChatSession[]>("/chat/sessions", { memberId }),

  createSession: (memberId: string) =>
    request<ChatSession>("/chat/sessions", { memberId, method: "POST" }),

  history: (memberId: string, sessionId: string) =>
    request<ChatHistory>(`/chat/sessions/${sessionId}`, { memberId }),

  deleteSession: (memberId: string, sessionId: string) =>
    request<void>(`/chat/sessions/${sessionId}`, { memberId, method: "DELETE" }),

  sendQuery: (
    memberId: string,
    sessionId: string,
    body: { client_query_id: string; text: string; as_of: string },
  ) =>
    request<SendResult>(`/chat/sessions/${sessionId}/queries`, {
      memberId,
      method: "POST",
      body,
    }),
};
