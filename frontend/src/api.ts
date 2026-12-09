import type {
  GenerateRequest,
  GenerateResponse,
  InterpolateRequest,
  InterpolateResponse,
  ModelInfo,
} from "./types";

const BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "";

export class ApiError extends Error {
  constructor(
    public readonly status: number,
    message: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

/** Turn a FastAPI error body ({detail: string | [{msg}]}) into one readable line. */
export function errorDetail(body: unknown, fallback: string): string {
  if (body && typeof body === "object" && "detail" in body) {
    const detail = (body as { detail: unknown }).detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      const msgs = detail
        .map((d) => (d && typeof d === "object" && "msg" in d ? String(d.msg) : null))
        .filter(Boolean);
      if (msgs.length) return msgs.join("; ");
    }
  }
  return fallback;
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${BASE}${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...init.headers },
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiError(0, "Cannot reach the API. Is the backend running?");
  }
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new ApiError(res.status, errorDetail(body, `Request failed (${res.status})`));
  }
  return (await res.json()) as T;
}

export const api = {
  model: (signal?: AbortSignal) => request<ModelInfo>("/api/v1/model", { signal }),
  generate: (body: GenerateRequest, signal?: AbortSignal) =>
    request<GenerateResponse>("/api/v1/generate", {
      method: "POST",
      body: JSON.stringify(body),
      signal,
    }),
  interpolate: (body: InterpolateRequest, signal?: AbortSignal) =>
    request<InterpolateResponse>("/api/v1/interpolate", {
      method: "POST",
      body: JSON.stringify(body),
      signal,
    }),
};

export function isAbort(err: unknown): boolean {
  return err instanceof DOMException && err.name === "AbortError";
}
