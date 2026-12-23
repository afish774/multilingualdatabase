export interface UserProfile {
  id: string;
  email: string;
  name: string;
  role: "member" | "guest";
}

export interface DatasetInfo {
  id: string;
  kind: "sqlite" | "json_db" | "mongodb";
  name: string;
  table_name: string;
  row_count: number;
  columns: string[];
  schema_text: string;
  values_text: string;
  database?: string;
  collections?: string[];
  masked_uri?: string;
  filename?: string;
}

export interface AskResponse {
  question: string;
  dataset_id: string;
  source_type: "sqlite" | "json_db" | "mongodb";
  table_name: string;
  interpretation: string;
  sql: string;
  sqlite_executed: string;
  mql_pipeline: Record<string, unknown>[];
  grounded_entities: string[];
  dialect: string;
  columns: string[];
  rows: (string | number | boolean | null)[][];
  message: string;
  error: string;
  blocked?: boolean;
  retried: boolean;
  provider: string;
  model: string;
  latency_ms: number;
  chat_id?: string;
  chat_title?: string;
}

export interface ChatSummary {
  id: string;
  title: string;
  dataset_id: string;
  dialect: string;
  created_at: number;
  updated_at: number;
  message_count: number;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  result?: AskResponse | null;
  created_at: number;
  pending?: boolean;
}

export interface HealthResponse {
  status: string;
  provider: string;
  model: string;
  retriever_backend: string;
  datasets_loaded: string[];
}

export interface MetricsResponse {
  total_queries: number;
  success_rate_pct: number;
  retry_rate_pct: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  feedback_positive: number;
  feedback_negative: number;
  by_source_type: Record<string, number>;
}

const TOKEN_KEY = "lexiconsql_auth_token";
const SID_KEY = "lexiconsql_session_id";
const API_BASE = ((import.meta as unknown as { env?: Record<string, string> }).env?.VITE_API_BASE_URL || "").replace(/\/+$/, "");

function apiUrl(path: string): string {
  return `${API_BASE}${path}`;
}

export function getStoredToken(): string | null {
  return localStorage.getItem(TOKEN_KEY);
}

export function setStoredToken(token: string | null): void {
  if (token) {
    localStorage.setItem(TOKEN_KEY, token);
  } else {
    localStorage.removeItem(TOKEN_KEY);
  }
}

export function getSessionId(): string {
  let sid = sessionStorage.getItem(SID_KEY);
  if (!sid) {
    sid = "sess_" + Math.random().toString(36).slice(2) + Date.now().toString(36);
    sessionStorage.setItem(SID_KEY, sid);
  }
  return sid;
}

function buildHeaders(extra?: Record<string, string>): Record<string, string> {
  const headers: Record<string, string> = {
    "X-Session-Id": getSessionId(),
    ...extra,
  };
  const token = getStoredToken();
  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }
  return headers;
}

async function handleJson<T>(res: Response): Promise<T> {
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = (data && (data.detail || data.error)) || `Request failed (${res.status})`;
    throw new Error(String(detail));
  }
  return data as T;
}

export async function authLogin(email: string, password: string): Promise<{ token: string; user: UserProfile }> {
  const res = await fetch(apiUrl("/auth/login"), {
    method: "POST",
    headers: buildHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ email, password }),
  });
  return handleJson(res);
}

export async function authRegister(
  name: string,
  email: string,
  password: string,
): Promise<{ token: string; user: UserProfile }> {
  const res = await fetch(apiUrl("/auth/register"), {
    method: "POST",
    headers: buildHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ name, email, password }),
  });
  return handleJson(res);
}

export async function authGuest(): Promise<{ token: string; user: UserProfile }> {
  const res = await fetch(apiUrl("/auth/guest"), {
    method: "POST",
    headers: buildHeaders({ "Content-Type": "application/json" }),
  });
  return handleJson(res);
}

export async function authMe(): Promise<{ user: UserProfile }> {
  const res = await fetch(apiUrl("/auth/me"), { headers: buildHeaders() });
  return handleJson(res);
}

export async function authLogout(): Promise<void> {
  await fetch(apiUrl("/auth/logout"), { method: "POST", headers: buildHeaders() }).catch(() => {});
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(apiUrl("/health"), { headers: buildHeaders() });
  return handleJson(res);
}

export async function fetchMetrics(): Promise<MetricsResponse> {
  const res = await fetch(apiUrl("/metrics"), { headers: buildHeaders() });
  return handleJson(res);
}

export async function fetchDatasets(): Promise<Record<string, DatasetInfo>> {
  const res = await fetch(apiUrl("/datasets"), { headers: buildHeaders() });
  return handleJson(res);
}

export async function uploadDatasetFile(file: File): Promise<{ status: string; dataset: DatasetInfo }> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(apiUrl("/upload_dataset"), {
    method: "POST",
    headers: buildHeaders(),
    body: form,
  });
  return handleJson(res);
}

export async function connectMongoDB(payload: {
  uri: string;
  database: string;
  name?: string | null;
}): Promise<{ status: string; dataset: DatasetInfo }> {
  const res = await fetch(apiUrl("/connect_mongo"), {
    method: "POST",
    headers: buildHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  return handleJson(res);
}

export async function askQuery(payload: {
  question: string;
  dataset_id: string;
  dialect: string;
  k?: number;
  chat_id?: string | null;
  save_chat?: boolean;
}): Promise<AskResponse> {
  const res = await fetch(apiUrl("/ask"), {
    method: "POST",
    headers: buildHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ k: 6, save_chat: true, ...payload }),
  });
  return handleJson(res);
}

export async function fetchChats(): Promise<{ chats: ChatSummary[] }> {
  const res = await fetch(apiUrl("/chats"), { headers: buildHeaders() });
  return handleJson(res);
}

export async function createChat(payload?: {
  title?: string;
  dataset_id?: string;
  dialect?: string;
}): Promise<{ chat: ChatSummary }> {
  const res = await fetch(apiUrl("/chats"), {
    method: "POST",
    headers: buildHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload || {}),
  });
  return handleJson(res);
}

export async function fetchChatDetail(
  chatId: string,
): Promise<{ chat: ChatSummary; messages: ChatMessage[] }> {
  const res = await fetch(apiUrl(`/chats/${encodeURIComponent(chatId)}`), { headers: buildHeaders() });
  return handleJson(res);
}

export async function renameChat(chatId: string, title: string): Promise<void> {
  const res = await fetch(apiUrl(`/chats/${encodeURIComponent(chatId)}`), {
    method: "PATCH",
    headers: buildHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ title }),
  });
  await handleJson(res);
}

export async function deleteChat(chatId: string): Promise<void> {
  const res = await fetch(apiUrl(`/chats/${encodeURIComponent(chatId)}`), {
    method: "DELETE",
    headers: buildHeaders(),
  });
  await handleJson(res);
}

export async function submitFeedback(payload: {
  dataset_id: string;
  question: string;
  sql: string;
  rating: 1 | -1;
  comment?: string;
}): Promise<void> {
  const res = await fetch(apiUrl("/feedback"), {
    method: "POST",
    headers: buildHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  await handleJson(res);
}
