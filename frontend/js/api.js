// Thin fetch wrapper. The session token lives in sessionStorage (cleared when the tab closes).
const BASE = (window.CHURNSCOPE && window.CHURNSCOPE.apiBase) || "";
const KEY = "cs_token";

export const session = {
  get token() { return sessionStorage.getItem(KEY); },
  set token(v) { if (v) sessionStorage.setItem(KEY, v); else sessionStorage.removeItem(KEY); },
};

export class ApiError extends Error {
  constructor(status, code, message, fields = null, retryAfter = null) {
    super(message);
    Object.assign(this, { status, code, fields, retryAfter });
  }
}

export async function api(path, { method = "GET", json, form, auth = true } = {}) {
  const headers = {};
  if (auth && session.token) headers.Authorization = `Bearer ${session.token}`;
  let body;
  if (json !== undefined) { headers["Content-Type"] = "application/json"; body = JSON.stringify(json); }
  else if (form) body = form;
  let res;
  try {
    res = await fetch(BASE + path, { method, headers, body });
  } catch {
    throw new ApiError(0, "network", "Can't reach the server. Please check that the backend is running.");
  }
  let data = null;
  try { data = await res.json(); } catch { /* empty or non-JSON body */ }
  if (!res.ok) {
    const e = (data && data.error) || {};
    if (res.status === 401 && auth && session.token) {
      session.token = null;
      window.dispatchEvent(new Event("cs:logout"));
    }
    throw new ApiError(res.status, e.code || "error", e.message || `Request failed (${res.status})`,
      e.fields || null, res.headers.get("Retry-After"));
  }
  return data;
}
