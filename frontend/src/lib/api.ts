// Talks to the SafeSpace engine. In the desktop app the shell hands out the
// address and session key; in a browser they come from .env.local.

type TauriBridge = {
  core: { invoke: <T>(cmd: string) => Promise<T> };
  event: { listen: <T>(name: string, cb: (e: { payload: T }) => void) => Promise<() => void> };
};

export type EngineState = "starting" | "ready" | "restarting" | "failed" | "stopped";
export type EngineInfo = { state: EngineState; url: string; key: string; message: string | null };

const bridge = () => (window as unknown as { __TAURI__?: TauriBridge }).__TAURI__;

let base = (process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000").replace(/\/$/, "");
let key = process.env.NEXT_PUBLIC_SAFESPACE_KEY || "";

/** Calls back with the engine's state now and whenever it changes. */
export function watchEngine(cb: (info: EngineInfo) => void): () => void {
  const tauri = bridge();
  if (!tauri) {
    cb({ state: "ready", url: base, key, message: null });
    return () => {};
  }
  let off: (() => void) | undefined;
  let stopped = false;
  const apply = (i: EngineInfo) => {
    if (stopped) return;
    if (i.url) base = i.url.replace(/\/$/, ""); // the port changes after a restart
    key = i.key;
    cb(i);
  };
  tauri.core.invoke<EngineInfo>("engine_info").then(apply);
  tauri.event.listen<EngineInfo>("engine-status", (e) => apply(e.payload)).then((un) => {
    if (stopped) un();
    else off = un;
  });
  return () => {
    stopped = true;
    off?.();
  };
}

export const canRestartEngine = () => typeof window !== "undefined" && !!bridge();
export const restartEngine = () => bridge()?.core.invoke<void>("restart_engine");

export class ApiError extends Error {
  constructor(message: string, public status: number) {
    super(message);
  }
}

async function call<T>(path: string, opts: { method?: string; body?: unknown; timeoutMs?: number } = {}): Promise<T> {
  const headers: Record<string, string> = {};
  if (key) headers["X-SafeSpace-Key"] = key;
  if (opts.body !== undefined) headers["Content-Type"] = "application/json";
  const res = await fetch(base + path, {
    method: opts.method ?? "GET",
    headers,
    body: opts.body === undefined ? undefined : JSON.stringify(opts.body),
    cache: "no-store",
    signal: AbortSignal.timeout(opts.timeoutMs ?? 5000),
  });
  const data = await res.json().catch(() => null);
  if (!res.ok) {
    throw new ApiError(typeof data?.detail === "string" ? data.detail : `Request failed (${res.status})`, res.status);
  }
  return data as T;
}

/** Media tags cannot send headers, so the key goes in the address. */
function media(path: string): string {
  return key ? `${base}${path}?key=${encodeURIComponent(key)}` : base + path;
}

const enc = encodeURIComponent;

export type Camera = {
  camera_id: string;
  label: string;
  camera_active: boolean;
  camera_receiving: boolean;
  degraded: boolean;
  frozen: boolean;
  offline_since: string | null;
  incident_active: boolean;
  /** Share of recent video that detection really looked at. */
  coverage_pct: number | null;
  incident_clip: string | null;
  source: "webcam" | "phone" | "none";
  last_source: "webcam" | "phone" | null;
  device_index: number;
  ip: string;
  port: number;
  path: string;
};

export type Verdict = "confirmed" | "false_alarm";

export type Incident = {
  clip: string;
  camera_id?: string;
  camera_label: string;
  timestamp: string;
  duration_sec?: number | null;
  status: "recording" | "processing" | "ready" | "failed";
  clip_available: boolean;
  review: { verdict: Verdict; at: string | null } | null;
};

export type ActivityEntry = {
  id: number;
  timestamp: string;
  event: string;
  camera?: string;
  camera_id?: string;
  clip?: string;
  previous?: string;
  verdict?: Verdict | "cleared";
  cameras?: number;
};

export type Storage = { clips: number; used_mb: number; max_mb: number; max_days: number };

export const frameUrl = (id: string) => media(`/cameras/${enc(id)}/frame.jpg`);
export const clipUrl = (clip: string) => media(`/evidence/${enc(clip)}`);
export const posterUrl = (clip: string) => media(`/evidence/${enc(clip)}/poster.jpg`);

export const getHealth = () => call<{ watcher_last_cycle_age_ms: number | null }>("/");
export const getCameras = () => call<{ cameras: Camera[] }>("/cameras").then((r) => r.cameras);
export const getIncidents = () =>
  call<{ recent: Incident[] }>("/alerts?limit=500").then((r) => r.recent.filter((i) => i.clip));
export const getActivity = (before?: number) =>
  call<{ recent: ActivityEntry[] }>(`/activity?limit=100${before ? `&before=${before}` : ""}`).then((r) => r.recent);
export const getStorage = () => call<Storage>("/storage");

export const reviewIncident = (clip: string, verdict: Verdict | null) =>
  call(`/alerts/${enc(clip)}/review`, { method: "POST", body: { verdict }, timeoutMs: 20000 });

// Opening a camera can take a while: the engine probes it and waits for video.
const SLOW = 60000;
export const createCamera = (id: string, label: string) =>
  call("/cameras", { method: "POST", body: { camera_id: id, label } });
export const connectWebcam = (id: string, device_index: number) =>
  call(`/cameras/${enc(id)}/connect-webcam`, { method: "POST", body: { device_index }, timeoutMs: SLOW });
export const connectNetwork = (id: string, a: { ip: string; port: number; path: string }) =>
  call(`/cameras/${enc(id)}/connect`, { method: "POST", body: a, timeoutMs: SLOW });
export const reconnectCamera = (id: string) =>
  call(`/cameras/${enc(id)}/reconnect`, { method: "POST", timeoutMs: SLOW });
export const disconnectCamera = (id: string) => call(`/cameras/${enc(id)}/disconnect`, { method: "POST", timeoutMs: 15000 });
export const renameCamera = (id: string, label: string) =>
  call(`/cameras/${enc(id)}`, { method: "PATCH", body: { label } });
export const removeCamera = (id: string) => call(`/cameras/${enc(id)}`, { method: "DELETE", timeoutMs: 15000 });
