import { apiFetch, getApiUrl, withKey } from "@/lib/api";
import type { RunContext } from "@/lib/models";

/** Test bench: recorded test runs that can be shown as proof (see testbench.py). */

export const RUN_TIMEOUT_MS = 30 * 60 * 1000;

export type Expected = "alert" | "none" | "explore";
export type Status = "detected" | "missed" | "false_alarm" | "quiet" | "observed";
export type Interval = { start: number; end: number };

export type TestEvent = {
  start_sec: number;
  end_sec: number;
  peak_score: number;
  trigger: string;
  clip: string | null;
  clip_available?: boolean;
};

export type Sample = {
  time_sec: number;
  raw_score: number;
  smoothed_avg: number;
  triggered: boolean;
  trigger_reason: string;
  scene_method?: string | null;
  subject_area_frac?: number | null;
  suitable_for_model: boolean;
  global_motion: boolean;
};

export type Verdict = {
  status: Status;
  passed: boolean | null;
  note: string;
  n_events: number;
  hit_events: number[];
  extra_events: number[];
  covered_intervals: number | null;
  first_alert_delay_sec: number | null;
};

export type RunSettings = {
  target_fps: number;
  spike_threshold: number;
  alert_threshold: number;
  history_len: number;
  pad_seconds: number;
  merge_gap_seconds: number;
  suitable_fraction: number;
  overrides: string[];
};

export type TestRun = {
  run_id: string;
  created_ts: number;
  created_at: string;
  processing_sec: number;
  tester: string;
  model: { id: string; label: string; version: string; name?: string; sha256_12?: string; file?: string };
  settings: RunSettings;
  app: { commit: string | null; branch: string | null; dirty: boolean | null };
  device: string;
  native_fps: number | null;
  events: TestEvent[];
  stats: {
    n_windows: number;
    peak_raw: number | null;
    mean_raw: number | null;
    frac_over_alert: number | null;
    frac_over_spike: number | null;
    frac_suitable: number | null;
    n_global_motion: number;
  };
  per_sample_log: Sample[];
  observations: string;
  verdict: Verdict;
  /** The exact frames the model saw (runs made before this was recorded have none). */
  model_view?: { id: string; count: number; available: boolean };
};

export type TestRecord = {
  schema: number;
  test_id: string;
  created_at: string;
  created_ts: number;
  updated_at?: string;
  title: string;
  category: string;
  expected: Expected;
  ground_truth: Interval[];
  description: string;
  tester: string;
  source_url: string;
  source_credit: string;
  video: {
    original_name: string;
    stored_name: string;
    source_kind: "upload" | "youtube" | "server";
    bytes: number;
    sha256: string;
    width: number | null;
    height: number | null;
    fps: number | null;
    frames: number | null;
    duration_sec: number | null;
    available: boolean;
  };
  runs: TestRun[];
};

export type RunSummary = {
  run_id: string;
  model_id: string;
  model_label: string;
  created_at: string;
  status: Status;
  passed: boolean | null;
  n_events: number;
  peak_raw: number | null;
};

export type TestSummary = {
  test_id: string;
  title: string;
  category: string;
  expected: Expected;
  tester: string;
  created_at: string;
  created_ts: number;
  duration_sec: number | null;
  n_runs: number;
  runs: RunSummary[];
  latest: { status: Status; passed: boolean | null; model_label: string } | null;
};

export type ModelTotals = {
  model_id: string;
  model_label: string;
  tests: number;
  passed: number;
  failed: number;
  observed: number;
  detected: number;
  missed: number;
  false_alarm: number;
  quiet: number;
};

export type TestsResponse = {
  tests: TestSummary[];
  by_model: ModelTotals[];
  categories: Record<string, string>;
  expected: Record<Expected, string>;
};

export type MetaFields = {
  title: string;
  category: string;
  expected: Expected;
  ground_truth: Interval[];
  description: string;
  tester: string;
  source_url: string;
  source_credit: string;
};

export type RunOptions = {
  model?: string;
  spike_threshold?: number;
  alert_threshold?: number;
  history_len?: number;
};

export type VideoSource = { file: File } | { youtubeUrl: string } | { serverVideo: string };

/** Same keys as testbench.CATEGORIES / EXPECTED on the backend (which validates them). */
export const CATEGORIES: Record<string, string> = {
  real_fight: "Real fight",
  staged_fight: "Staged fight",
  crowd: "Crowd, normal",
  close_contact: "Close contact, normal (hugs, play)",
  normal: "Normal activity",
  animals: "Animals",
  accident: "Accident / fall",
  other: "Other",
};

export const EXPECTED: Record<Expected, string> = {
  alert: "Should alert",
  none: "Should stay quiet",
  explore: "Exploratory (no expectation)",
};

export const STATUS_TEXT: Record<Status, string> = {
  detected: "Detected",
  missed: "Missed",
  false_alarm: "False alarm",
  quiet: "Correctly quiet",
  observed: "Observed",
};

const cid = encodeURIComponent;

function appendRunOptions(body: FormData, o: RunOptions): void {
  if (o.model) body.append("model", o.model);
  if (o.spike_threshold != null) body.append("spike_threshold", String(o.spike_threshold));
  if (o.alert_threshold != null) body.append("alert_threshold", String(o.alert_threshold));
  if (o.history_len != null) body.append("history_len", String(o.history_len));
}

export async function fetchTests(signal?: AbortSignal): Promise<TestsResponse> {
  return (await apiFetch("/tests", { signal, timeoutMs: 15000 })).json();
}

export async function fetchTest(id: string, signal?: AbortSignal): Promise<TestRecord> {
  return (await apiFetch(`/tests/${cid(id)}`, { signal, timeoutMs: 30000 })).json();
}

export async function fetchSourceVideos(signal?: AbortSignal): Promise<{ name: string; bytes: number; mtime: number }[]> {
  return (await (await apiFetch("/tests/source-videos", { signal, timeoutMs: 15000 })).json()).videos;
}

export async function createTest(
  meta: MetaFields,
  source: VideoSource,
  options: RunOptions,
  signal?: AbortSignal
): Promise<TestRecord> {
  const body = new FormData();
  for (const [k, v] of Object.entries(meta)) {
    body.append(k, k === "ground_truth" ? JSON.stringify(v) : String(v ?? ""));
  }
  if ("file" in source) body.append("video_file", source.file);
  else if ("youtubeUrl" in source) body.append("youtube_url", source.youtubeUrl);
  else body.append("server_video", source.serverVideo);
  appendRunOptions(body, options);
  return (await apiFetch("/tests", { method: "POST", body, signal, timeoutMs: RUN_TIMEOUT_MS })).json();
}

export async function rerunTest(id: string, options: RunOptions & { tester?: string }, signal?: AbortSignal): Promise<TestRecord> {
  const body = new FormData();
  appendRunOptions(body, options);
  if (options.tester) body.append("tester", options.tester);
  return (await apiFetch(`/tests/${cid(id)}/runs`, { method: "POST", body, signal, timeoutMs: RUN_TIMEOUT_MS })).json();
}

export async function updateTest(id: string, fields: Partial<MetaFields>): Promise<TestRecord> {
  return (
    await apiFetch(`/tests/${cid(id)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(fields),
      timeoutMs: 15000,
    })
  ).json();
}

export async function saveObservations(id: string, runId: string, observations: string): Promise<TestRecord> {
  return (
    await apiFetch(`/tests/${cid(id)}/runs/${cid(runId)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ observations }),
      timeoutMs: 15000,
    })
  ).json();
}

export async function deleteRun(id: string, runId: string): Promise<TestRecord> {
  return (await apiFetch(`/tests/${cid(id)}/runs/${cid(runId)}`, { method: "DELETE", timeoutMs: 15000 })).json();
}

export async function deleteTest(id: string): Promise<void> {
  await apiFetch(`/tests/${cid(id)}`, { method: "DELETE", timeoutMs: 15000 });
}

export function testVideoUrl(id: string): string {
  return withKey(`${getApiUrl()}/tests/${cid(id)}/video`);
}

export function testClipUrl(id: string, runId: string, clip: string): string {
  return withKey(`${getApiUrl()}/tests/${cid(id)}/runs/${cid(runId)}/clips/${cid(clip)}`);
}

// ------------------------------------------------------------------ formatting
export function fmtTime(sec: number | null | undefined): string {
  if (sec == null || !Number.isFinite(sec)) return "—";
  const m = Math.floor(sec / 60);
  const s = sec - m * 60;
  return `${m}:${s.toFixed(1).padStart(4, "0")}`;
}

export function fmtBytes(n: number): string {
  if (n >= 1024 ** 3) return `${(n / 1024 ** 3).toFixed(2)} GB`;
  if (n >= 1024 ** 2) return `${(n / 1024 ** 2).toFixed(1)} MB`;
  return `${Math.max(1, Math.round(n / 1024))} KB`;
}

export function fmtDate(iso: string): string {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

/** "12-20, 31.5-40" <-> intervals.  Accepts "-", "–" or "to"; seconds or m:ss. */
export function parseIntervalText(text: string): Interval[] {
  const toSec = (s: string) => {
    const t = s.trim();
    if (!t) return NaN;
    if (t.includes(":")) {
      const [m, sec] = t.split(":");
      return Number(m) * 60 + Number(sec);
    }
    return Number(t);
  };
  return text
    .split(/[,;\n]+/)
    .map((p) => p.trim())
    .filter(Boolean)
    .map((p) => {
      const parts = p.split(/\s*(?:-|–|to)\s*/i);
      if (parts.length !== 2) throw new Error(`"${p}" should look like 12-20 or 1:05-1:30.`);
      const [start, end] = parts.map(toSec);
      if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end <= start) {
        throw new Error(`"${p}" is not a valid range (start before end, in seconds or m:ss).`);
      }
      return { start, end };
    });
}

export function intervalText(list: Interval[]): string {
  return list.map((i) => `${fmtTime(i.start)}-${fmtTime(i.end)}`).join(", ");
}

// ------------------------------------------------------------------ what the model saw
/** API path of a test run's recorded frames (also the crop explainer's `base`). */
export function testViewBase(id: string, runId: string): string {
  return `/tests/${cid(id)}/runs/${cid(runId)}/model-view`;
}

export function testWindowUrl(id: string, runId: string, index: number): string {
  return withKey(`${getApiUrl()}${testViewBase(id, runId)}/${index}.png`);
}

export function testExplainPath(id: string, runId: string, index: number): string {
  return `${testViewBase(id, runId)}/${index}/explain`;
}

export async function fetchTestRunContext(id: string, runId: string, signal?: AbortSignal): Promise<RunContext | null> {
  try {
    return (await apiFetch(`${testViewBase(id, runId)}/context.json`, { signal, timeoutMs: 15000 })).json();
  } catch {
    return null;
  }
}

/** Index of the last window that had finished by time t (what the system knew then), or -1. */
export function windowAt(samples: Sample[], t: number): number {
  let lo = 0;
  let hi = samples.length - 1;
  let found = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (samples[mid].time_sec <= t + 0.04) {
      found = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return found;
}
