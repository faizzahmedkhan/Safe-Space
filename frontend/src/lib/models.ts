import { apiFetch, getApiUrl, withKey } from "@/lib/api";

export type ModelChoice = {
  id: string;
  label: string;
  available: boolean;
  version?: string;
  alert_threshold?: number;
  spike_threshold?: number;
  history_len?: number;
  suitable_fraction?: number;
  file?: string;
};

export type ModelsResponse = {
  active: string;
  models: ModelChoice[];
};

/** Points at the frames of one offline analysis. */
export type ModelViewRun = { run_id: string; count: number };

/** One window (16 frames) shown to the model. */
export type ViewWindow = {
  key: string;
  url: string;
  title: string;
  rawPct: number;
  smoothedPct: number | null;
  threshold: number;
  tags: string[];
  /** POST path that runs Grad-CAM etc. on this window. */
  explainPath?: string;
  /** How each frame's crop was chosen (recorded videos only). */
  crop?: WindowCrop;
};

export type LiveWindow = {
  seq: number;
  time: string;
  raw_pct: number;
  smoothed_pct: number | null;
  suitable: boolean;
  global_motion: boolean;
  degraded: boolean;
  warmup: boolean;
  model_id: string;
};

export type LiveViewResponse = {
  stream_id: string;
  latest_seq: number;
  windows: LiveWindow[];
};

export async function fetchModels(signal?: AbortSignal): Promise<ModelsResponse> {
  return (await apiFetch("/models", { signal, timeoutMs: 4000 })).json();
}

export async function selectModel(id: string): Promise<ModelsResponse> {
  return (
    await apiFetch("/models/active", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id }),
      timeoutMs: 15000,
    })
  ).json();
}

export async function fetchLiveView(
  cameraId: string,
  after: number,
  signal?: AbortSignal
): Promise<LiveViewResponse> {
  const path = `/cameras/${encodeURIComponent(cameraId)}/model-view?after=${after}`;
  return (await apiFetch(path, { signal, timeoutMs: 4000 })).json();
}

export function liveWindowUrl(cameraId: string, streamId: string, seq: number): string {
  return withKey(
    `${getApiUrl()}/cameras/${encodeURIComponent(cameraId)}/model-view/${streamId}/${seq}.png`
  );
}

export function runWindowUrl(runId: string, index: number): string {
  return withKey(`${getApiUrl()}/model-view/${encodeURIComponent(runId)}/${index}.png`);
}

export function windowTags(w: {
  suitable?: boolean;
  global_motion?: boolean;
  degraded?: boolean;
  warmup?: boolean;
}): string[] {
  const tags: string[] = [];
  if (w.warmup) tags.push("Warm-up: ignored");
  if (w.suitable === false) tags.push("Poor framing: cannot start an alert");
  if (w.global_motion) tags.push("Camera motion: cannot start an alert");
  if (w.degraded) tags.push("Low frame rate: cannot start an alert");
  return tags;
}

// ---------------------------------------------------------------- dissecting a window

/** Box as fractions of the full frame: [x, y, width, height]. */
export type RelBox = [number, number, number, number];

/** How frame_prep chose the crop for one source frame (offline runs only). */
export type CropNote = {
  frame: number;
  t: number;
  method: "motion_crop" | "center_crop" | "person_crop" | "full_frame";
  crop: RelBox;
  chosen: RelBox | null;
  blobs: { box: RelBox; area_frac: number; big_enough: boolean }[];
  first_frame: boolean;
  subject_area_frac: number;
  motion_area_frac: number;
  suitable: boolean;
  global_motion: boolean;
  has_mask: boolean;
};

export type RunContext = {
  model_id: string | null;
  /** Source frame numbers per window, oldest first (null if not recorded). */
  windows: (number[] | null)[];
  frames: Record<string, CropNote>;
};

/** Everything the crop explainer needs for one window.  `base` is the API path
 *  holding the run's frames (default: an offline run under /model-view). */
export type WindowCrop = { runId: string; notes: CropNote[]; base?: string };

export type GradCamLayer = {
  grid: string;
  for_url: string;
  against_url: string;
  for_per_frame: number[];
  against_per_frame: number[];
};

export type Explanation = {
  score: number;
  model_id: string;
  model_label: string;
  gradcam: Record<"layer3" | "layer4", GradCamLayer>;
  importance: { frame: number; score: number; drop: number }[];
  probes: { id: string; label: string; description: string; score: number; change: number }[];
  elapsed_s: number;
};

export async function fetchRunContext(runId: string, signal?: AbortSignal): Promise<RunContext | null> {
  try {
    const res = await apiFetch(`/model-view/${encodeURIComponent(runId)}/context.json`, { signal, timeoutMs: 15000 });
    return res.json();
  } catch {
    return null; // older runs have no crop details
  }
}

export function runFrameUrl(runId: string, frame: number, kind: "frames" | "masks", base?: string): string {
  const ext = kind === "frames" ? "jpg" : "png";
  const root = base ?? `/model-view/${encodeURIComponent(runId)}`;
  return withKey(`${getApiUrl()}${root}/${kind}/${frame}.${ext}`);
}

export function runExplainPath(runId: string, index: number): string {
  return `/model-view/${encodeURIComponent(runId)}/${index}/explain`;
}

export function liveExplainPath(cameraId: string, streamId: string, seq: number): string {
  return `/cameras/${encodeURIComponent(cameraId)}/model-view/${streamId}/${seq}/explain`;
}

export async function fetchExplanation(path: string): Promise<Explanation> {
  return (await apiFetch(path, { method: "POST", timeoutMs: 120000 })).json();
}

/** Crop notes of window `index`, or undefined if the run has none. */
export function windowCrop(
  ctx: RunContext | null,
  runId: string,
  index: number,
  base?: string
): WindowCrop | undefined {
  const ids = ctx?.windows[index];
  if (!ids) return undefined;
  const notes = ids.map((n) => ctx.frames[String(n)]).filter(Boolean);
  return notes.length === ids.length ? { runId, notes, base } : undefined;
}

/** True when the crop moved to a clearly different place between two frames. */
export function cropJumped(a: CropNote, b: CropNote): boolean {
  if (a.method !== b.method) return true;
  const ca = [a.crop[0] + a.crop[2] / 2, a.crop[1] + a.crop[3] / 2];
  const cb = [b.crop[0] + b.crop[2] / 2, b.crop[1] + b.crop[3] / 2];
  const dist = Math.hypot(ca[0] - cb[0], ca[1] - cb[1]);
  return dist > 0.5 * Math.max(a.crop[2], b.crop[2]);
}

export function countCropJumps(notes: CropNote[]): number {
  let n = 0;
  for (let i = 1; i < notes.length; i++) if (cropJumped(notes[i - 1], notes[i])) n++;
  return n;
}

// ---------------------------------------------------------------- evaluation

export type EvalRow = [set: string, clipId: string, label: 0 | 1, bin: string, source: string, p: number];

export type EvaluationData = {
  model_id: string;
  model_label: string;
  training_run: string;
  alert_threshold: number;
  rows: EvalRow[];
  sets: { id: string; label: string }[];
  bins: Record<string, string>;
  thumbnails: boolean;
};

export async function fetchEvaluation(model: string, signal?: AbortSignal): Promise<EvaluationData> {
  return (await apiFetch(`/evaluation?model=${encodeURIComponent(model)}`, { signal, timeoutMs: 20000 })).json();
}

export function evalThumbUrl(clipId: string): string {
  return withKey(`${getApiUrl()}/evaluation/thumb/${encodeURIComponent(clipId)}.jpg`);
}
