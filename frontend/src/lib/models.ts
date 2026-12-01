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
