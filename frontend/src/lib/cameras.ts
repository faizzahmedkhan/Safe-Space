import type { Camera, Incident } from "./api";

export type Tone = "ok" | "warn" | "alarm" | "idle";
export type CameraState = { tone: Tone; label: string; help?: string };

/** What a camera is doing, in words. `down`: the service itself is not working. */
export function cameraState(c: Camera, down = false): CameraState {
  if (down) return { tone: "warn", label: "Not watching" };
  if (c.incident_active) return { tone: "alarm", label: "Possible fight" };
  if (c.source === "none") {
    return c.last_source || c.ip
      ? { tone: "idle", label: "Turned off", help: "This camera is turned off and is not being watched." }
      : { tone: "idle", label: "Not connected", help: "This camera has not been connected yet." };
  }
  if (!c.camera_active) {
    return { tone: "warn", label: "No signal", help: "SafeSpace keeps trying to reconnect. Check that the camera has power and is on the same network." };
  }
  if (c.frozen) return { tone: "warn", label: "Picture frozen", help: "The same picture keeps repeating. Restart the camera if this does not clear." };
  if (!c.camera_receiving) return { tone: "warn", label: "Waiting for picture" };
  if (c.degraded) return { tone: "warn", label: "Poor connection", help: "The video is too slow to detect fights reliably. Move the camera closer to the Wi-Fi router." };
  return { tone: "ok", label: "Watching" };
}

export const isWatching = (c: Camera) => {
  const t = cameraState(c).tone;
  return t === "ok" || t === "alarm";
};

export function sourceText(c: Camera): string {
  const source = c.source === "none" ? c.last_source : c.source;
  if (source === "webcam") return `Connected to this computer (camera ${c.device_index + 1})`;
  if (c.ip) return `Network camera at ${c.ip}:${c.port}`;
  return "Not set up";
}

/** An address as people paste it: "192.168.1.5", "192.168.1.5:8080" or a full link. */
export function parseAddress(raw: string): { ip: string; port: number; path: string } | null {
  const m = /^(?:http:\/\/)?([a-z0-9.-]+)(?::(\d{1,5}))?(\/[\w./-]*)?$/i.exec(raw.trim());
  if (!m) return null;
  if (/^[\d.]+$/.test(m[1]) && !/^\d{1,3}(\.\d{1,3}){3}$/.test(m[1])) return null; // unfinished IP address
  const port = m[2] ? Number(m[2]) : 8080;
  if (port < 1 || port > 65535) return null;
  return { ip: m[1], port, path: m[3] && m[3] !== "/" ? m[3] : "/video" };
}

export function cameraIdFor(name: string, taken: string[]): string {
  const stem = name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 40) || "camera";
  let id = stem;
  for (let n = 2; taken.includes(id); n++) id = `${stem}-${n}`;
  return id;
}

export const needsReview = (i: Incident) => !i.review && i.status === "ready" && i.clip_available;
