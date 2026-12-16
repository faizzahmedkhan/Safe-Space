"use client";

import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import {
  ApiError,
  getCameras,
  getHealth,
  getIncidents,
  watchEngine,
  type Camera,
  type EngineInfo,
  type Incident,
} from "./api";
import { playAlarm, unlockAudio } from "./alarm";

export type Link = "connecting" | "online" | "offline" | "refused";
export type Theme = "system" | "dark" | "light";

type Station = {
  engine: EngineInfo | null;
  link: Link;
  /** Detection has stopped although the engine still answers. */
  stalled: boolean;
  /** Nothing is being watched, whatever the last camera list said. */
  down: boolean;
  /** This computer cannot keep up with the number of cameras. */
  overloaded: boolean;
  cameras: Camera[];
  incidents: Incident[];
  incidentsLoaded: boolean;
  /** Incidents since the app opened that nobody has acknowledged. */
  alarms: Incident[];
  acknowledge: (clip: string) => void;
  refresh: () => Promise<void>;
  sound: boolean;
  setSound: (on: boolean) => void;
  theme: Theme;
  setTheme: (t: Theme) => void;
};

const Ctx = createContext<Station | null>(null);

export function useStation(): Station {
  const s = useContext(Ctx);
  if (!s) throw new Error("useStation needs StationProvider");
  return s;
}

function remember(name: string, value: string) {
  try {
    localStorage.setItem(name, value);
  } catch {
    /* private window: the setting lasts until the app closes */
  }
}
function recall(name: string): string | null {
  try {
    return localStorage.getItem(name);
  } catch {
    return null;
  }
}

function savedTheme(): Theme {
  const t = typeof window === "undefined" ? null : recall("safespace.theme");
  return t === "light" || t === "system" ? t : "dark";
}

const STALL_MS = 20000;
const MIN_COVERAGE_PCT = 85;
const OVERLOAD_AFTER_MS = 30000;

export function StationProvider({ children }: { children: React.ReactNode }) {
  const [engine, setEngine] = useState<EngineInfo | null>(null);
  const [link, setLink] = useState<Link>("connecting");
  const [stalled, setStalled] = useState(false);
  const [overloaded, setOverloaded] = useState(false);
  const slowSince = useRef<number | null>(null);
  const [cameras, setCameras] = useState<Camera[]>([]);
  const [incidents, setIncidents] = useState<Incident[]>([]);
  const [incidentsLoaded, setLoaded] = useState(false);
  const [acked, setAcked] = useState<string[]>([]);
  const [sound, setSoundState] = useState(true);
  const [theme, setThemeState] = useState<Theme>(savedTheme);
  // Finished incidents already there on the first load are history, not alarms.
  const history = useRef<Set<string> | null>(null);

  useEffect(() => watchEngine(setEngine), []);

  useEffect(() => {
    setSoundState(recall("safespace.sound") !== "off");
    try {
      setAcked(JSON.parse(recall("safespace.acked") || "[]"));
    } catch {
      /* ignore a damaged value */
    }
  }, []);

  const failures = useRef(0);
  const refresh = useCallback(async () => {
    try {
      const [health, cams, incs] = await Promise.all([getHealth(), getCameras(), getIncidents()]);
      failures.current = 0;
      setStalled((health.watcher_last_cycle_age_ms ?? 0) > STALL_MS);
      history.current ??= new Set(
        incs.filter((i) => i.status !== "recording").map((i) => i.clip)
      );
      // A busy moment is normal; only a lasting shortfall is worth telling people.
      const slow = cams.some((c) => c.camera_receiving && c.coverage_pct !== null && c.coverage_pct < MIN_COVERAGE_PCT);
      slowSince.current = slow ? (slowSince.current ?? Date.now()) : null;
      setOverloaded(slow && Date.now() - slowSince.current! > OVERLOAD_AFTER_MS);
      setCameras(cams);
      setIncidents(incs);
      setLoaded(true);
      setLink("online");
    } catch (e) {
      if (e instanceof ApiError && e.status === 401) setLink("refused");
      // One slow answer is not an outage.
      else if (++failures.current >= 2) setLink("offline");
    }
  }, []);

  const ready = engine?.state === "ready";
  useEffect(() => {
    if (!ready) {
      if (engine) setLink("connecting");
      return;
    }
    let stop = false;
    let timer: ReturnType<typeof setTimeout>;
    const loop = async () => {
      await refresh();
      if (!stop) timer = setTimeout(loop, 1000);
    };
    void loop();
    return () => {
      stop = true;
      clearTimeout(timer);
    };
  }, [ready, engine, refresh]);

  const alarms = useMemo(() => {
    const past = history.current;
    if (!past) return [];
    return incidents.filter((i) => !past.has(i.clip) && !acked.includes(i.clip) && !i.review);
  }, [incidents, acked]);

  const acknowledge = useCallback((clip: string) => {
    setAcked((list) => {
      if (list.includes(clip)) return list;
      const next = [...list, clip].slice(-200);
      remember("safespace.acked", JSON.stringify(next));
      return next;
    });
  }, []);

  const ringing = alarms.length > 0 && sound;
  useEffect(() => {
    if (!ringing) return;
    playAlarm();
    const t = setInterval(playAlarm, 3000);
    return () => clearInterval(t);
  }, [ringing]);

  useEffect(() => {
    document.title = alarms.length ? `Possible fight: ${alarms[0].camera_label}` : "SafeSpace";
  }, [alarms]);

  useEffect(() => {
    window.addEventListener("pointerdown", unlockAudio);
    window.addEventListener("keydown", unlockAudio);
    return () => {
      window.removeEventListener("pointerdown", unlockAudio);
      window.removeEventListener("keydown", unlockAudio);
    };
  }, []);

  const setSound = (on: boolean) => {
    setSoundState(on);
    remember("safespace.sound", on ? "on" : "off");
  };
  const setTheme = (t: Theme) => {
    setThemeState(t);
    remember("safespace.theme", t);
  };

  useEffect(() => {
    const light = matchMedia("(prefers-color-scheme: light)");
    const apply = () => {
      document.documentElement.dataset.theme = theme === "system" ? (light.matches ? "light" : "dark") : theme;
    };
    apply();
    light.addEventListener("change", apply);
    return () => light.removeEventListener("change", apply);
  }, [theme]);

  return (
    <Ctx.Provider
      value={{
        engine, link, stalled, down: link !== "online" || stalled, overloaded, cameras, incidents, incidentsLoaded, alarms, acknowledge, refresh,
        sound, setSound, theme, setTheme,
      }}
    >
      {children}
    </Ctx.Provider>
  );
}
