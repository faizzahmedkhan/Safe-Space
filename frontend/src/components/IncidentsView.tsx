import { Check, Download, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { clipUrl, reviewIncident, type Incident, type Verdict } from "@/lib/api";
import { needsReview } from "@/lib/cameras";
import { go } from "@/lib/route";
import { useStation } from "@/lib/station";
import { byDay, clock, clockSeconds, dayLabel, duration, parseStamp } from "@/lib/time";
import IncidentRow from "./IncidentRow";
import styles from "./IncidentsView.module.css";

type Filter = "open" | "confirmed" | "false_alarm" | "all";

const FILTERS: { id: Filter; label: string; empty: string }[] = [
  { id: "open", label: "To review", empty: "Nothing is waiting for review." },
  { id: "confirmed", label: "Real fights", empty: "No incident has been marked as a real fight." },
  { id: "false_alarm", label: "False alarms", empty: "No incident has been marked as a false alarm." },
  { id: "all", label: "All", empty: "No incidents yet. When SafeSpace sees a possible fight, the clip is saved here." },
];

function matches(i: Incident, f: Filter) {
  if (f === "all") return true;
  if (f === "open") return needsReview(i) || i.status === "recording" || i.status === "processing";
  return i.review?.verdict === f;
}

export default function IncidentsView({ selected }: { selected?: string }) {
  const { incidents, acknowledge } = useStation();
  const [filter, setFilter] = useState<Filter>(() => {
    const target = incidents.find((i) => i.clip === selected);
    if (target && !matches(target, "open")) return "all";
    return incidents.some((i) => matches(i, "open")) ? "open" : "all";
  });
  const [camera, setCamera] = useState("");
  const list = useRef<HTMLDivElement>(null);

  const cameras = [...new Map(incidents.map((i) => [i.camera_id ?? "", i.camera_label])).entries()].sort((a, b) =>
    a[1].localeCompare(b[1])
  );
  const inCamera = incidents.filter((i) => !camera || i.camera_id === camera);
  const shown = inCamera.filter((i) => matches(i, filter));
  const current = incidents.find((i) => i.clip === selected);
  // The clip you just marked leaves "To review", but stays in the list until you move on.
  const rows = current && !shown.includes(current) && inCamera.includes(current)
    ? inCamera.filter((i) => i === current || matches(i, filter))
    : shown;

  const waiting = inCamera.filter(needsReview).length;

  const first = shown[0]?.clip;
  useEffect(() => {
    if (!current && first) go("incidents", first, true);
  }, [current, first]);

  // Opening an incident is seeing it: silence its alarm once it is over.
  const seen = current && current.status === "ready" ? current.clip : null;
  useEffect(() => {
    if (seen) acknowledge(seen);
  }, [seen, acknowledge]);

  useEffect(() => {
    list.current?.querySelector('[aria-current="true"]')?.scrollIntoView({ block: "nearest" });
  }, [selected]);

  const pick = (f: Filter, cam: string) => {
    setFilter(f);
    setCamera(cam);
    const next = incidents.filter((i) => (!cam || i.camera_id === cam) && matches(i, f));
    if (!next.some((i) => i.clip === selected)) go("incidents", next[0]?.clip, true);
  };

  const onKey = (e: React.KeyboardEvent) => {
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    e.preventDefault();
    const at = rows.findIndex((i) => i.clip === selected);
    const to = rows[at + (e.key === "ArrowDown" ? 1 : -1)];
    if (!to) return;
    go("incidents", to.clip);
    requestAnimationFrame(() =>
      list.current?.querySelector<HTMLElement>(`[data-clip="${CSS.escape(to.clip)}"]`)?.focus()
    );
  };

  const at = rows.findIndex((i) => i.clip === selected);
  const nextOpen = [...rows.slice(at + 1), ...rows.slice(0, Math.max(at, 0))].find(needsReview);

  return (
    <div className={styles.layout}>
      <section className={`panel ${styles.browse}`} aria-label="Incidents">
        <div className={styles.head}>
          <h1>Incidents</h1>
          {cameras.length > 1 && (
            <select
              className="select"
              aria-label="Camera"
              value={camera}
              onChange={(e) => pick(filter, e.target.value)}
            >
              <option value="">All cameras</option>
              {cameras.map(([id, label]) => (
                <option key={id} value={id}>
                  {label}
                </option>
              ))}
            </select>
          )}
        </div>
        <div className={`tabs ${styles.filters}`} role="group" aria-label="Show">
          {FILTERS.map((f) => (
            <button key={f.id} type="button" aria-pressed={filter === f.id} onClick={() => pick(f.id, camera)}>
              {f.label}
              {f.id === "open" && waiting > 0 && <span> {waiting}</span>}
            </button>
          ))}
        </div>
        <div className={styles.list} ref={list} onKeyDown={onKey}>
          {rows.length === 0 && <p className={styles.none}>{FILTERS.find((f) => f.id === filter)!.empty}</p>}
          {byDay(rows).map((g) => (
            <section key={g.day}>
              <h3 className={styles.day}>{g.day}</h3>
              <ul>
                {g.items.map((i) => (
                  <li key={i.clip}>
                    <IncidentRow incident={i} selected={i.clip === selected} hideOpen={filter === "open"} />
                  </li>
                ))}
              </ul>
            </section>
          ))}
        </div>
      </section>
      <section className={styles.detail} aria-label="Selected incident">
        {current ? (
          <Detail key={current.clip} incident={current} next={nextOpen?.clip} />
        ) : (
          <p className={styles.pickOne}>
            {rows.length ? "Choose an incident to watch its clip." : "Clips open here."}
          </p>
        )}
      </section>
    </div>
  );
}

function Detail({ incident: i, next }: { incident: Incident; next?: string }) {
  const { refresh } = useStation();
  const [busy, setBusy] = useState<Verdict | "clear" | null>(null);
  const [error, setError] = useState(false);
  const [broken, setBroken] = useState(false);
  const when = parseStamp(i.timestamp);
  const playable = i.status === "ready" && i.clip_available && !broken;

  const mark = async (verdict: Verdict | null) => {
    setBusy(verdict ?? "clear");
    setError(false);
    try {
      await reviewIncident(i.clip, verdict);
      await refresh();
    } catch {
      setError(true);
    } finally {
      setBusy(null);
    }
  };

  const missing =
    i.status === "recording"
      ? "This is happening now. The clip is ready shortly after it ends."
      : i.status === "processing"
        ? "Saving the clip. This takes a few seconds."
        : i.status === "failed"
          ? "The clip could not be saved."
          : broken
            ? "The clip could not be played."
            : "This clip is no longer stored on this computer.";

  return (
    <article className={styles.incident}>
      <header className={styles.title}>
        <div>
          <h1>{i.camera_label}</h1>
          <p>
            {dayLabel(when)} at {clockSeconds(when)}
            {i.duration_sec ? `, lasted ${duration(i.duration_sec)}` : ""}
          </p>
        </div>
        {playable && (
          <a className="btn" href={clipUrl(i.clip)} download={i.clip}>
            <Download aria-hidden="true" />
            Save a copy
          </a>
        )}
      </header>

      <div className={`panel ${styles.clip}`}>
      <div className={styles.player}>
        {playable ? (
          <video src={clipUrl(i.clip)} controls autoPlay muted playsInline onError={() => setBroken(true)} />
        ) : (
          <p>{missing}</p>
        )}
      </div>

      {(playable || i.review) && (
        <div className={styles.review} data-verdict={i.review?.verdict}>
          {i.review ? (
            <>
              <p>
                <strong>{i.review.verdict === "confirmed" ? "Marked as a real fight" : "Marked as a false alarm"}</strong>
                {i.review.at && <span>{reviewedAt(i.review.at)}</span>}
              </p>
              <div className={styles.actions}>
                <button type="button" className="btn" disabled={!!busy} onClick={() => mark(null)}>
                  Change answer
                </button>
                {next && (
                  <button type="button" className="btn btn-primary" onClick={() => go("incidents", next)}>
                    Next to review
                  </button>
                )}
              </div>
            </>
          ) : (
            <>
              <p>
                <strong>Is this a real fight?</strong>
                <span>Watch the clip, then choose. You can change your answer later.</span>
              </p>
              <div className={styles.actions}>
                <button type="button" className="btn btn-strong" disabled={!!busy} onClick={() => mark("false_alarm")}>
                  <X aria-hidden="true" />
                  No, false alarm
                </button>
                <button type="button" className="btn btn-strong" disabled={!!busy} onClick={() => mark("confirmed")}>
                  <Check aria-hidden="true" />
                  Yes, real fight
                </button>
              </div>
            </>
          )}
          {error && (
            <p className="error" role="alert">
              Your answer was not saved. Please try again.
            </p>
          )}
        </div>
      )}
      </div>
    </article>
  );
}

function reviewedAt(at: string) {
  const d = parseStamp(at);
  return `${dayLabel(d)} at ${clock(d)}`;
}
