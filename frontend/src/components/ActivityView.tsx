import { CircleAlert, ClipboardCheck, Power, TriangleAlert, Video, type LucideIcon } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { getActivity, type ActivityEntry } from "@/lib/api";
import { href } from "@/lib/route";
import { useStation } from "@/lib/station";
import { byDay, clock, clockSeconds, parseStamp } from "@/lib/time";
import { verdictText } from "./IncidentRow";
import styles from "./ActivityView.module.css";

type Tone = "alarm" | "warn" | undefined;

function sentence(e: ActivityEntry): { text: string; tone?: Tone } {
  const cam = e.camera || "A camera";
  switch (e.event) {
    case "incident_detected":
      return { text: `Possible fight on ${cam}`, tone: "alarm" };
    case "clip_saved":
      return { text: `Clip saved from ${cam}` };
    case "clip_failed":
      return { text: `The clip from ${cam} could not be saved`, tone: "warn" };
    case "incident_reviewed":
      return {
        text:
          e.verdict === "confirmed"
            ? `Incident on ${cam} marked as a real fight`
            : e.verdict === "false_alarm"
              ? `Incident on ${cam} marked as a false alarm`
              : `Answer removed from an incident on ${cam}`,
      };
    case "camera_connected":
      return { text: `${cam} connected` };
    case "camera_disconnected":
      return { text: `${cam} turned off` };
    case "camera_removed":
      return { text: `${cam} removed` };
    case "camera_renamed":
      return { text: `${e.previous} renamed to ${cam}` };
    case "camera_offline":
      return { text: `${cam} lost its signal`, tone: "warn" };
    case "camera_online":
      return { text: `${cam} is back` };
    case "camera_frozen":
      return { text: `${cam} froze on one picture`, tone: "warn" };
    case "camera_unfrozen":
      return { text: `${cam} is moving again` };
    case "camera_slow":
      return { text: `${cam} has a poor connection, detection is paused on it`, tone: "warn" };
    case "camera_recovered":
      return { text: `${cam} has a good connection again` };
    case "monitoring_started":
      return { text: "SafeSpace started" };
    default:
      return { text: e.event.replace(/_/g, " ") };
  }
}

function icon(e: ActivityEntry, tone: Tone): LucideIcon {
  if (tone === "alarm") return TriangleAlert;
  if (tone === "warn") return CircleAlert;
  if (e.event === "incident_reviewed") return ClipboardCheck;
  return e.event === "monitoring_started" ? Power : Video;
}

const isIncident = (e: ActivityEntry) => /^(incident|clip)_/.test(e.event);
const FILTERS = [
  { id: "all", label: "Everything" },
  { id: "incidents", label: "Incidents" },
  { id: "cameras", label: "Cameras" },
] as const;

export default function ActivityView() {
  const { link, incidents } = useStation();
  const [entries, setEntries] = useState<ActivityEntry[] | null>(null);
  const [more, setMore] = useState(false);
  const [filter, setFilter] = useState<(typeof FILTERS)[number]["id"]>("all");

  useEffect(() => {
    if (link !== "online") return;
    let stop = false;
    const load = async () => {
      try {
        const latest = await getActivity();
        if (stop) return;
        setEntries((old) => {
          if (!old) {
            setMore(latest.length === 100);
            return latest;
          }
          const top = old[0]?.id ?? 0;
          const fresh = latest.filter((e) => e.id > top);
          return fresh.length ? [...fresh, ...old] : old;
        });
      } catch {
        /* the bar at the top already says the service is not answering */
      }
    };
    void load();
    const t = setInterval(load, 3000);
    return () => {
      stop = true;
      clearInterval(t);
    };
  }, [link]);

  const loadMore = useCallback(async () => {
    const last = entries?.at(-1)?.id;
    if (!last) return;
    try {
      const older = await getActivity(last);
      setMore(older.length === 100);
      setEntries((old) => [...(old ?? []), ...older]);
    } catch {
      /* the button stays, so it can be pressed again */
    }
  }, [entries]);

  // One line per incident: "clip saved" is left out when its incident is listed.
  const listed = new Set((entries ?? []).filter((e) => e.event === "incident_detected").map((e) => e.clip));
  const shown = (entries ?? []).filter(
    (e) =>
      !(e.event === "clip_saved" && listed.has(e.clip)) &&
      (filter === "all" || isIncident(e) === (filter === "incidents"))
  );
  const byClip = new Map(incidents.map((i) => [i.clip, i]));

  return (
    <div className={styles.scroll}>
      <div className={styles.page}>
        <div className={styles.head}>
          <h1>Activity</h1>
          <div className="tabs" role="group" aria-label="Show">
            {FILTERS.map((f) => (
              <button key={f.id} type="button" aria-pressed={filter === f.id} onClick={() => setFilter(f.id)}>
                {f.label}
              </button>
            ))}
          </div>
        </div>
        {entries && !shown.length && <p className={styles.none}>Nothing to show yet.</p>}
        {byDay(shown).map((g) => (
          <section key={g.day} className={styles.day}>
            <h2>{g.day}</h2>
            <ol className="panel">
              {g.items.map((e) => {
                const s = sentence(e);
                const incident = e.clip && e.event === "incident_detected" ? byClip.get(e.clip) : undefined;
                const Icon = icon(e, s.tone);
                const dismissed = incident?.review?.verdict === "false_alarm";
                return (
                  <li key={e.id}>
                    <time title={clockSeconds(parseStamp(e.timestamp))}>{clock(parseStamp(e.timestamp))}</time>
                    <Icon aria-hidden="true" size={18} data-tone={dismissed ? undefined : s.tone} />
                    <span data-tone={s.tone}>
                      {s.text}
                      {incident && <span className={styles.outcome}>{verdictText(incident).text}</span>}
                    </span>
                    {e.clip && (e.event === "clip_saved" || e.event === "incident_detected") && byClip.get(e.clip)?.clip_available && (
                      <a href={href("incidents", e.clip)}>Watch clip</a>
                    )}
                  </li>
                );
              })}
            </ol>
          </section>
        ))}
        {more && (
          <button type="button" className="btn" onClick={loadMore}>
            Show older
          </button>
        )}
      </div>
    </div>
  );
}
