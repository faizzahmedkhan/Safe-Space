import { useEffect, useState } from "react";
import { go, useRoute } from "@/lib/route";
import { useStation } from "@/lib/station";
import { clockSeconds, duration, parseStamp } from "@/lib/time";
import styles from "./Alarms.module.css";

const SHOWN = 3;

/** One red row per incident nobody has acknowledged. The sound stops when none are left. */
export default function Alarms() {
  const { alarms, cameras, acknowledge, down } = useStation();
  const route = useRoute();
  const [now, setNow] = useState(() => Date.now());

  useEffect(() => {
    if (!alarms.length) return;
    setNow(Date.now());
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, [alarms.length]);

  if (!alarms.length) return null;
  return (
    <section className={styles.stack} role="alert" aria-label="Possible fights">
      {alarms.slice(0, SHOWN).map((a) => {
        const started = parseStamp(a.timestamp);
        const live = a.status === "recording" && !down;
        const camera = cameras.find((c) => c.camera_id === a.camera_id);
        return (
          <div key={a.clip} className={styles.row}>
            <p className={styles.what}>
              <strong>Possible fight on {a.camera_label}</strong>
              <span>
                {live
                  ? `Started ${duration((now - started.getTime()) / 1000)} ago, recording`
                  : `${clockSeconds(started)}${a.duration_sec ? `, lasted ${duration(a.duration_sec)}` : ""}`}
                {down && ", picture lost"}
              </span>
            </p>
            {live && camera && route.view === "live" && route.id === camera.camera_id ? null : live && camera ? (
              <button type="button" className={styles.primary} onClick={() => go("live", camera.camera_id)}>
                Watch live
              </button>
            ) : (
              <button
                type="button"
                className={styles.primary}
                disabled={a.status !== "ready" && a.status !== "failed"}
                onClick={() => {
                  acknowledge(a.clip);
                  go("incidents", a.clip);
                }}
              >
                {a.status === "processing" ? "Saving clip" : "Review clip"}
              </button>
            )}
            <button type="button" className={styles.ack} onClick={() => acknowledge(a.clip)}>
              Acknowledge
            </button>
          </div>
        );
      })}
      {alarms.length > SHOWN && (
        <div className={styles.more}>
          <span>{alarms.length - SHOWN} more not acknowledged</span>
          <button type="button" className={styles.ack} onClick={() => alarms.forEach((a) => acknowledge(a.clip))}>
            Acknowledge all
          </button>
        </div>
      )}
    </section>
  );
}
