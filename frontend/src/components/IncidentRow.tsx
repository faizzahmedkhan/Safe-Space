import { posterUrl, type Incident } from "@/lib/api";
import { needsReview } from "@/lib/cameras";
import { href } from "@/lib/route";
import { clock, duration, parseStamp, shortDay } from "@/lib/time";
import styles from "./IncidentRow.module.css";

export function verdictText(i: Incident): { text: string; tone: "open" | "fight" | "false" | "none" } {
  if (i.review) {
    return i.review.verdict === "confirmed" ? { text: "Real fight", tone: "fight" } : { text: "False alarm", tone: "false" };
  }
  if (i.status === "recording") return { text: "Happening now", tone: "fight" };
  if (i.status === "processing") return { text: "Saving clip", tone: "none" };
  if (needsReview(i)) return { text: "To review", tone: "open" };
  return { text: "No clip", tone: "none" };
}

function Thumb({ incident: i }: { incident: Incident }) {
  return (
    <span className={styles.thumb}>
      {i.status === "ready" && i.clip_available && (
        // eslint-disable-next-line @next/next/no-img-element
        <img src={posterUrl(i.clip)} alt="" loading="lazy" onError={(e) => (e.currentTarget.hidden = true)} />
      )}
    </span>
  );
}

type Props = {
  incident: Incident;
  selected?: boolean;
  /** The list is about one camera and spans days: show the day, not the name. */
  onCamera?: boolean;
  /** Leave out "To review" where every row would say it. */
  hideOpen?: boolean;
};

/** The time leads, because it is what tells two rows apart. */
export default function IncidentRow({ incident: i, selected, onCamera, hideOpen }: Props) {
  const when = parseStamp(i.timestamp);
  const verdict = verdictText(i);
  const facts = [onCamera ? null : i.camera_label, i.duration_sec ? duration(i.duration_sec) : null].filter(Boolean);
  return (
    <a
      className={styles.row}
      href={href("incidents", i.clip)}
      aria-current={selected ? "true" : undefined}
      data-clip={i.clip}
    >
      <Thumb incident={i} />
      <span className={styles.text}>
        <span className={styles.lead}>{onCamera ? `${shortDay(when)}, ${clock(when)}` : clock(when)}</span>
        <span className={styles.meta}>{facts.join(", ")}</span>
        {!(hideOpen && verdict.tone === "open") && (
          <span className={styles.verdict} data-tone={verdict.tone}>
            {verdict.text}
          </span>
        )}
      </span>
    </a>
  );
}

/** All the clips waiting from one camera, newest first. */
export function ReviewRow({ clips }: { clips: Incident[] }) {
  const latest = clips[0];
  const when = parseStamp(latest.timestamp);
  return (
    <a className={styles.row} href={href("incidents", latest.clip)}>
      <Thumb incident={latest} />
      <span className={styles.text}>
        <span className={styles.lead}>{latest.camera_label}</span>
        <span className={styles.meta}>
          {shortDay(when)}, {clock(when)}
        </span>
      </span>
      {clips.length > 1 && (
        <span className={styles.count}>
          {clips.length}
          <span className="visually-hidden"> clips</span>
        </span>
      )}
    </a>
  );
}
