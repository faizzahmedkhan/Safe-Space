import { CircleCheck, Settings, TriangleAlert } from "lucide-react";
import { cameraState, isWatching, needsReview, type Tone } from "@/lib/cameras";
import { href, type Route } from "@/lib/route";
import { useStation } from "@/lib/station";
import Logo from "./Logo";
import styles from "./TopBar.module.css";

const TABS: { view: Route["view"]; label: string }[] = [
  { view: "live", label: "Live" },
  { view: "incidents", label: "Incidents" },
  { view: "activity", label: "Activity" },
];

function useSummary(): { tone: Tone; text: string } {
  const { link, stalled, cameras } = useStation();
  if (link === "connecting") return { tone: "idle", text: "Starting" };
  if (link !== "online" || stalled) return { tone: "warn", text: "Not watching" };
  const on = cameras.filter(isWatching).length;
  if (!cameras.length) return { tone: "idle", text: "No cameras yet" };
  if (on === 0) return { tone: "warn", text: "Not watching any camera" };
  if (on === cameras.length) return { tone: "ok", text: on === 1 ? "Watching 1 camera" : `Watching all ${on} cameras` };
  const fault = cameras.some((c) => cameraState(c).tone === "warn");
  return { tone: fault ? "warn" : "idle", text: `Watching ${on} of ${cameras.length} cameras` };
}

export default function TopBar({ view, onSettings }: { view: Route["view"]; onSettings: () => void }) {
  const { incidents } = useStation();
  const waiting = incidents.filter(needsReview).length;
  const summary = useSummary();

  return (
    <header className={styles.bar}>
      <a href={href("live")} className={styles.brand}>
        <Logo />
        SafeSpace
      </a>
      <nav className={styles.nav} aria-label="Main">
        {TABS.map((t) => (
          <a key={t.view} href={href(t.view)} aria-current={view === t.view ? "page" : undefined}>
            {t.label}
            {t.view === "incidents" && waiting > 0 && (
              <span className={styles.count} title={`${waiting} to review`}>
                {waiting}
                <span className="visually-hidden"> to review</span>
              </span>
            )}
          </a>
        ))}
      </nav>
      <p className={styles.summary} data-tone={summary.tone} role="status">
        {summary.tone === "ok" && <CircleCheck aria-hidden="true" size={17} />}
        {summary.tone === "warn" && <TriangleAlert aria-hidden="true" size={17} />}
        {summary.text}
      </p>
      <button type="button" className={styles.settings} onClick={onSettings}>
        <Settings aria-hidden="true" size={18} />
        Settings
      </button>
    </header>
  );
}
