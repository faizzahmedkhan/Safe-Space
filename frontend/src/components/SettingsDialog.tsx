import { useEffect, useState } from "react";
import { getStorage, type Storage } from "@/lib/api";
import { playAlarm } from "@/lib/alarm";
import { useStation, type Theme } from "@/lib/station";
import Dialog from "./Dialog";
import styles from "./SettingsDialog.module.css";

const THEMES: { id: Theme; label: string }[] = [
  { id: "dark", label: "Dark" },
  { id: "light", label: "Light" },
  { id: "system", label: "Same as computer" },
];

const size = (mb: number) => (mb >= 1000 ? `${(mb / 1000).toFixed(1).replace(/\.0$/, "")} GB` : `${Math.round(mb)} MB`);

function keepRule(s: Storage): string {
  const limits = [s.max_days > 0 && `after ${s.max_days} days`, s.max_mb > 0 && `once clips pass ${size(s.max_mb)}, oldest first`]
    .filter(Boolean)
    .join(", or ");
  return limits ? `Clips are deleted ${limits}. Clips you have reviewed are kept.` : "Clips are kept until you delete them.";
}

export default function SettingsDialog({ open, onClose, online }: { open: boolean; onClose: () => void; online: boolean }) {
  const { sound, setSound, theme, setTheme } = useStation();
  const [storage, setStorage] = useState<Storage | null>(null);

  useEffect(() => {
    if (open && online) getStorage().then(setStorage, () => setStorage(null));
  }, [open, online]);

  return (
    <Dialog open={open} title="Settings" onClose={onClose}>
      <div className={styles.body}>
        <section>
          <h3>Alarm</h3>
          <div className={styles.line}>
            <label className={styles.check}>
              <input type="checkbox" checked={sound} onChange={(e) => setSound(e.target.checked)} />
              Sound an alarm until it is acknowledged
            </label>
            <button type="button" className="btn" onClick={playAlarm}>
              Test sound
            </button>
          </div>
          {!sound && <p className="hint">With the sound off, you only see the red bar at the top of the window.</p>}
        </section>

        <section>
          <h3>Appearance</h3>
          <div className={styles.themes} role="radiogroup" aria-label="Appearance">
            {THEMES.map((t) => (
              <label key={t.id} className={styles.check}>
                <input type="radio" name="theme" checked={theme === t.id} onChange={() => setTheme(t.id)} />
                {t.label}
              </label>
            ))}
          </div>
        </section>

        <section>
          <h3>Saved clips</h3>
          {storage ? (
            <>
              <p>
                {storage.clips === 1 ? "1 clip" : `${storage.clips} clips`}, using {size(storage.used_mb)} on this computer.
              </p>
              <p className="hint">{keepRule(storage)}</p>
            </>
          ) : (
            <p className="hint">Not available right now.</p>
          )}
          <p className="hint">Video is checked and stored on this computer. SafeSpace does not upload it.</p>
        </section>
      </div>
    </Dialog>
  );
}
