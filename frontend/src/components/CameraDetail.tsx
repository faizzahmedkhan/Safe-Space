import { ArrowLeft } from "lucide-react";
import { useState, type FormEvent } from "react";
import { disconnectCamera, reconnectCamera, removeCamera, renameCamera, type Camera } from "@/lib/api";
import { cameraState, sourceText } from "@/lib/cameras";
import { go, href } from "@/lib/route";
import { useStation } from "@/lib/station";
import CameraFeed from "./CameraFeed";
import Dialog from "./Dialog";
import IncidentRow from "./IncidentRow";
import styles from "./CameraDetail.module.css";

export default function CameraDetail({ camera: c }: { camera: Camera }) {
  const { incidents, refresh, down } = useStation();
  const [name, setName] = useState<string | null>(null);
  const [confirm, setConfirm] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const state = cameraState(c, down);
  const off = c.source === "none";
  const picture = !down && c.camera_active && !off;
  const recent = incidents.filter((i) => i.camera_id === c.camera_id).slice(0, 10);

  const run = async (what: string, job: () => Promise<unknown>, failed: string) => {
    setBusy(what);
    setError(null);
    try {
      await job();
      await refresh();
      return true;
    } catch {
      setError(failed);
      return false;
    } finally {
      setBusy(null);
    }
  };

  const saveName = async (e: FormEvent) => {
    e.preventDefault();
    const label = name?.trim();
    if (!label) return;
    if (label === c.label || (await run("rename", () => renameCamera(c.camera_id, label), "The name was not saved."))) {
      setName(null);
    }
  };

  const remove = async () => {
    if (await run("remove", () => removeCamera(c.camera_id), "The camera was not removed. Please try again.")) go("live");
    else setConfirm(false);
  };

  return (
    <div className={styles.layout}>
      <section className={styles.view}>
        <div className={styles.head}>
          <a href={href("live")} className={styles.back}>
            <ArrowLeft aria-hidden="true" size={18} />
            All cameras
          </a>
          <h1>{c.label}</h1>
        </div>
        <div className={styles.picture} data-tone={state.tone}>
          {!picture && <p>{state.label}</p>}
          <CameraFeed id={c.camera_id} label={c.label} active={picture} />
        </div>
      </section>

      <aside className={`panel ${styles.side}`}>
        <section className={styles.block}>
          <p className={styles.state} data-tone={state.tone}>
            {state.label}
          </p>
          {state.help && <p className={styles.help}>{state.help}</p>}
          <p className={styles.source}>{sourceText(c)}</p>

          {name === null ? (
            <div className={styles.actions}>
              <button
                type="button"
                className={off ? "btn btn-primary" : "btn"}
                disabled={!!busy || down || (off && !c.last_source && !c.ip)}
                onClick={() =>
                  off
                    ? run("power", () => reconnectCamera(c.camera_id), "SafeSpace could not reach this camera. Check that it is on and on the same network.")
                    : run("power", () => disconnectCamera(c.camera_id), "The camera was not turned off. Please try again.")
                }
              >
                {busy === "power" ? (off ? "Turning on" : "Turning off") : off ? "Turn on" : "Turn off"}
              </button>
              <button type="button" className="btn" disabled={!!busy || down} onClick={() => setName(c.label)}>
                Rename
              </button>
              <button type="button" className="btn btn-quiet" disabled={!!busy || down} onClick={() => setConfirm(true)}>
                Remove
              </button>
            </div>
          ) : (
            <form className={styles.rename} onSubmit={saveName}>
              <label className="field">
                <span>Name</span>
                <input
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  onKeyDown={(e) => e.key === "Escape" && setName(null)}
                  maxLength={60}
                  autoFocus
                />
              </label>
              <div className={styles.actions}>
                <button type="submit" className="btn btn-primary" disabled={!!busy || !name.trim()}>
                  Save name
                </button>
                <button type="button" className="btn" onClick={() => setName(null)}>
                  Cancel
                </button>
              </div>
            </form>
          )}
          {error && (
            <p className="error" role="alert">
              {error}
            </p>
          )}
        </section>

        <h2 className={styles.listHead}>Incidents on this camera</h2>
        {recent.length ? (
          <ul className={styles.list}>
            {recent.map((i) => (
              <li key={i.clip}>
                <IncidentRow incident={i} onCamera />
              </li>
            ))}
          </ul>
        ) : (
          <p className={styles.none}>None so far.</p>
        )}
      </aside>

      <Dialog open={confirm} title={`Remove ${c.label}?`} onClose={() => setConfirm(false)} locked={busy === "remove"}>
        <div className={styles.confirm}>
          <p>SafeSpace stops watching this camera. Its saved clips stay under Incidents.</p>
          <div className={styles.actions}>
            <button type="button" className="btn" onClick={() => setConfirm(false)} disabled={!!busy}>
              Keep camera
            </button>
            <button type="button" className="btn btn-primary" onClick={remove} disabled={!!busy}>
              Remove camera
            </button>
          </div>
        </div>
      </Dialog>
    </div>
  );
}
