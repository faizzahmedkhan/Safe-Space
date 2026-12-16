import { Plus, TriangleAlert } from "lucide-react";
import { useState } from "react";
import type { Camera, Incident } from "@/lib/api";
import { cameraState, needsReview } from "@/lib/cameras";
import { href } from "@/lib/route";
import { useStation } from "@/lib/station";
import AddCameraDialog from "./AddCameraDialog";
import CameraDetail from "./CameraDetail";
import CameraFeed from "./CameraFeed";
import { ReviewRow } from "./IncidentRow";
import styles from "./LiveView.module.css";

function Tile({ camera }: { camera: Camera }) {
  const { down } = useStation();
  const state = cameraState(camera, down);
  const picture = !down && camera.camera_active && camera.source !== "none";
  return (
    <a className={styles.tile} data-tone={state.tone} href={href("live", camera.camera_id)}>
      <div className={styles.picture}>
        {!picture && <span className={styles.nopicture}>{state.label}</span>}
        <CameraFeed id={camera.camera_id} label={camera.label} active={picture} />
      </div>
      <div className={styles.caption}>
        <span className={styles.name}>{camera.label}</span>
        <span className={styles.state} data-tone={state.tone}>
          {(state.tone === "warn" || state.tone === "alarm") && <TriangleAlert aria-hidden="true" size={16} />}
          {state.label}
        </span>
      </div>
    </a>
  );
}

function ReviewPanel() {
  const { incidents } = useStation();
  // One row per camera: ten clips from one gate are one job, not ten.
  const waiting = new Map<string, Incident[]>();
  for (const i of incidents.filter(needsReview)) {
    const id = i.camera_id ?? i.camera_label;
    waiting.set(id, [...(waiting.get(id) ?? []), i]);
  }
  return (
    <aside className={`panel ${styles.side}`} aria-labelledby="to-review">
      <div className={styles.sideHead}>
        <h2 id="to-review">To review</h2>
        <a href={href("incidents")}>All incidents</a>
      </div>
      {waiting.size ? (
        <ul className={styles.list}>
          {[...waiting].map(([id, clips]) => (
            <li key={id}>
              <ReviewRow clips={clips} />
            </li>
          ))}
        </ul>
      ) : (
        <p className={styles.sideEmpty}>
          You&apos;re up to date. When SafeSpace sees a possible fight, the clip appears here for you to check.
        </p>
      )}
    </aside>
  );
}

export default function LiveView({ cameraId }: { cameraId?: string }) {
  const { cameras, overloaded, down } = useStation();
  const [adding, setAdding] = useState(false);
  const dialog = <AddCameraDialog open={adding} onClose={() => setAdding(false)} />;

  const focused = cameraId && cameras.find((c) => c.camera_id === cameraId);
  if (focused) return <CameraDetail key={focused.camera_id} camera={focused} />;

  if (!cameras.length) {
    return (
      <div className={styles.empty}>
        <h1>Add your first camera</h1>
        <p>
          Connect a camera and SafeSpace starts watching it straight away. If it sees a possible fight, it sounds an
          alarm and saves the clip for you to check.
        </p>
        <button type="button" className="btn btn-primary" onClick={() => setAdding(true)}>
          <Plus aria-hidden="true" />
          Add camera
        </button>
        {dialog}
      </div>
    );
  }

  const n = cameras.length;
  const on = cameras.filter((c) => c.camera_receiving).length;
  const cols = n === 1 ? 1 : n <= 4 ? 2 : n <= 9 ? 3 : 4;
  return (
    <div className={styles.layout}>
      <section className={styles.wall} aria-labelledby="live-title">
        <div className={styles.inner} style={{ "--cols": cols, "--rows": Math.ceil(n / cols) } as React.CSSProperties}>
        <div className={styles.head}>
          <h1 id="live-title">Live cameras</h1>
          {overloaded && !down && (
            <p className={styles.slow} role="status">
              {on > 1
                ? `This computer can't keep up with ${on} cameras, so short incidents may be missed. Turn one off.`
                : "This computer is busy, so short incidents may be missed. Close other programs."}
            </p>
          )}
          <button type="button" className="btn btn-primary" disabled={down} onClick={() => setAdding(true)}>
            <Plus aria-hidden="true" />
            Add camera
          </button>
        </div>
        <div className={styles.grid}>
          {cameras.map((c) => (
            <Tile key={c.camera_id} camera={c} />
          ))}
        </div>
        </div>
      </section>
      <ReviewPanel />
      {dialog}
    </div>
  );
}
