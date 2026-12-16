import { canRestartEngine, restartEngine } from "@/lib/api";
import { useStation } from "@/lib/station";
import Logo from "./Logo";
import styles from "./SystemNotice.module.css";

/** Says plainly when nobody is watching, over whatever was last on screen. */
export function SystemNotice() {
  const { link, stalled, engine } = useStation();
  if (link === "online" && !stalled) return null;
  return (
    <div className={styles.notice} role="alert">
      <p>
        <strong>Your cameras are not being watched.</strong>{" "}
        {stalled && link === "online"
          ? "Detection has stopped responding. Restart SafeSpace."
          : engine?.state === "restarting"
            ? "SafeSpace is restarting. This can take a minute."
            : "SafeSpace stopped responding. It will reconnect by itself if it can."}
      </p>
      {canRestartEngine() && engine?.state !== "restarting" && (
        <button type="button" className="btn" onClick={() => restartEngine()}>
          Restart now
        </button>
      )}
    </div>
  );
}

/** Before the first successful answer there is nothing else to show. */
export function NotRunning() {
  const { link, engine } = useStation();
  const failed = engine?.state === "failed" || engine?.state === "stopped" || link === "offline" || link === "refused";
  return (
    <div className={styles.center}>
      <Logo size={44} />
      <h1>{failed ? "SafeSpace could not start" : "Starting SafeSpace"}</h1>
      <p>
        {link === "refused"
          ? "This app and the SafeSpace service do not share the same access key. Reinstalling SafeSpace fixes this."
          : failed
            ? engine?.message || "The SafeSpace service is not answering. This page connects as soon as it does."
            : "Getting detection ready. This usually takes less than a minute."}
      </p>
      {failed && canRestartEngine() && (
        <button type="button" className="btn btn-primary" onClick={() => restartEngine()}>
          Try again
        </button>
      )}
    </div>
  );
}
