import { useEffect, useState, type FormEvent } from "react";
import { ApiError, connectNetwork, connectWebcam, createCamera, removeCamera } from "@/lib/api";
import { cameraIdFor, parseAddress } from "@/lib/cameras";
import { useStation } from "@/lib/station";
import Dialog from "./Dialog";
import styles from "./AddCameraDialog.module.css";

type Source = "webcam" | "phone";

export default function AddCameraDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { cameras, refresh } = useStation();
  const [source, setSource] = useState<Source>("webcam");
  const [name, setName] = useState("");
  const [device, setDevice] = useState(0);
  const [address, setAddress] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    setName("");
    setAddress("");
    setError(null);
  }, [open]);

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    const label = name.trim();
    if (!label) return setError("Give the camera a name, such as Main gate.");
    if (cameras.some((c) => c.label.toLowerCase() === label.toLowerCase())) {
      return setError(`You already have a camera called ${label}.`);
    }
    const target = source === "phone" ? parseAddress(address) : null;
    if (source === "phone" && !target) {
      return setError("That address is not complete. It looks like 192.168.1.5:8080.");
    }
    const clash = cameras.find((c) =>
      target
        ? c.source === "phone" && c.ip === target.ip && c.port === target.port && c.path === target.path
        : c.source === "webcam" && c.device_index === device
    );
    if (clash) return setError(`That camera is already connected as ${clash.label}.`);

    setBusy(true);
    const id = cameraIdFor(label, cameras.map((c) => c.camera_id));
    let created = false;
    try {
      await createCamera(id, label);
      created = true;
      if (target) await connectNetwork(id, target);
      else await connectWebcam(id, device);
      onClose();
    } catch (err) {
      // Nothing half-finished is left behind in the list.
      if (created) await removeCamera(id).catch(() => {});
      if (err instanceof ApiError && created) {
        setError(
          target
            ? `SafeSpace could not reach ${target.ip}. Check that the camera is on, that it is on the same Wi-Fi as this computer, and that the address matches.`
            : "SafeSpace could not open that camera. Check that it is plugged in, that no other app is using it, and that SafeSpace is allowed to use the camera in your computer's privacy settings."
        );
      } else {
        setError("SafeSpace is not answering. Please try again in a moment.");
      }
    } finally {
      setBusy(false);
      void refresh();
    }
  };

  return (
    <Dialog open={open} title="Add camera" onClose={onClose} locked={busy}>
      <form className={styles.form} onSubmit={submit} noValidate>
        <fieldset className={styles.sources} disabled={busy}>
          <legend>Where is the camera?</legend>
          <label>
            <input type="radio" name="source" checked={source === "webcam"} onChange={() => setSource("webcam")} />
            <span>
              <strong>On this computer</strong>
              Built in, or plugged in by USB
            </span>
          </label>
          <label>
            <input type="radio" name="source" checked={source === "phone"} onChange={() => setSource("phone")} />
            <span>
              <strong>On the network</strong>
              An Android phone or a Wi-Fi camera
            </span>
          </label>
        </fieldset>

        <label className="field">
          <span>Name</span>
          <input
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="Main gate"
            maxLength={60}
            disabled={busy}
            autoFocus
          />
        </label>

        {source === "webcam" ? (
          <label className="field">
            <span>Camera</span>
            <select value={device} onChange={(e) => setDevice(Number(e.target.value))} disabled={busy}>
              <option value={0}>Camera 1 (usually the built-in one)</option>
              <option value={1}>Camera 2</option>
              <option value={2}>Camera 3</option>
              <option value={3}>Camera 4</option>
            </select>
          </label>
        ) : (
          <label className="field">
            <span>Address</span>
            <input
              value={address}
              onChange={(e) => setAddress(e.target.value)}
              placeholder="192.168.1.5:8080"
              disabled={busy}
              autoComplete="off"
              spellCheck={false}
            />
            <span className="hint">
              Using a phone? Install the free IP Webcam app, open it and tap Start server. The address appears at the
              bottom of the phone&apos;s screen.
            </span>
          </label>
        )}

        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}

        <div className={styles.actions}>
          {busy && (
            <span className={styles.wait} role="status">
              This can take up to 30 seconds
            </span>
          )}
          <button type="button" className="btn" onClick={onClose} disabled={busy}>
            Cancel
          </button>
          <button type="submit" className="btn btn-primary" disabled={busy}>
            {busy ? "Connecting" : "Connect camera"}
          </button>
        </div>
      </form>
    </Dialog>
  );
}
