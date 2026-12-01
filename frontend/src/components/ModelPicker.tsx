import type { ModelsResponse } from "@/lib/models";
import styles from "./ModelPicker.module.css";

type Props = {
  data: ModelsResponse | null;
  busy: boolean;
  disabled?: boolean;
  error?: string | null;
  onSelect: (id: string) => void;
};

export default function ModelPicker({ data, busy, disabled, error, onSelect }: Props) {
  return (
    <fieldset className={styles.picker} disabled={busy || disabled}>
      <legend className="label">Model used for uploads and live cameras</legend>
      {!data && <p className={styles.hint}>Waiting for the backend…</p>}
      <div className={styles.options}>
        {data?.models.map((m) => (
          <label
            key={m.id}
            className={`${styles.option} ${data.active === m.id ? styles.selected : ""} ${
              m.available ? "" : styles.missing
            }`}
          >
            <input
              type="radio"
              name="safespace-model"
              value={m.id}
              checked={data.active === m.id}
              disabled={!m.available}
              onChange={() => onSelect(m.id)}
            />
            <span className={styles.text}>
              <b>{m.label}</b>
              <span className={`${styles.hint} mono`}>
                {m.available
                  ? `Alert ${Math.round((m.alert_threshold ?? 0) * 100)}% · Spike ${Math.round(
                      (m.spike_threshold ?? 0) * 100
                    )}% · Framing ${Math.round((m.suitable_fraction ?? 0.5) * 100)}% of frames`
                  : `File not found: ${m.file}`}
              </span>
            </span>
          </label>
        ))}
      </div>
      <p className={styles.hint}>
        {busy
          ? "Switching model…"
          : "Switching applies to every camera: scores restart and any open incident is closed."}
      </p>
      {error && (
        <p className={styles.error} role="alert">
          {error}
        </p>
      )}
    </fieldset>
  );
}
