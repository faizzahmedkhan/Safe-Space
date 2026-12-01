"use client";

import { useEffect, useState } from "react";
import { Pause, Play, SkipBack, SkipForward } from "lucide-react";
import type { ViewWindow } from "@/lib/models";
import styles from "./ModelView.module.css";

export const FRAMES_PER_WINDOW = 16;
const MODEL_FPS = 15;
const SPEEDS = [
  { value: 1, label: "Real speed" },
  { value: 0.5, label: "Half speed" },
  { value: 0.25, label: "Quarter speed" },
  { value: 0.1, label: "Very slow" },
];

/** One frame cut out of a 16-frame strip image. */
function Frame({ url, index, className }: { url: string; index: number; className: string }) {
  return (
    <div
      className={className}
      role="img"
      aria-label={`Frame ${index + 1} of ${FRAMES_PER_WINDOW}`}
      style={{
        backgroundImage: `url("${url}")`,
        backgroundPosition: `${(index * 100) / (FRAMES_PER_WINDOW - 1)}% 0`,
      }}
    />
  );
}

type Props = {
  title: string;
  /** Oldest first. */
  windows: ViewWindow[];
  /** Live mode: always show the newest window until the user picks another. */
  follow?: boolean;
  paused?: boolean;
  onTogglePause?: () => void;
  emptyMessage: string;
};

export default function ModelView({
  title,
  windows,
  follow = false,
  paused = false,
  onTogglePause,
  emptyMessage,
}: Props) {
  // The picked window is kept whole, so it stays on screen after it drops out of the live list.
  const [picked, setPicked] = useState<ViewWindow | null>(null);
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(0.25);

  useEffect(() => {
    if (!playing) return;
    const id = setInterval(
      () => setFrame((f) => (f + 1) % FRAMES_PER_WINDOW),
      1000 / (MODEL_FPS * speed)
    );
    return () => clearInterval(id);
  }, [playing, speed]);

  const fallback = follow ? windows[windows.length - 1] : windows[0];
  const current = picked ? (windows.find((w) => w.key === picked.key) ?? picked) : fallback;
  // Live: newest on top. Recording: in time order.
  const listed = follow ? [...windows].reverse() : windows;

  // Pausing or stepping also holds the window, so live updates cannot swap it out.
  const hold = () => {
    setPlaying(false);
    if (current) setPicked(current);
  };
  const showFrame = (i: number) => {
    hold();
    setFrame((i + FRAMES_PER_WINDOW) % FRAMES_PER_WINDOW);
  };

  return (
    <section className={styles.view} aria-label={title}>
      <div className={styles.head}>
        <div>
          <h2>{title}</h2>
          <p className={styles.sub}>
            The exact 112×112 pictures given to the model, {FRAMES_PER_WINDOW} per window, oldest on the left.
            Neighbouring windows share frames.
          </p>
        </div>
        <div className={styles.actions}>
          {follow && picked && (
            <button type="button" className="btn btn-sm" onClick={() => setPicked(null)}>
              Follow latest
            </button>
          )}
          {onTogglePause && (
            <button type="button" className="btn btn-sm" onClick={onTogglePause}>
              {paused ? <Play aria-hidden="true" /> : <Pause aria-hidden="true" />}
              {paused ? "Resume updates" : "Pause updates"}
            </button>
          )}
        </div>
      </div>

      {!current ? (
        <p className={styles.sub}>{emptyMessage}</p>
      ) : (
        <>
          <div className={styles.top}>
            <div className={styles.player}>
              <figure>
                <Frame url={current.url} index={frame} className={styles.big} />
                <figcaption className="mono">
                  {current.title} · frame {frame + 1}/{FRAMES_PER_WINDOW}
                </figcaption>
              </figure>
              <div className={styles.controls}>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => showFrame(frame - 1)}
                  aria-label="Previous frame"
                  title="Previous frame"
                >
                  <SkipBack aria-hidden="true" />
                </button>
                <button
                  type="button"
                  className="btn btn-sm btn-primary"
                  onClick={() => (playing ? hold() : setPlaying(true))}
                >
                  {playing ? <Pause aria-hidden="true" /> : <Play aria-hidden="true" />}
                  {playing ? "Pause" : "Play"}
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => showFrame(frame + 1)}
                  aria-label="Next frame"
                  title="Next frame"
                >
                  <SkipForward aria-hidden="true" />
                </button>
              </div>
              <label className={styles.speed}>
                Speed
                <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
                  {SPEEDS.map((s) => (
                    <option key={s.value} value={s.value}>
                      {s.label}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            <div>
              <p className={`${styles.score} mono`}>
                Raw {current.rawPct.toFixed(1)}%
                {current.smoothedPct != null && ` · Smoothed ${current.smoothedPct.toFixed(1)}%`} · Threshold{" "}
                {current.threshold}%
              </p>
              {current.tags.map((t) => (
                <span key={t} className={styles.tag}>
                  {t}
                </span>
              ))}
              <div className={styles.grid}>
                {Array.from({ length: FRAMES_PER_WINDOW }, (_, i) => (
                  <button
                    key={i}
                    type="button"
                    className={styles.thumb}
                    onClick={() => showFrame(i)}
                    title={`Show frame ${i + 1} large`}
                  >
                    <Frame
                      url={current.url}
                      index={i}
                      className={`${styles.cell} ${i === frame ? styles.cellOn : ""}`}
                    />
                    <span className="mono">{i + 1}</span>
                  </button>
                ))}
              </div>
            </div>
          </div>

          <h3 className={styles.listTitle}>
            {follow ? "Recent windows" : "All windows"} ({windows.length})
          </h3>
          <ul className={styles.list}>
            {listed.map((w) => (
              <li key={w.key}>
                <button
                  type="button"
                  className={`${styles.row} ${w.key === current.key ? styles.rowOn : ""}`}
                  onClick={() => setPicked(w)}
                  aria-pressed={w.key === current.key}
                >
                  <span className={`${styles.rowHead} mono`}>
                    <span>{w.title}</span>
                    <span className={w.rawPct >= w.threshold ? styles.hot : ""}>
                      Raw {w.rawPct.toFixed(1)}%
                    </span>
                    {w.tags.length > 0 && <span className={styles.rowTags}>{w.tags.join(" · ")}</span>}
                  </span>
                  <span className={styles.stripScroll}>
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      className={styles.strip}
                      src={w.url}
                      alt={`All ${FRAMES_PER_WINDOW} frames, ${w.title}`}
                      loading={follow ? "eager" : "lazy"}
                      width={1792}
                      height={112}
                    />
                  </span>
                </button>
              </li>
            ))}
          </ul>
        </>
      )}
    </section>
  );
}
