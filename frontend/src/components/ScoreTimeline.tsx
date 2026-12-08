"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import type { Interval, Sample, TestEvent } from "@/lib/tests";
import { fmtTime } from "@/lib/tests";
import styles from "./ScoreTimeline.module.css";

type Props = {
  samples: Sample[];
  duration: number;
  alert: number;
  spike: number;
  groundTruth: Interval[];
  events: TestEvent[];
  /** Playback position of the video, if one is linked. */
  cursor?: number | null;
  onSeek?: (t: number) => void;
};

// Drawn at the width it is shown at (measured), so 1 SVG unit = 1 CSS pixel
// and the text sizes below are real pixel sizes.
const L = 92; // room for the lane labels
const R = 20;
const T = 18;
const PH = 230; // plot height
const LANE = 22;
const GAP = 8;

/** Spans where a predicate holds for consecutive windows (each window ~ its own 0.5 s). */
function spans(samples: Sample[], ok: (s: Sample) => boolean): Interval[] {
  const out: Interval[] = [];
  samples.forEach((s, i) => {
    if (!ok(s)) return;
    const half = i > 0 ? (s.time_sec - samples[i - 1].time_sec) / 2 : 0.27;
    const start = Math.max(0, s.time_sec - half);
    const end = s.time_sec + half;
    const last = out[out.length - 1];
    if (last && start <= last.end + 0.01) last.end = end;
    else out.push({ start, end });
  });
  return out;
}

export default function ScoreTimeline({ samples, duration, alert, spike, groundTruth, events, cursor, onSeek }: Props) {
  const ref = useRef<SVGSVGElement | null>(null);
  const box = useRef<HTMLDivElement | null>(null);
  const [W, setW] = useState(1200);
  const [hover, setHover] = useState<Sample | null>(null);
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setW(Math.max(480, Math.round(e.contentRect.width))));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const PW = W - L - R;
  const span = Math.max(duration || 0, samples.at(-1)?.time_sec ?? 0, 1);
  const x = (t: number) => L + (Math.min(Math.max(t, 0), span) / span) * PW;
  const y = (v: number) => T + (1 - v) * PH;
  const lanes = { gt: T + PH + 26, alerts: T + PH + 26 + LANE + GAP, unusable: T + PH + 26 + 2 * (LANE + GAP) };
  const H = lanes.unusable + LANE + 36;

  const path = (key: "raw_score" | "smoothed_avg") =>
    samples.map((s, i) => `${i ? "L" : "M"}${x(s.time_sec).toFixed(1)} ${y(s[key]).toFixed(1)}`).join(" ");
  const unusable = useMemo(() => spans(samples, (s) => !s.suitable_for_model || s.global_motion), [samples]);
  const ticks = useMemo(() => {
    const maxTicks = Math.max(4, Math.floor(PW / 90));
    const step = [1, 2, 5, 10, 15, 30, 60, 120, 300].find((st) => span / st <= maxTicks) ?? 600;
    return Array.from({ length: Math.floor(span / step) + 1 }, (_, i) => i * step);
  }, [span, PW]);

  const pick = (clientX: number) => {
    const svg = ref.current;
    if (!svg || !samples.length) return null;
    const rect = svg.getBoundingClientRect();
    const t = ((clientX - rect.left) / rect.width * W - L) / PW * span;
    let best = samples[0];
    for (const s of samples) if (Math.abs(s.time_sec - t) < Math.abs(best.time_sec - t)) best = s;
    return { t: Math.min(Math.max(t, 0), span), s: best };
  };

  const tipLeft = hover ? Math.min(Math.max((x(hover.time_sec) / W) * 100, 12), 82) : 0;

  return (
    <div className={styles.wrap} ref={box}>
      <ul className={styles.legend}>
        <li><span className={styles.swSmooth} /> Smoothed score (last 4 windows)</li>
        <li><span className={styles.swRaw} /> Raw score per window</li>
        <li><span className={styles.swSpike} /> Spike threshold {Math.round(spike * 100)}%</li>
        <li><span className={styles.swAlert} /> Alert threshold {Math.round(alert * 100)}%</li>
      </ul>
      <svg
        ref={ref}
        viewBox={`0 0 ${W} ${H}`}
        className={styles.svg}
        role="img"
        aria-label="Danger score over the video, with ground truth, alerts and unusable footage"
        onMouseMove={(e) => setHover(pick(e.clientX)?.s ?? null)}
        onMouseLeave={() => setHover(null)}
        onClick={(e) => {
          const p = pick(e.clientX);
          if (p && onSeek) onSeek(p.t);
        }}
        style={{ cursor: onSeek ? "pointer" : "default" }}
      >
        {[0, 0.25, 0.5, 0.75, 1].map((v) => (
          <g key={v}>
            <line x1={L} x2={W - R} y1={y(v)} y2={y(v)} className={v === 0 ? styles.axis : styles.grid} />
            <text x={L - 10} y={y(v) + 4} textAnchor="end" className={styles.tick}>{v * 100}%</text>
          </g>
        ))}
        {groundTruth.map((g, i) => (
          <rect key={`gtb${i}`} x={x(g.start)} y={T} width={Math.max(1, x(g.end) - x(g.start))} height={PH} className={styles.gtBand} />
        ))}
        <line x1={L} x2={W - R} y1={y(spike)} y2={y(spike)} className={styles.spikeLine} />
        <line x1={L} x2={W - R} y1={y(alert)} y2={y(alert)} className={styles.alertLine} />
        <path d={path("raw_score")} className={styles.raw} />
        <path d={path("smoothed_avg")} className={styles.smooth} />

        {/* lanes */}
        <text x={L - 10} y={lanes.gt + 15} textAnchor="end" className={styles.laneLabel}>Violent</text>
        <rect x={L} y={lanes.gt} width={PW} height={LANE} rx={3} className={styles.laneBg} />
        {groundTruth.map((g, i) => (
          <rect key={`gt${i}`} x={x(g.start)} y={lanes.gt} width={Math.max(2, x(g.end) - x(g.start))} height={LANE} rx={3} className={styles.gt}>
            <title>{`Ground truth: violent ${fmtTime(g.start)}–${fmtTime(g.end)}`}</title>
          </rect>
        ))}
        <text x={L - 10} y={lanes.alerts + 15} textAnchor="end" className={styles.laneLabel}>Alerts</text>
        <rect x={L} y={lanes.alerts} width={PW} height={LANE} rx={3} className={styles.laneBg} />
        {events.map((ev, i) => (
          <rect key={`ev${i}`} x={x(ev.start_sec)} y={lanes.alerts} width={Math.max(2, x(ev.end_sec) - x(ev.start_sec))} height={LANE} rx={3} className={styles.ev}>
            <title>{`Alert ${i + 1} (${ev.trigger}): ${fmtTime(ev.start_sec)}–${fmtTime(ev.end_sec)}, peak ${Math.round(ev.peak_score * 100)}%`}</title>
          </rect>
        ))}
        <text x={L - 10} y={lanes.unusable + 15} textAnchor="end" className={styles.laneLabel}>Unusable</text>
        <rect x={L} y={lanes.unusable} width={PW} height={LANE} rx={3} className={styles.laneBg} />
        {unusable.map((u, i) => (
          <rect key={`u${i}`} x={x(u.start)} y={lanes.unusable} width={Math.max(1, x(u.end) - x(u.start))} height={LANE} className={styles.unusable}>
            <title>{`${fmtTime(u.start)}–${fmtTime(u.end)}: people too small in frame or camera shake; cannot start an alert`}</title>
          </rect>
        ))}

        {ticks.map((t) => (
          <text key={t} x={x(t)} y={H - 10} textAnchor="middle" className={styles.tick}>{fmtTime(t).replace(/\.0$/, "")}</text>
        ))}
        {cursor != null && <line x1={x(cursor)} x2={x(cursor)} y1={T} y2={lanes.unusable + LANE} className={styles.cursor} />}
        {hover && (
          <>
            <line x1={x(hover.time_sec)} x2={x(hover.time_sec)} y1={T} y2={lanes.unusable + LANE} className={styles.hoverLine} />
            <circle cx={x(hover.time_sec)} cy={y(hover.smoothed_avg)} r={5} className={styles.hoverDot} />
          </>
        )}
      </svg>
      {hover && (
        <div className={styles.tip} style={{ left: `${tipLeft}%` }} role="status">
          <b className="mono">{fmtTime(hover.time_sec)}</b>
          <span>Raw <b className="mono">{Math.round(hover.raw_score * 100)}%</b> · Smoothed <b className="mono">{Math.round(hover.smoothed_avg * 100)}%</b></span>
          <span>
            {hover.triggered ? "Incident open" : "No incident"}
            {!hover.suitable_for_model ? " · people too small in frame" : ""}
            {hover.global_motion ? " · camera shake / light change" : ""}
          </span>
          {onSeek && <span className={styles.tipHint}>Click to play from here</span>}
        </div>
      )}
    </div>
  );
}
