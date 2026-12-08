"use client";

import { useState } from "react";
import { Microscope } from "lucide-react";
import {
  cropJumped,
  runFrameUrl,
  type CropNote,
  type Explanation,
  type RelBox,
  type WindowCrop,
} from "@/lib/models";
import styles from "./WindowInspector.module.css";

export type HeatMode = "off" | "for" | "against";
export type Layer = "layer3" | "layer4";
export type ExplainState = { status: "loading" } | { status: "error"; error: string } | { status: "ready"; data: Explanation };

type Tab = "crop" | "heat" | "frames" | "whatif";

const pct = (v: number, digits = 1) => `${(v * 100).toFixed(digits)}%`;
const signedPts = (v: number) => `${v >= 0 ? "+" : "−"}${Math.abs(v * 100).toFixed(1)} pts`;

type Props = {
  frames: number;
  frame: number;
  onFrame: (i: number) => void;
  crop?: WindowCrop;
  /** Undefined: this window cannot be explained (e.g. no longer stored). */
  explain?: ExplainState;
  onExplain?: () => void;
  heat: HeatMode;
  onHeat: (h: HeatMode) => void;
  layer: Layer;
  onLayer: (l: Layer) => void;
  /** Strip image of the frames as scored, for the 112×112 crop preview. */
  stripUrl: string;
};

export default function WindowInspector(props: Props) {
  const [tab, setTab] = useState<Tab>(props.crop ? "crop" : "heat");
  const ready = props.explain?.status === "ready" ? props.explain.data : null;

  const tabs: { id: Tab; label: string }[] = [
    { id: "crop", label: "How the crop was chosen" },
    { id: "heat", label: "Where it looked (Grad-CAM)" },
    { id: "frames", label: "Which frames mattered" },
    { id: "whatif", label: "What-if tests" },
  ];

  return (
    <section className={styles.box} aria-label="Dissect this window">
      <div className={styles.head}>
        <div>
          <h3>Dissect this window</h3>
          <p className={styles.sub}>
            Tools for asking <i>why</i> the model gave this score. The crop view is instant; the other three run
            the model again on these exact 16 frames (about 5 to 10 seconds the first time).
          </p>
        </div>
        {props.onExplain && (
          <button
            type="button"
            className="btn btn-sm btn-primary"
            onClick={props.onExplain}
            disabled={props.explain?.status === "loading" || Boolean(ready)}
          >
            <Microscope aria-hidden="true" />
            {props.explain?.status === "loading"
              ? "Looking inside…"
              : ready
                ? `Done in ${ready.elapsed_s}s`
                : "Look inside the model"}
          </button>
        )}
      </div>
      {props.explain?.status === "error" && <p className={styles.error}>{props.explain.error}</p>}

      <div className={styles.tabs} role="tablist">
        {tabs.map((t) => (
          <button
            key={t.id}
            type="button"
            role="tab"
            aria-selected={tab === t.id}
            className={tab === t.id ? styles.tabOn : styles.tab}
            onClick={() => setTab(t.id)}
          >
            {t.label}
          </button>
        ))}
      </div>

      <div className={styles.body}>
        {tab === "crop" &&
          (props.crop ? (
            <CropExplainer {...props} crop={props.crop} />
          ) : (
            <p className={styles.sub}>
              Crop details are recorded when a video is analysed (upload, evidence re-check or calibration), not for
              live cameras. Upload the clip to see them.
            </p>
          ))}
        {tab !== "crop" && !ready && (
          <p className={styles.sub}>
            {props.onExplain
              ? "Press “Look inside the model” to run these tests on this window."
              : "This window is no longer stored, so it cannot be re-run."}
          </p>
        )}
        {tab === "heat" && ready && <HeatPanel {...props} data={ready} />}
        {tab === "frames" && ready && <ImportancePanel {...props} data={ready} />}
        {tab === "whatif" && ready && <WhatIfPanel data={ready} />}
      </div>
    </section>
  );
}

// ---------------------------------------------------------------- crop

function explainCrop(note: CropNote, prev: CropNote | undefined): string[] {
  const out: string[] = [];
  const biggest = note.blobs[0];
  if (note.method === "center_crop") {
    if (note.first_frame) {
      out.push(
        "First frame after a start or gap: there is no previous frame to compare with, so no movement can be measured. The pipeline falls back to a fixed centre crop (the middle 70% of the picture)."
      );
    } else if (!biggest) {
      out.push(
        "Nothing changed between this frame and the previous one, so there was no moving area to follow. The pipeline falls back to a fixed centre crop: the middle 70% of the picture, whatever is there (often a wall or floor)."
      );
    } else {
      out.push(
        `The largest moving area covered only ${pct(biggest.area_frac, 3)} of the frame, below the 0.2% minimum, so it was treated as noise. The pipeline falls back to a fixed centre crop: the middle 70% of the picture, whatever is there (often a wall or floor). This is the usual reason for a sudden jump to an empty view.`
      );
    }
  } else if (note.method === "motion_crop") {
    const others = note.blobs.length - 1;
    out.push(
      `The crop follows the single largest moving area in this frame (${pct(biggest?.area_frac ?? 0, 2)} of the frame, outlined in amber), padded by 15% and made square.` +
        (others > 0
          ? ` ${others} other moving area${others > 1 ? "s were" : " was"} ignored (dashed). Every frame is decided on its own, so if something else moves more in one frame (a swinging rope, a door, a shadow, a flickering light), the crop jumps there.`
          : "")
    );
  }
  if (prev && cropJumped(prev, note)) {
    out.push(
      prev.method !== note.method
        ? `Jump: the previous frame used ${prev.method === "center_crop" ? "the centre crop" : "a motion crop"}; this one uses ${note.method === "center_crop" ? "the centre crop" : "a motion crop"}.`
        : "Jump: the largest moving area is now somewhere else than in the previous frame."
    );
  }
  out.push(
    note.method === "center_crop"
      ? "No subject was found, so this frame counts as poorly framed (it counts against opening an alert)."
      : note.suitable
      ? `Subject box covers ${pct(note.subject_area_frac)} of the frame: large enough (5% or more) to count as well framed.`
      : `Subject box covers ${pct(note.subject_area_frac)} of the frame: under the 5% needed to count as well framed, so this frame counts against opening an alert.`
  );
  if (note.global_motion) out.push("Most of the picture changed at once (camera shake or a lighting change), which blocks new alerts.");
  return out;
}

function Rect({ box, className, label }: { box: RelBox; className: string; label?: string }) {
  return (
    <g>
      <rect x={box[0]} y={box[1]} width={box[2]} height={box[3]} className={className} vectorEffect="non-scaling-stroke" />
      {label && (
        <text x={box[0] + 0.005} y={box[1] + 0.035} className={styles.svgLabel}>
          {label}
        </text>
      )}
    </g>
  );
}

function CropExplainer({ crop, frame, onFrame, stripUrl, frames }: Props & { crop: WindowCrop }) {
  const [mask, setMask] = useState(false);
  const [trail, setTrail] = useState(true);
  const note = crop.notes[frame];
  const prev = frame > 0 ? crop.notes[frame - 1] : undefined;
  if (!note) return null;

  return (
    <div>
      <div className={styles.cropTop}>
        <figure className={styles.full}>
          <div className={styles.fullFrame}>
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={runFrameUrl(crop.runId, note.frame, "frames", crop.base)} alt={`Whole camera frame ${note.frame}`} />
            {mask && note.has_mask && (
              // eslint-disable-next-line @next/next/no-img-element
              <img
                className={styles.mask}
                src={runFrameUrl(crop.runId, note.frame, "masks", crop.base)}
                alt="Motion mask: white where the picture changed"
              />
            )}
            <svg viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden="true">
              {trail &&
                crop.notes.map((n, i) =>
                  i === frame ? null : <Rect key={i} box={n.crop} className={styles.trail} />
                )}
              {note.blobs.slice(1).map((b, i) => (
                <Rect key={i} box={b.box} className={b.big_enough ? styles.blobOther : styles.blobTiny} />
              ))}
              {note.blobs[0] && (
                <Rect box={note.blobs[0].box} className={note.blobs[0].big_enough ? styles.blobMain : styles.blobTiny} />
              )}
              <Rect box={note.crop} className={styles.cropBox} label="crop" />
            </svg>
          </div>
          <figcaption>
            Whole frame {note.frame} at {note.t.toFixed(2)}s (shown small). Blue square: what was cut out and shrunk
            to 112×112.
          </figcaption>
        </figure>
        <div className={styles.cropSide}>
          <div
            className={styles.cropOut}
            role="img"
            aria-label="The 112 by 112 crop the model saw"
            style={{
              backgroundImage: `url("${stripUrl}")`,
              backgroundPosition: `${(frame * 100) / (frames - 1)}% 0`,
            }}
          />
          <p className={styles.caption}>What the model got</p>
          <label className={styles.check}>
            <input type="checkbox" checked={mask} onChange={(e) => setMask(e.target.checked)} /> Motion mask
          </label>
          <label className={styles.check}>
            <input type="checkbox" checked={trail} onChange={(e) => setTrail(e.target.checked)} /> Crops of the
            other 15 frames
          </label>
        </div>
      </div>

      <ul className={styles.legend} aria-label="Legend">
        <li><span className={`${styles.key} ${styles.keyCrop}`} /> Crop square</li>
        <li><span className={`${styles.key} ${styles.keyMain}`} /> Largest moving area (followed)</li>
        <li><span className={`${styles.key} ${styles.keyOther}`} /> Other moving areas (ignored)</li>
        <li><span className={`${styles.key} ${styles.keyTiny}`} /> Too small to count (under 0.2%)</li>
        {trail && <li><span className={`${styles.key} ${styles.keyTrail}`} /> Crops of other frames in this window</li>}
      </ul>

      <div className={styles.reading}>
        {explainCrop(note, prev).map((line, i) => (
          <p key={i}>{line}</p>
        ))}
      </div>

      <h4 className={styles.h4}>Crop path through the window</h4>
      <div className={styles.path} role="list">
        {crop.notes.map((n, i) => {
          const jump = i > 0 && cropJumped(crop.notes[i - 1], n);
          return (
            <button
              key={i}
              type="button"
              role="listitem"
              className={`${styles.step} ${i === frame ? styles.stepOn : ""} ${n.method === "center_crop" ? styles.stepCentre : ""}`}
              onClick={() => onFrame(i)}
              title={`Frame ${i + 1}: ${n.method === "center_crop" ? "centre crop (no usable motion)" : "followed motion"}${jump ? ", jumped" : ""}`}
            >
              {jump && <span className={styles.jump} aria-label="jump">↯</span>}
              <span className="mono">{i + 1}</span>
              <span className={styles.stepKind}>{n.method === "center_crop" ? "centre" : "motion"}</span>
            </button>
          );
        })}
      </div>
      <p className={styles.sub}>
        ↯ marks a frame where the crop moved somewhere clearly different. Several jumps inside one second means the
        model saw a cut-up clip of different places, which it was never trained to make sense of.
      </p>
    </div>
  );
}

// ---------------------------------------------------------------- Grad-CAM

function HeatPanel({ data, heat, onHeat, layer, onLayer, frame, onFrame, frames }: Props & { data: Explanation }) {
  const g = data.gradcam[layer];
  const mode: HeatMode = heat === "off" ? "for" : heat;
  const per = mode === "for" ? g.for_per_frame : g.against_per_frame;
  const url = mode === "for" ? g.for_url : g.against_url;
  const top = Math.max(...per, 1e-6);

  return (
    <div>
      <div className={styles.reading}>
        <p>
          <b>Grad-CAM</b> (gradient-weighted class activation mapping) asks: if a feature inside the network got a
          little stronger, would the &ldquo;dangerous&rdquo; score go up or down? It weights each of the layer&rsquo;s
          feature maps by that answer and adds them up. Tinted areas are where the features that moved the score sit.
        </p>
        <p>
          <b className={styles.inkRed}>Red</b>: pushed towards dangerous. <b className={styles.inkBlue}>Blue</b>:
          pushed towards normal. Strength is relative to the strongest spot in this window. It shows{" "}
          <i>where</i>, not <i>what</i>: a red patch on a wall means something about that patch (often its movement
          or edges) raised the score.
        </p>
      </div>
      <div className={styles.controlsRow}>
        <div className={styles.segment} role="radiogroup" aria-label="Direction">
          {(["for", "against"] as const).map((m) => (
            <button key={m} type="button" role="radio" aria-checked={mode === m} className={mode === m ? styles.segOn : ""} onClick={() => onHeat(m)}>
              {m === "for" ? "Towards dangerous" : "Towards normal"}
            </button>
          ))}
        </div>
        <div className={styles.segment} role="radiogroup" aria-label="Layer">
          {(["layer3", "layer4"] as const).map((l) => (
            <button key={l} type="button" role="radio" aria-checked={layer === l} className={layer === l ? styles.segOn : ""} onClick={() => onLayer(l)}>
              {l === "layer4" ? `Layer 4 · ${data.gradcam.layer4.grid}` : `Layer 3 · ${data.gradcam.layer3.grid}`}
            </button>
          ))}
        </div>
        <label className={styles.check}>
          <input type="checkbox" checked={heat !== "off"} onChange={(e) => onHeat(e.target.checked ? mode : "off")} /> Show
          on the big player
        </label>
      </div>
      <p className={styles.sub}>
        Layer 3 (default) has 4 time slots × 14 × 14 cells, so its map changes every 4 frames. Layer 4 is the last
        layer before the decision, closest to what decided the score, but has only 2 × 7 × 7 cells: blurry, and it
        changes only every 8 frames.
      </p>
      <div className={styles.heatGrid}>
        {Array.from({ length: frames }, (_, i) => (
          <button key={i} type="button" className={styles.heatCell} onClick={() => onFrame(i)} title={`Frame ${i + 1}`}>
            <div
              className={`${styles.heatImg} ${i === frame ? styles.heatOn : ""}`}
              style={{ backgroundImage: `url("${url}")`, backgroundPosition: `${(i * 100) / (frames - 1)}% 0` }}
            />
            <span className={styles.meter} aria-hidden="true">
              <span className={mode === "for" ? styles.meterRed : styles.meterBlue} style={{ width: `${(per[i] / top) * 100}%` }} />
            </span>
            <span className="mono">{i + 1}</span>
          </button>
        ))}
      </div>
      <p className={styles.sub}>Bar under each frame: how much of that frame is tinted, relative to the most tinted frame.</p>
    </div>
  );
}

// ---------------------------------------------------------------- frame importance

function ImportancePanel({ data, frame, onFrame }: Props & { data: Explanation }) {
  const [hover, setHover] = useState<number | null>(null);
  const items = data.importance;
  const maxAbs = Math.max(0.02, ...items.map((d) => Math.abs(d.drop)));
  const W = 640, H = 220, padL = 84, padB = 26, padT = 12;
  const plotH = H - padB - padT;
  const zeroY = padT + plotH / 2;
  const bw = (W - padL - 8) / items.length;
  const y = (v: number) => zeroY - (v / maxAbs) * (plotH / 2);
  const top = [...items].sort((a, b) => b.drop - a.drop)[0];
  const shown = hover ?? frame;
  const d = items[shown];

  return (
    <div>
      <div className={styles.reading}>
        <p>
          <b>Temporal occlusion.</b> For each frame, we replace it with the frame before it, so nothing moves at that
          instant, and score the window again. If the score drops a lot, the movement at that moment was evidence the
          model used. Original score: <b className="mono">{pct(data.score)}</b>.
        </p>
        <p>
          {top && top.drop > 0.05
            ? `Biggest effect: frame ${top.frame}. Freezing it lowers the score by ${(top.drop * 100).toFixed(1)} points.`
            : "No single frame matters much: the evidence is spread over the whole second."}
        </p>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className={styles.chart} role="img" aria-label="Score drop when each frame is frozen">
        {[-maxAbs, 0, maxAbs].map((v) => (
          <g key={v}>
            <line x1={padL} x2={W - 4} y1={y(v)} y2={y(v)} className={v === 0 ? styles.axis : styles.gridLine} />
            <text x={padL - 6} y={y(v) + 4} className={styles.tick} textAnchor="end">
              {v === 0 ? "no change" : `${Math.round(Math.abs(v) * 100)} pts ${v > 0 ? "lower" : "higher"}`}
            </text>
          </g>
        ))}
        {items.map((it, i) => {
          const x = padL + i * bw + 2;
          const y0 = Math.min(zeroY, y(it.drop));
          const h = Math.max(1, Math.abs(y(it.drop) - zeroY));
          return (
            <g
              key={i}
              onMouseEnter={() => setHover(i)}
              onMouseLeave={() => setHover(null)}
              onClick={() => onFrame(i)}
              className={styles.barHit}
            >
              <rect x={padL + i * bw} y={padT} width={bw} height={plotH} fill="transparent" />
              <rect x={x} y={y0} width={bw - 4} height={h} rx={3} className={it.drop >= 0 ? styles.barRed : styles.barBlue} opacity={i === frame || hover === i ? 1 : 0.75} />
              <text x={x + (bw - 4) / 2} y={H - 8} textAnchor="middle" className={i === frame ? styles.tickOn : styles.tick}>
                {i + 1}
              </text>
            </g>
          );
        })}
      </svg>
      <p className={`${styles.sub} mono`} aria-live="polite">
        Frame {d.frame}: frozen → score {pct(d.score)} ({d.drop >= 0 ? "down" : "up"} {(Math.abs(d.drop) * 100).toFixed(1)} pts)
      </p>
      <p className={styles.sub}>
        Bars above the line (red): freezing that frame lowered the score, so its movement pushed the score up. Below (blue):
        freezing that frame <i>raised</i> the score, so its movement looked normal to the model. Click a bar to see that frame.
      </p>
    </div>
  );
}

// ---------------------------------------------------------------- what-if

function verdicts(data: Explanation): string[] {
  const p = (id: string) => data.probes.find((x) => x.id === id);
  const out: string[] = [];
  const still = p("still"), rev = p("reversed"), mir = p("mirrored"), grey = p("grey"), slow = p("slow");
  if (still) {
    out.push(
      still.score < data.score * 0.5
        ? "Movement is the main evidence: with everything frozen the score collapses."
        : "The score survives with no movement at all, so the model is partly reacting to how the scene looks (people, layout, lighting), not to what happens."
    );
  }
  if (rev && Math.abs(rev.change) > 0.2) out.push("Direction of movement matters: the same frames backwards score very differently.");
  if (slow && slow.change < -0.2) out.push("Speed matters: slowed-down movement scores much lower.");
  if (mir && Math.abs(mir.change) > 0.15) out.push("Warning sign: a mirror image changes the score a lot. Something position-specific is involved.");
  if (grey && Math.abs(grey.change) > 0.15) out.push(`Colour carries part of the score: removing it moves the score ${grey.change < 0 ? "down" : "up"} by ${Math.abs(grey.change * 100).toFixed(0)} points.`);
  return out;
}

function WhatIfPanel({ data }: { data: Explanation }) {
  return (
    <div>
      <div className={styles.reading}>
        <p>
          Each test edits the 16 frames in one way and scores them again with the same model. Comparing with the
          original score (<b className="mono">{pct(data.score)}</b>, marked ▏) shows what the score depends on. These
          are <b>ablation</b> tests: remove one ingredient, see what breaks.
        </p>
        {verdicts(data).map((v, i) => (
          <p key={i}>
            <b>→</b> {v}
          </p>
        ))}
      </div>
      <table className={styles.probes}>
        <thead>
          <tr>
            <th>Test</th>
            <th>Score</th>
            <th className={styles.barCol}>0% ———— 100%</th>
            <th>Change</th>
          </tr>
        </thead>
        <tbody>
          {data.probes.map((pr) => (
            <tr key={pr.id}>
              <td>
                <b>{pr.label}</b>
                <span className={styles.desc}>{pr.description}</span>
              </td>
              <td className="mono">{pct(pr.score)}</td>
              <td className={styles.barCol}>
                <span className={styles.track}>
                  <span className={styles.fill} style={{ width: `${pr.score * 100}%` }} />
                  <span className={styles.mark} style={{ left: `${data.score * 100}%` }} />
                </span>
              </td>
              <td className={`mono ${pr.change < -0.05 ? styles.down : pr.change > 0.05 ? styles.up : ""}`}>{signedPts(pr.change)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
