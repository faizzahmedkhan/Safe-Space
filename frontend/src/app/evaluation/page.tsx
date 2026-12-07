"use client";

import { useEffect, useMemo, useState } from "react";
import AppBar from "@/components/AppBar";
import { evalThumbUrl, fetchEvaluation, type EvalRow, type EvaluationData } from "@/lib/models";
import { breakdown, cellOf, confusion, histogram, metrics, roc, type Cell, type GroupStat } from "@/lib/evalMath";
import styles from "./page.module.css";

/** Models with held-out scores (see evaluation.py). */
const MODELS = [
  { id: "crowd", label: "New crowd model (R8)" },
  { id: "v3", label: "Old model (v3)" },
];

const pct = (v: number, d = 1) => (Number.isFinite(v) ? `${(v * 100).toFixed(d)}%` : "—");

const CELLS: Record<Cell, { name: string; plain: string; actual: string; predicted: string }> = {
  tp: { name: "True positive", plain: "Caught", actual: "Dangerous", predicted: "Dangerous" },
  fn: { name: "False negative", plain: "Missed", actual: "Dangerous", predicted: "Normal" },
  fp: { name: "False positive", plain: "False alarm", actual: "Normal", predicted: "Dangerous" },
  tn: { name: "True negative", plain: "Correctly quiet", actual: "Normal", predicted: "Normal" },
};

export default function EvaluationPage() {
  const [data, setData] = useState<Record<string, EvaluationData | null>>({});
  const [error, setError] = useState<string | null>(null);
  const [modelId, setModelId] = useState("crowd");
  const [setId, setSetId] = useState("test");
  const [thr, setThr] = useState<number | null>(null);
  const [cell, setCell] = useState<Cell | null>("fp");

  useEffect(() => {
    const ctrl = new AbortController();
    for (const m of MODELS) {
      fetchEvaluation(m.id, ctrl.signal)
        .then((d) => setData((old) => ({ ...old, [m.id]: d })))
        .catch((e) => {
          if (ctrl.signal.aborted) return;
          setData((old) => ({ ...old, [m.id]: null }));
          if (m.id === "crowd") setError(e instanceof Error ? e.message : "Could not load evaluation data.");
        });
    }
    return () => ctrl.abort();
  }, []);

  const d = data[modelId];
  const threshold = thr ?? d?.alert_threshold ?? 0.5;
  const rows = useMemo(() => (d ? d.rows.filter((r) => r[0] === setId) : []), [d, setId]);
  const c = useMemo(() => confusion(rows, threshold), [rows, threshold]);
  const m = metrics(c);
  const curve = useMemo(() => roc(rows), [rows]);
  const hist = useMemo(() => histogram(rows), [rows]);
  const bySource = useMemo(() => breakdown(rows, threshold, (r) => r[4]), [rows, threshold]);
  const byBin = useMemo(() => breakdown(rows, threshold, (r) => r[3]), [rows, threshold]);

  return (
    <>
      <AppBar active="evaluation" />
      <div className="gutter">
        <main className={`${styles.main} wrap`}>
          <header>
            <h1 className={styles.title}>How good is the model? (evaluation)</h1>
            <p className={styles.lede}>
              Every number here comes from clips the model was <b>never trained on</b> (the held-out validation and
              test sets of training run R8), each labelled dangerous or normal by a person. Move the threshold to see
              the trade-off between catching fights and raising false alarms.
            </p>
          </header>

          {error && <p className={styles.error}>{error}</p>}

          <section className={`${styles.card} ${styles.controls}`} aria-label="Filters">
            <div className={styles.segment} role="radiogroup" aria-label="Model">
              {MODELS.map((x) => (
                <button
                  key={x.id}
                  type="button"
                  role="radio"
                  aria-checked={modelId === x.id}
                  className={modelId === x.id ? styles.segOn : ""}
                  disabled={data[x.id] === null}
                  onClick={() => {
                    setModelId(x.id);
                    setThr(null);
                  }}
                >
                  {x.label}
                </button>
              ))}
            </div>
            <label className={styles.field}>
              <span>Clips</span>
              <select value={setId} onChange={(e) => setSetId(e.target.value)}>
                {(d?.sets ?? []).map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.label}
                  </option>
                ))}
              </select>
            </label>
            <label className={`${styles.field} ${styles.slider}`}>
              <span>
                Threshold <b className="mono">{pct(threshold, 0)}</b>: a clip counts as &ldquo;dangerous&rdquo; when
                its score is at least this
              </span>
              <input
                type="range"
                min={0.05}
                max={0.99}
                step={0.01}
                value={threshold}
                onChange={(e) => setThr(Number(e.target.value))}
              />
            </label>
            {d && thr != null && thr !== d.alert_threshold && (
              <button type="button" className="btn btn-sm" onClick={() => setThr(null)}>
                Reset to the app&rsquo;s {pct(d.alert_threshold, 0)}
              </button>
            )}
          </section>

          {!d ? (
            <p className={styles.lede}>{d === null ? "No evaluation data for this model." : "Loading…"}</p>
          ) : (
            <>
              <div className={styles.twoCol}>
                <section className={styles.card} aria-labelledby="cm">
                  <h2 id="cm">Confusion matrix</h2>
                  <p className={styles.sub}>
                    Every clip lands in one of four boxes: what it really was (rows) against what the model said
                    (columns). The diagonal is right; the other two boxes are the two kinds of mistake. Click a box
                    to see its clips.
                  </p>
                  <Matrix c={c} selected={cell} onSelect={setCell} />
                </section>
                <section className={styles.card} aria-labelledby="mt">
                  <h2 id="mt">Scores from those four boxes</h2>
                  <MetricTiles m={m} />
                </section>
              </div>

              {cell && (
                <Examples
                  rows={rows}
                  cell={cell}
                  thr={threshold}
                  bins={d.bins}
                  thumbnails={d.thumbnails}
                />
              )}

              <div className={styles.twoCol}>
                <section className={styles.card} aria-labelledby="hist">
                  <h2 id="hist">Score distribution</h2>
                  <p className={styles.sub}>
                    How many clips got each score, split by their true label. A perfect model would put all red on the
                    right and all blue on the left. Where they overlap, no threshold can be right for both: red left
                    of the line are misses, blue right of it are false alarms.
                  </p>
                  <Histogram bins={hist} thr={threshold} />
                </section>
                <section className={styles.card} aria-labelledby="roc">
                  <h2 id="roc">ROC curve · AUC {curve.auc.toFixed(3)}</h2>
                  <p className={styles.sub}>
                    Each point is one threshold: how many fights it catches (up) against how many normal clips it
                    wrongly flags (right). Top-left is perfect; the diagonal is guessing. <b>AUC</b> (area under the
                    curve) is the chance that a random dangerous clip scores higher than a random normal one:{" "}
                    {pct(curve.auc)} here. The dot is your current threshold.
                  </p>
                  <Roc points={curve.points} at={{ fpr: m.fpr, tpr: m.recall }} />
                </section>
              </div>

              <div className={styles.twoCol}>
                <section className={styles.card} aria-labelledby="src">
                  <h2 id="src">By dataset</h2>
                  <p className={styles.sub}>
                    The same two error rates per source dataset. Weak spots (recall under 60% or false-alarm rate over
                    30%) are flagged.
                  </p>
                  <Breakdown stats={bySource} label={(k) => k} />
                </section>
                <section className={styles.card} aria-labelledby="bin">
                  <h2 id="bin">By crowd size</h2>
                  <p className={styles.sub}>
                    Clips grouped by how many people a person-detector counted. The crowd model was retrained
                    specifically to stop calling busy, peaceful scenes dangerous.
                  </p>
                  <Breakdown stats={byBin} label={(k) => d.bins[k] ?? k} />
                </section>
              </div>

              <Compare data={data} setId={setId} />
            </>
          )}
        </main>
      </div>
    </>
  );
}

// ---------------------------------------------------------------- matrix

function Matrix({ c, selected, onSelect }: { c: ReturnType<typeof confusion>; selected: Cell | null; onSelect: (x: Cell) => void }) {
  const box = (k: Cell, total: number) => (
    <button
      type="button"
      className={`${styles.mCell} ${k === "tp" || k === "tn" ? styles.mRight : styles.mWrong} ${selected === k ? styles.mOn : ""}`}
      onClick={() => onSelect(k)}
      aria-pressed={selected === k}
    >
      <span className={styles.mCount}>{c[k]}</span>
      <span className={styles.mPlain}>{CELLS[k].plain}</span>
      <span className={styles.mName}>
        {CELLS[k].name} · {pct(c[k] / total, 0)} of row
      </span>
    </button>
  );
  const pos = c.tp + c.fn;
  const neg = c.fp + c.tn;
  return (
    <div className={styles.matrix}>
      <span />
      <span className={styles.mHead}>Model said dangerous</span>
      <span className={styles.mHead}>Model said normal</span>
      <span className={styles.mSide}>Really dangerous ({pos})</span>
      {box("tp", pos)}
      {box("fn", pos)}
      <span className={styles.mSide}>Really normal ({neg})</span>
      {box("fp", neg)}
      {box("tn", neg)}
    </div>
  );
}

function MetricTiles({ m }: { m: ReturnType<typeof metrics> }) {
  const tiles = [
    { name: "Recall (sensitivity)", v: m.recall, f: "caught ÷ all really dangerous", plain: "Of the real fights, how many it caught." },
    { name: "False-positive rate", v: m.fpr, f: "false alarms ÷ all really normal", plain: "Of the normal clips, how many it wrongly flagged. Lower is better." },
    { name: "Precision", v: m.precision, f: "caught ÷ all it called dangerous", plain: "When it raises an alarm, how often it is right." },
    { name: "F1 score", v: m.f1, f: "2 × precision × recall ÷ (precision + recall)", plain: "One number balancing precision and recall for the dangerous class." },
    { name: "Macro-F1", v: m.macroF1, f: "average of F1 for dangerous and F1 for normal", plain: "Treats both classes equally; the number used to choose R8." },
    { name: "Accuracy", v: m.accuracy, f: "right ÷ all clips", plain: "Easily misleading when one class is much bigger than the other." },
  ];
  return (
    <dl className={styles.tiles}>
      {tiles.map((t) => (
        <div key={t.name} className={styles.tile}>
          <dt>{t.name}</dt>
          <dd className={styles.tileValue}>{pct(t.v)}</dd>
          <dd className={styles.tilePlain}>{t.plain}</dd>
          <dd className={`${styles.tileFormula} mono`}>{t.f}</dd>
        </div>
      ))}
    </dl>
  );
}

// ---------------------------------------------------------------- examples

function Examples({
  rows,
  cell,
  thr,
  bins,
  thumbnails,
}: {
  rows: EvalRow[];
  cell: Cell;
  thr: number;
  bins: Record<string, string>;
  thumbnails: boolean;
}) {
  const [limit, setLimit] = useState(24);
  // Mistakes: most confidently wrong first. Correct: most confident first.
  const picked = rows
    .filter((r) => cellOf(r, thr) === cell)
    .sort((a, b) => (cell === "fp" || cell === "tp" ? b[5] - a[5] : a[5] - b[5]));
  return (
    <section className={styles.card} aria-labelledby="ex">
      <h2 id="ex">
        {CELLS[cell].plain}: {CELLS[cell].name.toLowerCase()}s ({picked.length})
      </h2>
      <p className={styles.sub}>
        Really {CELLS[cell].actual.toLowerCase()}, model said {CELLS[cell].predicted.toLowerCase()}.{" "}
        {cell === "fp" || cell === "fn"
          ? "Sorted with the most confident mistakes first: these show what fools the model."
          : "Sorted with the most confident first."}{" "}
        One still per clip (the clips are about 3 seconds).
        {!thumbnails && " Stills are not available on this server (set SAFESPACE_EVAL_THUMBS to thumbs.zip)."}
      </p>
      <ul className={styles.exGrid}>
        {picked.slice(0, limit).map((r) => (
          <li key={r[1]} className={styles.ex}>
            {thumbnails && (
              // eslint-disable-next-line @next/next/no-img-element
              <img src={evalThumbUrl(r[1])} alt={`Clip ${r[1]}`} loading="lazy" />
            )}
            <span className={`${styles.exScore} mono`}>score {pct(r[5])}</span>
            <span className={styles.exMeta}>
              {r[4]} · {bins[r[3]]?.split(" (")[0] ?? r[3]}
            </span>
            <span className={`${styles.exId} mono`}>{r[1]}</span>
          </li>
        ))}
      </ul>
      {picked.length > limit && (
        <button type="button" className="btn btn-sm" onClick={() => setLimit((l) => l + 48)}>
          Show more ({picked.length - limit} left)
        </button>
      )}
    </section>
  );
}

// ---------------------------------------------------------------- charts

function Histogram({ bins, thr }: { bins: ReturnType<typeof histogram>; thr: number }) {
  const [hover, setHover] = useState<number | null>(null);
  const W = 520, H = 240, L = 40, B = 30, T = 10, R = 22;
  const pw = W - L - R, ph = H - B - T;
  const top = Math.max(1, ...bins.map((b) => Math.max(b.dangerous, b.normal)));
  const bw = pw / bins.length;
  const y = (v: number) => T + ph - (v / top) * ph;
  const hb = hover != null ? bins[hover] : null;
  return (
    <div className={styles.chartWrap}>
      <ul className={styles.legend}>
        <li><span className={styles.swRed} /> Really dangerous</li>
        <li><span className={styles.swBlue} /> Really normal</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} className={styles.chart} role="img" aria-label="Histogram of scores by true label">
        {[0, 0.5, 1].map((f) => (
          <g key={f}>
            <line x1={L} x2={W - R} y1={y(top * f)} y2={y(top * f)} className={f === 0 ? styles.axis : styles.grid} />
            <text x={L - 6} y={y(top * f) + 4} textAnchor="end" className={styles.tick}>{Math.round(top * f)}</text>
          </g>
        ))}
        {bins.map((b, i) => {
          const x = L + i * bw;
          const half = (bw - 4) / 2;
          return (
            <g key={i} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)}>
              <rect x={x} y={T} width={bw} height={ph} fill={hover === i ? "rgba(27,92,240,0.06)" : "transparent"} />
              <rect x={x + 1} y={y(b.dangerous)} width={half} height={Math.max(0, T + ph - y(b.dangerous))} rx={2} className={styles.red} />
              <rect x={x + 3 + half} y={y(b.normal)} width={half} height={Math.max(0, T + ph - y(b.normal))} rx={2} className={styles.blue} />
            </g>
          );
        })}
        {[0, 0.25, 0.5, 0.75, 1].map((v) => (
          <text key={v} x={L + v * pw} y={H - 10} textAnchor="middle" className={styles.tick}>{v * 100}%</text>
        ))}
        <line x1={L + thr * pw} x2={L + thr * pw} y1={T - 4} y2={T + ph} className={styles.thr} />
        <text x={L + thr * pw + 4} y={T + 8} className={styles.thrText}>threshold</text>
      </svg>
      <p className={`${styles.readout} mono`} aria-live="polite">
        {hb
          ? `Scores ${Math.round(hb.lo * 100)}–${Math.round(hb.hi * 100)}%: ${hb.dangerous} dangerous, ${hb.normal} normal`
          : "Hover a bar for counts"}
      </p>
    </div>
  );
}

function Roc({ points, at }: { points: { thr: number; fpr: number; tpr: number }[]; at: { fpr: number; tpr: number } }) {
  const [hover, setHover] = useState<{ thr: number; fpr: number; tpr: number } | null>(null);
  const S = 260, L = 40, B = 30, T = 10, R = 22;
  const W = L + S + R, H = T + S + B;
  const x = (v: number) => L + v * S;
  const y = (v: number) => T + S - v * S;
  const path = points.map((p, i) => `${i ? "L" : "M"}${x(p.fpr).toFixed(1)},${y(p.tpr).toFixed(1)}`).join("");
  const onMove = (e: React.MouseEvent<SVGRectElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const f = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
    let best = points[0];
    for (const p of points) if (Math.abs(p.fpr - f) < Math.abs(best.fpr - f)) best = p;
    setHover(best);
  };
  return (
    <div className={styles.chartWrap}>
      <svg viewBox={`0 0 ${W} ${H}`} className={styles.rocSvg} role="img" aria-label="ROC curve">
        {[0, 0.5, 1].map((v) => (
          <g key={v}>
            <line x1={x(0)} x2={x(1)} y1={y(v)} y2={y(v)} className={v === 0 ? styles.axis : styles.grid} />
            <line x1={x(v)} x2={x(v)} y1={y(0)} y2={y(1)} className={v === 0 ? styles.axis : styles.grid} />
            <text x={L - 6} y={y(v) + 4} textAnchor="end" className={styles.tick}>{v * 100}%</text>
            <text x={x(v)} y={H - 12} textAnchor="middle" className={styles.tick}>{v * 100}%</text>
          </g>
        ))}
        <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} className={styles.chance} />
        <path d={path} className={styles.rocLine} />
        {Number.isFinite(at.fpr) && Number.isFinite(at.tpr) && (
          <circle cx={x(at.fpr)} cy={y(at.tpr)} r={6} className={styles.rocDot} />
        )}
        {hover && <circle cx={x(hover.fpr)} cy={y(hover.tpr)} r={5} className={styles.rocHover} />}
        <text x={x(0.5)} y={y(0.5) + 16} className={styles.tick} transform={`rotate(-45 ${x(0.5)} ${y(0.5) + 16})`} textAnchor="middle">
          guessing
        </text>
        <rect x={L} y={T} width={S} height={S} fill="transparent" onMouseMove={onMove} onMouseLeave={() => setHover(null)} />
      </svg>
      <p className={`${styles.readout} mono`} aria-live="polite">
        {hover
          ? `Threshold ${Number.isFinite(hover.thr) ? pct(hover.thr, 0) : "100%+"}: catches ${pct(hover.tpr)}, false alarms on ${pct(hover.fpr)}`
          : `Now: catches ${pct(at.tpr)}, false alarms on ${pct(at.fpr)} · up = recall, right = false-positive rate`}
      </p>
    </div>
  );
}

// ---------------------------------------------------------------- tables

function Breakdown({ stats, label }: { stats: GroupStat[]; label: (k: string) => string }) {
  return (
    <table className={styles.table}>
      <thead>
        <tr>
          <th>Group</th>
          <th className={styles.num}>Dangerous</th>
          <th className={styles.num}>Normal</th>
          <th>Recall</th>
          <th>False-alarm rate</th>
        </tr>
      </thead>
      <tbody>
        {stats.map((s) => (
          <tr key={s.key}>
            <td>{label(s.key)}</td>
            <td className={`${styles.num} mono`}>{s.dangerous}</td>
            <td className={`${styles.num} mono`}>{s.normal}</td>
            <td>
              <RateBar v={s.recall} bad={s.recall < 0.6} kind="red" n={s.dangerous} />
            </td>
            <td>
              <RateBar v={s.fpr} bad={s.fpr > 0.3} kind="blue" n={s.normal} />
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function RateBar({ v, bad, kind, n }: { v: number; bad: boolean; kind: "red" | "blue"; n: number }) {
  if (!n) return <span className={styles.muted}>no clips</span>;
  return (
    <span className={styles.rate}>
      <span className={styles.rateTrack}>
        <span className={kind === "red" ? styles.red : styles.blue} style={{ width: `${v * 100}%` }} />
      </span>
      <span className="mono">{pct(v, 0)}</span>
      {bad && <span className={styles.flag}>⚠ weak</span>}
      {n < 20 && <span className={styles.muted}>few clips</span>}
    </span>
  );
}

function Compare({ data, setId }: { data: Record<string, EvaluationData | null>; setId: string }) {
  const lines = MODELS.flatMap((mm) => {
    const d = data[mm.id];
    if (!d) return [];
    const rows = d.rows.filter((r) => r[0] === setId);
    const met = metrics(confusion(rows, d.alert_threshold));
    return [{ ...mm, thr: d.alert_threshold, met, auc: roc(rows).auc }];
  });
  if (lines.length < 2) return null;
  return (
    <section className={styles.card} aria-labelledby="cmp">
      <h2 id="cmp">Old versus new, same clips</h2>
      <p className={styles.sub}>Each model at the threshold the app actually uses for it.</p>
      <table className={styles.table}>
        <thead>
          <tr>
            <th>Model</th>
            <th className={styles.num}>Threshold</th>
            <th className={styles.num}>Recall</th>
            <th className={styles.num}>False-alarm rate</th>
            <th className={styles.num}>Precision</th>
            <th className={styles.num}>Macro-F1</th>
            <th className={styles.num}>AUC</th>
          </tr>
        </thead>
        <tbody>
          {lines.map((l) => (
            <tr key={l.id}>
              <td>{l.label}</td>
              <td className={`${styles.num} mono`}>{pct(l.thr, 0)}</td>
              <td className={`${styles.num} mono`}>{pct(l.met.recall)}</td>
              <td className={`${styles.num} mono`}>{pct(l.met.fpr)}</td>
              <td className={`${styles.num} mono`}>{pct(l.met.precision)}</td>
              <td className={`${styles.num} mono`}>{l.met.macroF1.toFixed(3)}</td>
              <td className={`${styles.num} mono`}>{l.auc.toFixed(3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}
