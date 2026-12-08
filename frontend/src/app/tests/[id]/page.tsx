"use client";

import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import AppBar from "@/components/AppBar";
import ModelView from "@/components/ModelView";
import ScoreTimeline from "@/components/ScoreTimeline";
import { useModels } from "@/components/useModels";
import {
  CATEGORIES,
  EXPECTED,
  STATUS_TEXT,
  deleteRun,
  deleteTest,
  fetchTest,
  fmtBytes,
  fmtDate,
  fmtTime,
  intervalText,
  parseIntervalText,
  rerunTest,
  saveObservations,
  fetchTestRunContext,
  testClipUrl,
  testExplainPath,
  testVideoUrl,
  testViewBase,
  testWindowUrl,
  updateTest,
  windowAt,
  type Expected,
  type TestRecord,
  type TestRun,
} from "@/lib/tests";
import { windowCrop, windowTags, type RunContext } from "@/lib/models";
import list from "../tests.module.css";
import styles from "./report.module.css";

const SOURCE: Record<string, string> = { upload: "Uploaded file", youtube: "YouTube download", server: "Copied from Calibration uploads" };

const pct = (v: number | null | undefined, d = 0) => (v == null ? "—" : `${(v * 100).toFixed(d)}%`);

export default function TestDetailPage() {
  const params = useParams<{ id: string }>();
  const id = decodeURIComponent(String(params.id ?? ""));
  const router = useRouter();
  const [rec, setRec] = useState<TestRecord | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [cursor, setCursor] = useState<number | null>(null);
  const video = useRef<HTMLVideoElement | null>(null);

  const load = useCallback(async () => {
    try {
      setRec(await fetchTest(id));
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not load the test.");
    }
  }, [id]);

  useEffect(() => {
    void load();
  }, [load]);

  const seek = (t: number) => {
    const v = video.current;
    if (!v) return;
    v.currentTime = t;
    void v.play().catch(() => undefined);
    v.scrollIntoView({ behavior: "smooth", block: "center" });
  };

  const download = () => {
    if (!rec) return;
    const blob = new Blob([JSON.stringify(rec, null, 1)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `safespace-test-${rec.test_id}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };

  const remove = async () => {
    if (!rec || !window.confirm(`Delete the test "${rec.title}" with its video, ${rec.runs.length} run(s) and all clips? This cannot be undone.`)) return;
    try {
      await deleteTest(rec.test_id);
      router.push("/tests");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not delete.");
    }
  };

  return (
    <>
      <div className={styles.noPrint}>
        <AppBar active="tests" wide />
      </div>
      <div className="gutter">
        <main className={`${list.main} ${list.page}`}>
          <nav className={styles.noPrint}>
            <Link href="/tests" className={styles.back}>← All tests</Link>
          </nav>
          {error && <p className={list.error}>{error}</p>}
          {!rec ? (
            !error && <p className={list.lede}>Loading…</p>
          ) : (
            <>
              <header className={list.head}>
                <div>
                  <p className={`label ${styles.printOnly}`}>SafeSpace test report</p>
                  <h1 className={list.title}>{rec.title}</h1>
                  <p className={list.lede}>
                    {CATEGORIES[rec.category] ?? rec.category} · {EXPECTED[rec.expected]} · created {fmtDate(rec.created_at)}
                    {rec.tester ? ` by ${rec.tester}` : ""} · <span className="mono">{rec.test_id}</span>
                  </p>
                </div>
                <div className={`${list.actions} ${styles.noPrint}`}>
                  <button type="button" className="btn" onClick={() => window.print()}>Print / save as PDF</button>
                  <button type="button" className="btn" onClick={download}>Download record (JSON)</button>
                  <button type="button" className="btn btn-danger" onClick={remove}>Delete test</button>
                </div>
              </header>

              <div className={styles.topGrid}>
                <Overview rec={rec} />
                <GroundTruth rec={rec} onSaved={setRec} />
              </div>
              <VideoEvidence rec={rec} videoRef={video} time={cursor} onTime={setCursor} />
              {[...rec.runs].reverse().map((run) => (
                <RunSection key={run.run_id} rec={rec} run={run} cursor={cursor} onSeek={seek} onChanged={setRec} />
              ))}
              <RunAgain rec={rec} onDone={setRec} />
            </>
          )}
        </main>
      </div>
    </>
  );
}

function Badge({ run }: { run: TestRun }) {
  return <span className={`${list.badge} ${list[`b_${run.verdict.status}`]}`}>{STATUS_TEXT[run.verdict.status]}</span>;
}

function Overview({ rec }: { rec: TestRecord }) {
  return (
    <section className={list.card} aria-labelledby="ov">
      <h2 id="ov">Result</h2>
      {rec.runs.length === 0 ? (
        <p className={list.sub}>This test has not been run yet.</p>
      ) : (
        <>
          <p className={list.sub}>
            One row per run. A verdict is worked out from the ground truth below, so if the ground truth is corrected,
            every run is re-graded.
          </p>
          <div className={list.tableWrap}>
            <table className={list.table}>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Verdict</th>
                  <th>Why</th>
                  <th className={list.num}>Alerts</th>
                  <th className={list.num}>Peak score</th>
                  <th className={list.num}>First alert after</th>
                  <th>Run</th>
                </tr>
              </thead>
              <tbody>
                {rec.runs.map((r) => (
                  <tr key={r.run_id}>
                    <td>
                      <a href={`#run-${r.run_id}`}>{r.model.label}</a>
                    </td>
                    <td><Badge run={r} /></td>
                    <td>{r.verdict.note}</td>
                    <td className={list.num}>{r.verdict.n_events}</td>
                    <td className={`${list.num} mono`}>{pct(r.stats.peak_raw)}</td>
                    <td className={`${list.num} mono`}>
                      {r.verdict.first_alert_delay_sec == null ? "—" : `${r.verdict.first_alert_delay_sec.toFixed(1)} s`}
                    </td>
                    <td>{fmtDate(r.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </section>
  );
}

function GroundTruth({ rec, onSaved }: { rec: TestRecord; onSaved: (r: TestRecord) => void }) {
  const [editing, setEditing] = useState(false);
  const [title, setTitle] = useState(rec.title);
  const [category, setCategory] = useState(rec.category);
  const [exp, setExp] = useState<Expected>(rec.expected);
  const [violent, setViolent] = useState(intervalText(rec.ground_truth));
  const [description, setDescription] = useState(rec.description);
  const [sourceUrl, setSourceUrl] = useState(rec.source_url);
  const [credit, setCredit] = useState(rec.source_credit);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const save = async () => {
    setError(null);
    try {
      const ground_truth = exp === "none" ? [] : parseIntervalText(violent);
      setBusy(true);
      onSaved(
        await updateTest(rec.test_id, {
          title, category, expected: exp, ground_truth, description,
          source_url: sourceUrl.trim(), source_credit: credit.trim(),
        })
      );
      setEditing(false);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className={list.card} aria-labelledby="gt">
      <div className={list.cardHead}>
        <h2 id="gt">What should happen (ground truth)</h2>
        {!editing && (
          <button type="button" className={`btn btn-sm ${styles.noPrint}`} onClick={() => setEditing(true)}>Edit</button>
        )}
      </div>
      {!editing ? (
        <dl className={styles.facts}>
          <div><dt>Expected</dt><dd>{EXPECTED[rec.expected]}</dd></div>
          <div>
            <dt>Violent seconds</dt>
            <dd className="mono">{rec.ground_truth.length ? intervalText(rec.ground_truth) : rec.expected === "none" ? "none" : "not marked"}</dd>
          </div>
          <div className={styles.wide}><dt>What happens in the video</dt><dd className={styles.pre}>{rec.description || "—"}</dd></div>
          {rec.updated_at && <div><dt>Last edited</dt><dd>{fmtDate(rec.updated_at)}</dd></div>}
        </dl>
      ) : (
        <div className={list.fieldset}>
          <div className={list.grid2}>
            <label className={list.field}><span>Title</span><input value={title} maxLength={200} onChange={(e) => setTitle(e.target.value)} /></label>
            <label className={list.field}>
              <span>Category</span>
              <select value={category} onChange={(e) => setCategory(e.target.value)}>
                {Object.entries(CATEGORIES).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
              </select>
            </label>
          </div>
          <div className={list.segment} role="radiogroup" aria-label="Expected outcome">
            {(Object.keys(EXPECTED) as Expected[]).map((k) => (
              <button key={k} type="button" role="radio" aria-checked={exp === k} className={exp === k ? list.segOn : ""} onClick={() => setExp(k)}>
                {EXPECTED[k]}
              </button>
            ))}
          </div>
          {exp !== "none" && (
            <label className={list.field}><span>Violent seconds, e.g. <span className="mono">12-20, 1:05-1:30</span></span><input value={violent} onChange={(e) => setViolent(e.target.value)} /></label>
          )}
          <label className={list.field}><span>What happens in the video</span><textarea rows={4} maxLength={4000} value={description} onChange={(e) => setDescription(e.target.value)} /></label>
          <div className={list.grid2}>
            <label className={list.field}><span>Video source URL</span><input type="url" value={sourceUrl} onChange={(e) => setSourceUrl(e.target.value)} /></label>
            <label className={list.field}><span>Credit / licence</span><input maxLength={200} value={credit} onChange={(e) => setCredit(e.target.value)} /></label>
          </div>
          {error && <p className={list.error}>{error}</p>}
          <div className={list.actions}>
            <button type="button" className="btn btn-primary" disabled={busy} onClick={save}>Save and re-grade</button>
            <button type="button" className="btn" disabled={busy} onClick={() => setEditing(false)}>Cancel</button>
          </div>
        </div>
      )}
    </section>
  );
}

function VideoEvidence({ rec, videoRef, time, onTime }: {
  rec: TestRecord;
  videoRef: React.RefObject<HTMLVideoElement | null>;
  time: number | null;
  onTime: (t: number) => void;
}) {
  const v = rec.video;
  return (
    <section className={list.card} aria-labelledby="vid">
      <h2 id="vid">The video tested</h2>
      <p className={list.sub}>
        Play the video, or click the score chart of any run, and the panel on the right follows it: what each model
        scored at that moment and what it was looking at.
      </p>
      <div className={styles.videoGrid}>
        <div className={styles.player}>
          {v.available ? (
            <video
              ref={videoRef}
              src={testVideoUrl(rec.test_id)}
              controls
              preload="metadata"
              onTimeUpdate={(e) => onTime(e.currentTarget.currentTime)}
              onSeeked={(e) => onTime(e.currentTarget.currentTime)}
            />
          ) : (
            <p className={list.sub}>The video file is missing from the server.</p>
          )}
        </div>
        <MomentPanel rec={rec} time={time ?? 0} />
      </div>

      <h3 className={styles.h3}>File and fingerprint</h3>
      <p className={list.hint}>
        The SHA-256 fingerprint identifies this exact file: anyone can hash their copy and compare. Changing one byte
        of the video changes the fingerprint.
      </p>
      <dl className={styles.facts}>
        <div><dt>Original file</dt><dd className={styles.break}>{v.original_name}</dd></div>
        <div><dt>Obtained by</dt><dd>{SOURCE[v.source_kind] ?? v.source_kind}</dd></div>
        {rec.source_credit && <div><dt>Credit / licence</dt><dd>{rec.source_credit}</dd></div>}
        <div><dt>Length</dt><dd className="mono">{fmtTime(v.duration_sec)}</dd></div>
        <div><dt>Resolution</dt><dd className="mono">{v.width && v.height ? `${v.width}×${v.height}` : "—"}</dd></div>
        <div><dt>Frame rate</dt><dd className="mono">{v.fps ? `${v.fps} fps` : "—"}</dd></div>
        <div><dt>Size</dt><dd className="mono">{fmtBytes(v.bytes)}</dd></div>
        {rec.source_url && <div className={styles.wide}><dt>Source</dt><dd className={styles.break}><a href={rec.source_url} target="_blank" rel="noreferrer noopener">{rec.source_url}</a></dd></div>}
        <div className={styles.wide}><dt>SHA-256</dt><dd className={`mono ${styles.hash}`}>{v.sha256}</dd></div>
      </dl>
    </section>
  );
}

/** Beside the video: each run's score, decision and framing at the playback time. */
function MomentPanel({ rec, time }: { rec: TestRecord; time: number }) {
  const runs = [...rec.runs].reverse();
  return (
    <aside className={styles.moment} aria-live="polite" aria-label="Scores at the current moment">
      <div className={styles.momentHead}>
        <span className="label">At</span>
        <b className={`mono ${styles.momentTime}`}>{fmtTime(time)}</b>
      </div>
      {runs.length === 0 && <p className={list.hint}>Run the test to see scores here.</p>}
      {runs.map((run) => (
        <MomentRun key={run.run_id} rec={rec} run={run} time={time} />
      ))}
    </aside>
  );
}

function Meter({ label, value, alert, spike }: { label: string; value: number; alert: number; spike: number }) {
  const level = value >= spike ? styles.mHot : value >= alert ? styles.mWarm : "";
  return (
    <div className={styles.meter}>
      <div className={styles.meterHead}>
        <span>{label}</span>
        <b className="mono">{(value * 100).toFixed(1)}%</b>
      </div>
      <div className={styles.meterTrack} role="meter" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(value * 100)} aria-label={label}>
        <div className={`${styles.meterFill} ${level}`} style={{ width: `${Math.min(100, value * 100)}%` }} />
        <i className={styles.meterAlert} style={{ left: `${alert * 100}%` }} title={`Alert threshold ${Math.round(alert * 100)}%`} />
        <i className={styles.meterSpike} style={{ left: `${spike * 100}%` }} title={`Spike threshold ${Math.round(spike * 100)}%`} />
      </div>
    </div>
  );
}

function MomentRun({ rec, run, time }: { rec: TestRecord; run: TestRun; time: number }) {
  const i = windowAt(run.per_sample_log, time);
  const s = i >= 0 ? run.per_sample_log[i] : null;
  const mv = run.model_view;
  const hasView = !!(mv?.available && i >= 0 && i < mv.count);
  const st = run.settings;
  let status: { text: string; cls: string };
  if (!s) status = { text: "No window yet (the first one ends about 1 s in)", cls: "" };
  else if (s.triggered) status = { text: `Incident open${s.trigger_reason ? ` (${s.trigger_reason})` : ""}`, cls: styles.sHot };
  else status = { text: "No incident", cls: styles.sOk };
  const framing = !s
    ? null
    : !s.suitable_for_model
      ? { text: "People too small in frame: cannot start an alert", cls: styles.sWarn }
      : s.global_motion
        ? { text: "Camera shake / light change: cannot start an alert", cls: styles.sWarn }
        : { text: `Framing usable${s.subject_area_frac != null ? `: subject ${(s.subject_area_frac * 100).toFixed(0)}% of frame` : ""}`, cls: "" };

  return (
    <div className={styles.momentRun}>
      <div className={styles.momentRunHead}>
        <b>{run.model.label}</b>
        <span className={list.hint}>{s ? `window ending ${fmtTime(s.time_sec)}` : ""}</span>
      </div>
      <div className={styles.momentBody}>
        <div className={styles.momentView}>
          {hasView ? (
            <div
              className={styles.momentFrame}
              role="img"
              aria-label="Newest of the 16 frames the model saw in this window"
              style={{ backgroundImage: `url("${testWindowUrl(rec.test_id, run.run_id, i)}")` }}
            />
          ) : (
            <div className={styles.momentNoView}>{mv ? "—" : "Re-run to record frames"}</div>
          )}
          <span className={list.hint}>Model&rsquo;s view</span>
        </div>
        <div className={styles.momentMeters}>
          <Meter label="Raw score" value={s?.raw_score ?? 0} alert={st.alert_threshold} spike={st.spike_threshold} />
          <Meter label="Smoothed (last 4)" value={s?.smoothed_avg ?? 0} alert={st.alert_threshold} spike={st.spike_threshold} />
        </div>
      </div>
      <p className={`${styles.momentStatus} ${status.cls}`}>{status.text}</p>
      {framing && <p className={`${styles.momentFraming} ${framing.cls}`}>{framing.text}</p>}
    </div>
  );
}

/** The framing viewer from the Monitor tab, fed with this run's recorded windows. */
function RunModelView({ rec, run }: { rec: TestRecord; run: TestRun }) {
  const mv = run.model_view;
  const [ctx, setCtx] = useState<RunContext | null>(null);
  useEffect(() => {
    if (!mv?.available) return;
    const ctrl = new AbortController();
    void fetchTestRunContext(rec.test_id, run.run_id, ctrl.signal).then((c) => {
      if (!ctrl.signal.aborted) setCtx(c);
    });
    return () => ctrl.abort();
  }, [rec.test_id, run.run_id, mv?.available]);

  if (!mv?.available) {
    return (
      <p className={list.sub}>
        This run was made before the model&rsquo;s frames were recorded. Run the test again to see exactly what the
        model saw and how each frame was cropped.
      </p>
    );
  }
  const base = testViewBase(rec.test_id, run.run_id);
  const threshold = Math.round(run.settings.alert_threshold * 100);
  return (
    <ModelView
      key={run.run_id}
      title="What the model saw"
      emptyMessage="No windows were scored."
      windows={run.per_sample_log.slice(0, mv.count).map((s, i) => ({
        key: String(i),
        url: testWindowUrl(rec.test_id, run.run_id, i),
        explainPath: testExplainPath(rec.test_id, run.run_id, i),
        crop: windowCrop(ctx, mv.id, i, base),
        title: `Window ${i + 1}, ending ${fmtTime(s.time_sec)}`,
        rawPct: s.raw_score * 100,
        smoothedPct: s.smoothed_avg * 100,
        threshold,
        tags: windowTags({ suitable: s.suitable_for_model, global_motion: s.global_motion }),
      }))}
    />
  );
}

function RunSection({ rec, run, cursor, onSeek, onChanged }: {
  rec: TestRecord;
  run: TestRun;
  cursor: number | null;
  onSeek: (t: number) => void;
  onChanged: (r: TestRecord) => void;
}) {
  const [notes, setNotes] = useState(run.observations);
  const [saved, setSaved] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const s = run.settings;
  const v = run.verdict;
  const duration = rec.video.duration_sec ?? run.per_sample_log.at(-1)?.time_sec ?? 0;

  const saveNotes = async () => {
    try {
      onChanged(await saveObservations(rec.test_id, run.run_id, notes));
      setSaved(true);
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not save.");
    }
  };

  const remove = async () => {
    if (!window.confirm(`Delete this run (${run.model.label}, ${fmtDate(run.created_at)}) and its clips? This cannot be undone.`)) return;
    try {
      onChanged(await deleteRun(rec.test_id, run.run_id));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not delete.");
    }
  };

  const tiles = [
    { k: "Alerts", v: String(v.n_events) },
    { k: "Peak score", v: pct(run.stats.peak_raw) },
    { k: "First alert after", v: v.first_alert_delay_sec == null ? "—" : `${v.first_alert_delay_sec.toFixed(1)} s`, hint: "From the start of the violent seconds" },
    { k: "Windows over alert threshold", v: pct(run.stats.frac_over_alert) },
    { k: "Usable windows", v: pct(run.stats.frac_suitable), hint: "People big enough in the frame to score" },
    { k: "Windows scored", v: String(run.stats.n_windows) },
  ];

  return (
    <section id={`run-${run.run_id}`} className={`${list.card} ${styles.run}`} aria-labelledby={`h-${run.run_id}`}>
      <div className={list.cardHead}>
        <div className={styles.runHead}>
          <h2 id={`h-${run.run_id}`}>Run: {run.model.label}</h2>
          <p className={styles.runMeta}>
            {fmtDate(run.created_at)}{run.tester ? ` · ${run.tester}` : ""} · <span className="mono">{run.run_id}</span>
          </p>
        </div>
        <button type="button" className={`btn btn-sm ${styles.noPrint}`} onClick={remove}>Delete run</button>
      </div>

      <div className={`${styles.verdict} ${styles[`v_${v.status}`]}`} role="status">
        <span className={styles.verdictLabel}>{STATUS_TEXT[v.status]}</span>
        <span>{v.note}.</span>
      </div>

      <dl className={styles.tiles}>
        {tiles.map((t) => (
          <div key={t.k} className={styles.tile}>
            <dt>{t.k}</dt>
            <dd className="mono">{t.v}</dd>
            {t.hint && <small>{t.hint}</small>}
          </div>
        ))}
      </dl>

      <h3 className={styles.h3}>Score over time</h3>
      <p className={list.hint}>Hover for each window&rsquo;s numbers; click to play the video from that moment.</p>
      <ScoreTimeline
        samples={run.per_sample_log}
        duration={duration}
        alert={s.alert_threshold}
        spike={s.spike_threshold}
        groundTruth={rec.ground_truth}
        events={run.events}
        cursor={cursor}
        onSeek={rec.video.available ? onSeek : undefined}
      />

      <div className={`${styles.h3} ${styles.viewWrap} ${styles.noPrint}`}>
        <RunModelView rec={rec} run={run} />
      </div>

      <h3 className={styles.h3}>Alerts ({run.events.length})</h3>
      {run.events.length === 0 ? (
        <p className={list.sub}>No alerts were raised.</p>
      ) : (
        <ol className={styles.clips}>
          {run.events.map((ev, i) => {
            const hit = v.hit_events.includes(i);
            const matchText = rec.expected === "explore" ? null : hit ? "Overlaps the violent seconds" : rec.expected === "none" ? "False alarm" : rec.ground_truth.length ? "Outside the violent seconds" : null;
            return (
              <li key={i} className={styles.clip}>
                <div className={styles.clipVideo}>
                  {ev.clip && ev.clip_available ? (
                    <video src={testClipUrl(rec.test_id, run.run_id, ev.clip)} controls preload="metadata" />
                  ) : (
                    <p className={list.hint}>Clip not available.</p>
                  )}
                </div>
                <div className={styles.clipInfo}>
                  <b>Alert {i + 1}</b>
                  <span className="mono">{fmtTime(ev.start_sec)} – {fmtTime(ev.end_sec)}</span>
                  <span>
                    {ev.trigger === "spike" ? "Spike (one very high window, confirmed)" : "Sustained (high average)"} · peak{" "}
                    <b className="mono">{pct(ev.peak_score)}</b>
                  </span>
                  {matchText && <span className={hit ? styles.okText : styles.badText}>{matchText}</span>}
                  {ev.clip && <span className={`mono ${list.hint} ${styles.printOnly}`}>Clip file: {ev.clip}</span>}
                  <button type="button" className={`btn btn-sm ${styles.noPrint}`} disabled={!rec.video.available} onClick={() => onSeek(ev.start_sec)}>
                    Play in full video
                  </button>
                </div>
              </li>
            );
          })}
        </ol>
      )}

      <h3 className={styles.h3}>System under test</h3>
      <dl className={styles.facts}>
        <div><dt>Model</dt><dd>{run.model.label}</dd></div>
        <div className={styles.wide}><dt>Version (weights hash)</dt><dd className="mono">{run.model.version}</dd></div>
        <div><dt>Weights file</dt><dd className="mono">{run.model.file || "—"}</dd></div>
        <div><dt>Spike threshold</dt><dd className="mono">{pct(s.spike_threshold)}{s.overrides.includes("spike_threshold") ? " (changed for this run)" : ""}</dd></div>
        <div><dt>Alert threshold</dt><dd className="mono">{pct(s.alert_threshold)}{s.overrides.includes("alert_threshold") ? " (changed for this run)" : ""}</dd></div>
        <div><dt>Smoothing</dt><dd className="mono">{s.history_len} windows{s.overrides.includes("history_len") ? " (changed)" : ""}</dd></div>
        <div><dt>Usable-frames rule</dt><dd className="mono">≥ {pct(s.suitable_fraction)} of a window</dd></div>
        <div><dt>Sampling</dt><dd className="mono">{s.target_fps} fps, 16-frame windows</dd></div>
        <div><dt>Clip padding / merge gap</dt><dd className="mono">{s.pad_seconds} s / {s.merge_gap_seconds} s</dd></div>
        <div><dt>App version</dt><dd className="mono">{run.app.commit ? `${run.app.commit}${run.app.dirty ? " + local edits" : ""}` : "unknown"}{run.app.branch ? ` (${run.app.branch})` : ""}</dd></div>
        <div><dt>Ran on</dt><dd className="mono">{run.device}, {run.processing_sec} s</dd></div>
      </dl>

      <h3 className={styles.h3}>Observations</h3>
      <p className={list.hint}>What a person saw when reviewing this run, e.g. which moment each alert matched.</p>
      <textarea
        className={`${styles.notes} ${styles.noPrint}`}
        rows={3}
        maxLength={4000}
        value={notes}
        onChange={(e) => {
          setNotes(e.target.value);
          setSaved(false);
        }}
        placeholder="Alert 1 matched the woman running to the door, not the dogs fighting."
      />
      <p className={`${styles.pre} ${styles.printOnly}`}>{run.observations || "—"}</p>
      <div className={`${list.actions} ${styles.noPrint}`}>
        <button type="button" className="btn btn-sm" disabled={saved} onClick={saveNotes}>Save observations</button>
        {!saved && <span className={list.hint}>Unsaved changes</span>}
      </div>
      {error && <p className={list.error}>{error}</p>}
    </section>
  );
}

function RunAgain({ rec, onDone }: { rec: TestRecord; onDone: (r: TestRecord) => void }) {
  const models = useModels();
  const [modelId, setModelId] = useState("");
  const [custom, setCustom] = useState(false);
  const [spike, setSpike] = useState("");
  const [alert, setAlert] = useState("");
  const [busy, setBusy] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const available = (models.data?.models ?? []).filter((m) => m.available);
  const chosen = modelId || models.data?.active || "";

  useEffect(() => {
    if (!busy) return;
    const t0 = Date.now();
    const iv = setInterval(() => setElapsed(Math.round((Date.now() - t0) / 1000)), 1000);
    return () => clearInterval(iv);
  }, [busy]);

  const run = async () => {
    setError(null);
    const num = (v: string) => (v.trim() === "" ? undefined : Number(v) / 100);
    const s = custom ? num(spike) : undefined;
    const a = custom ? num(alert) : undefined;
    for (const v of [s, a]) {
      if (v !== undefined && !(v > 0 && v <= 1)) return setError("Thresholds are percentages between 1 and 100.");
    }
    let tester = "";
    try {
      tester = localStorage.getItem("safespace.tester") ?? "";
    } catch {
      /* ignore */
    }
    setBusy(true);
    setElapsed(0);
    try {
      onDone(await rerunTest(rec.test_id, { model: chosen, spike_threshold: s, alert_threshold: a, tester }));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className={`${list.card} ${styles.noPrint}`} aria-labelledby="again">
      <h2 id="again">Run this test again</h2>
      <p className={list.sub}>Score the same video with another model, or with changed thresholds, to compare. Every run is kept.</p>
      <div className={list.actions}>
        <select value={chosen} onChange={(e) => setModelId(e.target.value)} disabled={busy} aria-label="Model">
          {available.map((m) => (
            <option key={m.id} value={m.id}>{m.label}</option>
          ))}
        </select>
        <label className={list.hint}>
          <input type="checkbox" checked={custom} onChange={(e) => setCustom(e.target.checked)} disabled={busy} /> Change thresholds for this run
        </label>
        {custom && (
          <>
            <label className={list.hint}>Spike % <input className={styles.small} inputMode="decimal" value={spike} onChange={(e) => setSpike(e.target.value)} placeholder="90" /></label>
            <label className={list.hint}>Alert % <input className={styles.small} inputMode="decimal" value={alert} onChange={(e) => setAlert(e.target.value)} placeholder="60" /></label>
          </>
        )}
        <button type="button" className="btn btn-primary" disabled={busy || !chosen} onClick={run}>
          {busy ? `Running… ${fmtTime(elapsed).replace(/\.0$/, "")}` : "Run"}
        </button>
      </div>
      {error && <p className={list.error}>{error}</p>}
    </section>
  );
}
