"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { FormEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import AppBar from "@/components/AppBar";
import { useModels } from "@/components/useModels";
import {
  STATUS_TEXT,
  createTest,
  fetchSourceVideos,
  fetchTests,
  fmtDate,
  fmtTime,
  parseIntervalText,
  type Expected,
  type RunOptions,
  type TestsResponse,
  type VideoSource,
} from "@/lib/tests";
import styles from "./tests.module.css";

const TESTER_KEY = "safespace.tester";

export default function TestsPage() {
  const [data, setData] = useState<TestsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showForm, setShowForm] = useState(false);
  const [category, setCategory] = useState("");
  const [query, setQuery] = useState("");

  const load = useCallback(async () => {
    try {
      setData(await fetchTests());
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not load tests.");
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const rows = useMemo(() => {
    const q = query.trim().toLowerCase();
    return (data?.tests ?? []).filter(
      (t) => (!category || t.category === category) && (!q || `${t.title} ${t.tester}`.toLowerCase().includes(q))
    );
  }, [data, category, query]);

  return (
    <>
      <AppBar active="tests" />
      <div className="gutter">
        <main className={`${styles.main} wrap`}>
          <header className={styles.head}>
            <div>
              <h1 className={styles.title}>Test bench</h1>
              <p className={styles.lede}>
                Every test is a video, what a person says should happen in it, and a saved record of what the model
                actually did: the exact model and thresholds, every score, and every alert clip. Records are kept
                until you delete them, so they can be shown as proof.
              </p>
            </div>
            <button type="button" className="btn btn-primary" onClick={() => setShowForm((v) => !v)}>
              {showForm ? "Close" : "New test"}
            </button>
          </header>

          {error && <p className={styles.error}>{error}</p>}
          {showForm && <NewTestForm categories={data?.categories ?? {}} expected={data?.expected} />}

          {data && data.by_model.length > 0 && (
            <section className={styles.card} aria-labelledby="by-model">
              <h2 id="by-model">Results by model</h2>
              <p className={styles.sub}>
                Each model&rsquo;s most recent run on each test. &ldquo;Exploratory&rdquo; tests have no expected outcome,
                so they are not counted as passed or failed.
              </p>
              <div className={styles.tableWrap}>
                <table className={styles.table}>
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th className={styles.num}>Tests</th>
                      <th className={styles.num}>Passed</th>
                      <th className={styles.num}>Failed</th>
                      <th className={styles.num}>Detected</th>
                      <th className={styles.num}>Missed</th>
                      <th className={styles.num}>False alarm</th>
                      <th className={styles.num}>Correctly quiet</th>
                      <th className={styles.num}>Exploratory</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.by_model.map((m) => (
                      <tr key={m.model_id}>
                        <td>{m.model_label}</td>
                        <td className={styles.num}>{m.tests}</td>
                        <td className={styles.num}>{m.passed}</td>
                        <td className={styles.num}>{m.failed}</td>
                        <td className={styles.num}>{m.detected}</td>
                        <td className={styles.num}>{m.missed}</td>
                        <td className={styles.num}>{m.false_alarm}</td>
                        <td className={styles.num}>{m.quiet}</td>
                        <td className={styles.num}>{m.observed}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          <section className={styles.card} aria-labelledby="all">
            <div className={styles.cardHead}>
              <h2 id="all">All tests ({data?.tests.length ?? 0})</h2>
              <div className={styles.filters}>
                <input
                  type="search"
                  placeholder="Search title or tester"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  aria-label="Search tests"
                />
                <select value={category} onChange={(e) => setCategory(e.target.value)} aria-label="Category">
                  <option value="">All categories</option>
                  {Object.entries(data?.categories ?? {}).map(([k, v]) => (
                    <option key={k} value={k}>{v}</option>
                  ))}
                </select>
              </div>
            </div>
            {!data ? (
              <p className={styles.sub}>{error ? "" : "Loading…"}</p>
            ) : rows.length === 0 ? (
              <p className={styles.sub}>
                {data.tests.length ? "No tests match." : "No tests yet. Press New test to record your first one."}
              </p>
            ) : (
              <div className={styles.tableWrap}>
                <table className={styles.table}>
                  <thead>
                    <tr>
                      <th>Test</th>
                      <th>Category</th>
                      <th>Expected</th>
                      <th>Results (one per run)</th>
                      <th className={styles.num}>Length</th>
                      <th>Created</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((t) => (
                      <tr key={t.test_id}>
                        <td>
                          <Link href={`/tests/${encodeURIComponent(t.test_id)}`} className={styles.testLink}>
                            {t.title}
                          </Link>
                          {t.tester && <span className={styles.muted}> · {t.tester}</span>}
                        </td>
                        <td>{data.categories[t.category] ?? t.category}</td>
                        <td>{data.expected[t.expected] ?? t.expected}</td>
                        <td>
                          <div className={styles.chips}>
                            {t.runs.length === 0 && <span className={styles.muted}>not run</span>}
                            {t.runs.map((r) => (
                              <span key={r.run_id} className={`${styles.badge} ${styles[`b_${r.status}`]}`} title={`${r.model_label}, ${fmtDate(r.created_at)}: ${r.n_events} alert(s)`}>
                                {r.model_label}: {STATUS_TEXT[r.status]}
                              </span>
                            ))}
                          </div>
                        </td>
                        <td className={`${styles.num} mono`}>{fmtTime(t.duration_sec)}</td>
                        <td>{fmtDate(t.created_at)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </main>
      </div>
    </>
  );
}

function NewTestForm({ categories, expected }: { categories: Record<string, string>; expected?: Record<Expected, string> }) {
  const router = useRouter();
  const models = useModels();
  const [sourceKind, setSourceKind] = useState<"upload" | "youtube" | "server">("upload");
  const [file, setFile] = useState<File | null>(null);
  const [youtubeUrl, setYoutubeUrl] = useState("");
  const [serverVideos, setServerVideos] = useState<{ name: string; bytes: number }[]>([]);
  const [serverVideo, setServerVideo] = useState("");
  const [title, setTitle] = useState("");
  const [category, setCategory] = useState("other");
  const [exp, setExp] = useState<Expected>("alert");
  const [violent, setViolent] = useState("");
  const [description, setDescription] = useState("");
  const [tester, setTester] = useState("");
  const [sourceUrl, setSourceUrl] = useState("");
  const [credit, setCredit] = useState("");
  const [modelId, setModelId] = useState("");
  const [busy, setBusy] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const abort = useRef<AbortController | null>(null);

  useEffect(() => {
    try {
      setTester(localStorage.getItem(TESTER_KEY) ?? "");
    } catch {
      /* storage may be unavailable */
    }
    fetchSourceVideos()
      .then(setServerVideos)
      .catch(() => setServerVideos([]));
  }, []);

  useEffect(() => {
    if (!busy) return;
    const t0 = Date.now();
    const id = setInterval(() => setElapsed(Math.round((Date.now() - t0) / 1000)), 1000);
    return () => clearInterval(id);
  }, [busy]);

  const activeModel = models.data?.active ?? "";
  const available = (models.data?.models ?? []).filter((m) => m.available);

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    let ground_truth;
    try {
      ground_truth = exp === "none" ? [] : parseIntervalText(violent);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      return;
    }
    let source: VideoSource;
    if (sourceKind === "upload") {
      if (!file) return setError("Choose a video file.");
      source = { file };
    } else if (sourceKind === "youtube") {
      if (!youtubeUrl.trim()) return setError("Paste a YouTube URL.");
      source = { youtubeUrl: youtubeUrl.trim() };
    } else {
      if (!serverVideo) return setError("Pick a video.");
      source = { serverVideo };
    }
    try {
      localStorage.setItem(TESTER_KEY, tester.trim());
    } catch {
      /* ignore */
    }
    const options: RunOptions = { model: modelId || activeModel || undefined };
    setBusy(true);
    setElapsed(0);
    abort.current = new AbortController();
    try {
      const rec = await createTest(
        {
          title, category, expected: exp, ground_truth, description, tester: tester.trim(),
          source_url: sourceUrl.trim(), source_credit: credit.trim(),
        },
        source,
        options,
        abort.current.signal
      );
      router.push(`/tests/${encodeURIComponent(rec.test_id)}`);
    } catch (err) {
      setError(err instanceof DOMException && err.name === "AbortError" ? "Cancelled." : err instanceof Error ? err.message : String(err));
      setBusy(false);
    }
  };

  return (
    <form className={styles.card} onSubmit={submit} aria-labelledby="new-test">
      <h2 id="new-test">New test</h2>
      <p className={styles.sub}>
        Describe what happens <b>before</b> you see the result, so the expectation cannot be fitted to the answer. The
        video is copied into the test, fingerprinted, and scored once with the model you pick; you can run it again
        with other models later.
      </p>

      <fieldset className={styles.fieldset} disabled={busy}>
        <legend className="label">1. Video</legend>
        <div className={styles.segment} role="radiogroup" aria-label="Video source">
          {(
            [
              ["upload", "Upload a file"],
              ["youtube", "YouTube URL"],
              ["server", `Already on the server (${serverVideos.length})`],
            ] as const
          ).map(([k, label]) => (
            <button key={k} type="button" role="radio" aria-checked={sourceKind === k} className={sourceKind === k ? styles.segOn : ""} onClick={() => setSourceKind(k)}>
              {label}
            </button>
          ))}
        </div>
        {sourceKind === "upload" && (
          <input type="file" accept="video/*" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
        )}
        {sourceKind === "youtube" && (
          <input type="url" placeholder="https://www.youtube.com/watch?v=…" value={youtubeUrl} onChange={(e) => setYoutubeUrl(e.target.value)} />
        )}
        {sourceKind === "server" && (
          <select value={serverVideo} onChange={(e) => setServerVideo(e.target.value)}>
            <option value="">Choose a video uploaded through Calibration…</option>
            {serverVideos.map((v) => (
              <option key={v.name} value={v.name}>{v.name}</option>
            ))}
          </select>
        )}
      </fieldset>

      <fieldset className={styles.fieldset} disabled={busy}>
        <legend className="label">2. What should happen (ground truth)</legend>
        <div className={styles.grid2}>
          <label className={styles.field}>
            <span>Title *</span>
            <input required maxLength={200} value={title} onChange={(e) => setTitle(e.target.value)} placeholder="Staged shove at the canteen counter" />
          </label>
          <label className={styles.field}>
            <span>Category</span>
            <select value={category} onChange={(e) => setCategory(e.target.value)}>
              {Object.entries(categories).map(([k, v]) => (
                <option key={k} value={k}>{v}</option>
              ))}
            </select>
          </label>
        </div>
        <div className={styles.segment} role="radiogroup" aria-label="Expected outcome">
          {(["alert", "none", "explore"] as Expected[]).map((k) => (
            <button key={k} type="button" role="radio" aria-checked={exp === k} className={exp === k ? styles.segOn : ""} onClick={() => setExp(k)}>
              {expected?.[k] ?? k}
            </button>
          ))}
        </div>
        {exp !== "none" && (
          <label className={styles.field}>
            <span>
              Violent seconds (optional but recommended), e.g. <span className="mono">12-20, 1:05-1:30</span>. With these,
              an alert only counts if it overlaps them, and the time to the first alert is measured.
            </span>
            <input value={violent} onChange={(e) => setViolent(e.target.value)} placeholder="12-20, 1:05-1:30" />
          </label>
        )}
        <label className={styles.field}>
          <span>What happens in the video</span>
          <textarea rows={3} maxLength={4000} value={description} onChange={(e) => setDescription(e.target.value)} placeholder="Two people argue at a counter. At about 0:25 one shoves the other and they wrestle for ~10 s; a third person separates them." />
        </label>
        <div className={styles.grid3}>
          <label className={styles.field}>
            <span>Tester</span>
            <input maxLength={200} value={tester} onChange={(e) => setTester(e.target.value)} placeholder="Your name" />
          </label>
          <label className={styles.field}>
            <span>Video source URL</span>
            <input type="url" value={sourceUrl} onChange={(e) => setSourceUrl(e.target.value)} placeholder="https://…" />
          </label>
          <label className={styles.field}>
            <span>Credit / licence</span>
            <input maxLength={200} value={credit} onChange={(e) => setCredit(e.target.value)} placeholder="Channel name, dataset, own recording" />
          </label>
        </div>
      </fieldset>

      <fieldset className={styles.fieldset} disabled={busy}>
        <legend className="label">3. Model</legend>
        <select value={modelId || activeModel} onChange={(e) => setModelId(e.target.value)} aria-label="Model">
          {available.map((m) => (
            <option key={m.id} value={m.id}>
              {m.label} (alert {Math.round((m.alert_threshold ?? 0) * 100)}%, spike {Math.round((m.spike_threshold ?? 0) * 100)}%)
            </option>
          ))}
        </select>
        <p className={styles.hint}>Uses the model&rsquo;s own thresholds, so the result reflects what the app would do.</p>
      </fieldset>

      {error && <p className={styles.error}>{error}</p>}
      <div className={styles.actions}>
        <button type="submit" className="btn btn-primary" disabled={busy}>
          {busy ? `Running… ${fmtTime(elapsed).replace(/\.0$/, "")}` : "Create and run test"}
        </button>
        {busy && (
          <button type="button" className="btn" onClick={() => abort.current?.abort()}>
            Cancel
          </button>
        )}
        {busy && <span className={styles.hint}>Scoring runs on the server; a 1-minute video takes about 1–4 minutes on CPU.</span>}
      </div>
    </form>
  );
}
