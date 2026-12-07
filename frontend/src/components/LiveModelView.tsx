"use client";

import { useEffect, useRef, useState } from "react";
import ModelView from "@/components/ModelView";
import { fetchLiveView, liveExplainPath, liveWindowUrl, windowTags, type LiveWindow } from "@/lib/models";

const POLL_MS = 600;
const KEEP = 60; // matches the backend buffer

type Item = LiveWindow & { streamId: string };

/** Mount with key={cameraId} so switching camera starts from an empty list. */
export default function LiveModelView({ cameraId, threshold }: { cameraId: string; threshold: number }) {
  const [items, setItems] = useState<Item[]>([]);
  const [paused, setPaused] = useState(false);
  const cursor = useRef({ streamId: "", seq: 0 });

  useEffect(() => {
    if (paused) return;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const ctrl = new AbortController();
    const tick = async () => {
      try {
        if (!document.hidden) {
          const res = await fetchLiveView(cameraId, cursor.current.seq, ctrl.signal);
          if (stopped) return;
          const restarted = res.stream_id !== cursor.current.streamId;
          if (restarted && cursor.current.seq > 0) {
            // New source or backend restart: start over from its first window.
            cursor.current = { streamId: res.stream_id, seq: 0 };
            setItems([]);
          } else {
            cursor.current = { streamId: res.stream_id, seq: res.latest_seq };
            const fresh = res.windows.map((w) => ({ ...w, streamId: res.stream_id }));
            if (fresh.length) setItems((old) => [...old, ...fresh].slice(-KEEP));
          }
        }
      } catch {
        /* transient; the page reports backend problems elsewhere */
      }
      if (!stopped) timer = setTimeout(tick, POLL_MS);
    };
    void tick();
    return () => {
      stopped = true;
      clearTimeout(timer);
      ctrl.abort();
    };
  }, [cameraId, paused]);

  return (
    <ModelView
      title="What the model sees (live)"
      follow
      paused={paused}
      onTogglePause={() => setPaused((p) => !p)}
      emptyMessage="Nothing has been scored yet. Frames appear here once a camera is connected and the model starts scoring."
      windows={items.map((w) => ({
        key: `${w.streamId}-${w.seq}`,
        url: liveWindowUrl(cameraId, w.streamId, w.seq),
        explainPath: liveExplainPath(cameraId, w.streamId, w.seq),
        title: `#${w.seq} at ${w.time} · ${w.model_id}`,
        rawPct: w.raw_pct,
        smoothedPct: w.smoothed_pct,
        threshold,
        tags: windowTags(w),
      }))}
    />
  );
}
