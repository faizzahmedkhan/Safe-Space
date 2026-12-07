"use client";

import { useEffect, useState } from "react";
import { fetchRunContext, type RunContext } from "@/lib/models";

/** Crop details of an offline run (null until loaded, or if the run has none). */
export function useRunContext(runId: string | undefined): RunContext | null {
  const [state, setState] = useState<{ runId?: string; ctx: RunContext | null }>({ ctx: null });
  useEffect(() => {
    if (!runId) return;
    const ctrl = new AbortController();
    void fetchRunContext(runId, ctrl.signal).then((ctx) => {
      if (!ctrl.signal.aborted) setState({ runId, ctx });
    });
    return () => ctrl.abort();
  }, [runId]);
  return state.runId === runId ? state.ctx : null;
}
