"use client";

import { useCallback, useEffect, useState } from "react";
import { fetchModels, selectModel, type ModelsResponse } from "@/lib/models";

const POLL_MS = 3000;

/** The backend owns the active model; this keeps the page in step with it. */
export function useModels() {
  const [data, setData] = useState<ModelsResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let stopped = false;
    const load = async () => {
      try {
        const next = await fetchModels();
        if (!stopped) setData(next);
      } catch {
        /* the page already reports an unreachable backend */
      }
    };
    void load();
    const id = setInterval(load, POLL_MS);
    return () => {
      stopped = true;
      clearInterval(id);
    };
  }, []);

  const select = useCallback(async (id: string) => {
    setBusy(true);
    setError(null);
    try {
      setData(await selectModel(id));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not switch model");
    } finally {
      setBusy(false);
    }
  }, []);

  return { data, busy, error, select };
}
