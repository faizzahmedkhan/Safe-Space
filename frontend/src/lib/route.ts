"use client";

import { useSyncExternalStore } from "react";

// The views live behind the # so that switching never reloads the page (which
// would silence a ringing alarm) and the Back button still works.
export type Route = { view: "live" | "incidents" | "activity"; id?: string };

function parse(hash: string): Route {
  const [view, id] = hash.replace(/^#\/?/, "").split("/");
  const known = view === "incidents" || view === "activity" ? view : "live";
  try {
    return { view: known, id: id ? decodeURIComponent(id) : undefined };
  } catch {
    return { view: known };
  }
}

export const href = (view: Route["view"], id?: string) => `#${view}${id ? `/${encodeURIComponent(id)}` : ""}`;

export function go(view: Route["view"], id?: string, replace = false) {
  if (!replace) location.hash = href(view, id);
  else {
    history.replaceState(null, "", href(view, id));
    window.dispatchEvent(new HashChangeEvent("hashchange"));
  }
}

function subscribe(cb: () => void) {
  window.addEventListener("hashchange", cb);
  return () => window.removeEventListener("hashchange", cb);
}

export function useRoute(): Route {
  return parse(useSyncExternalStore(subscribe, () => location.hash, () => ""));
}
