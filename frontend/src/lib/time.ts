// The engine stamps local time as "2026-08-06_05-32-48".
const STAMP = /(\d{4})-(\d{2})-(\d{2})[-_ T](\d{2})[-_:](\d{2})[-_:](\d{2})/;

export function parseStamp(raw: string): Date {
  const m = STAMP.exec(raw);
  if (!m) return new Date(NaN);
  const [y, mo, d, h, mi, s] = m.slice(1).map(Number);
  return new Date(y, mo - 1, d, h, mi, s);
}

export const clock = (d: Date) => d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
export const clockSeconds = (d: Date) =>
  d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit", second: "2-digit" });

export function dayLabel(d: Date, now = new Date()): string {
  const midnight = (x: Date) => new Date(x.getFullYear(), x.getMonth(), x.getDate()).getTime();
  const days = Math.round((midnight(now) - midnight(d)) / 86_400_000);
  if (days === 0) return "Today";
  if (days === 1) return "Yesterday";
  return d.toLocaleDateString([], {
    weekday: "long",
    day: "numeric",
    month: "long",
    ...(d.getFullYear() === now.getFullYear() ? {} : { year: "numeric" }),
  });
}

/** "Today", "Yesterday" or "Nov 30": for narrow columns. */
export function shortDay(d: Date, now = new Date()): string {
  const label = dayLabel(d, now);
  return label === "Today" || label === "Yesterday"
    ? label
    : d.toLocaleDateString([], { day: "numeric", month: "short" });
}

export function duration(sec: number): string {
  const s = Math.max(1, Math.round(sec));
  if (s < 60) return `${s} seconds`.replace(/^1 seconds$/, "1 second");
  const rest = s % 60;
  return rest ? `${Math.floor(s / 60)} min ${rest} s` : `${s / 60} min`;
}

/** Splits a newest-first list into days. */
export function byDay<T extends { timestamp: string }>(items: T[]): { day: string; items: T[] }[] {
  const out: { day: string; items: T[] }[] = [];
  for (const it of items) {
    const day = dayLabel(parseStamp(it.timestamp));
    if (out.at(-1)?.day === day) out.at(-1)!.items.push(it);
    else out.push({ day, items: [it] });
  }
  return out;
}
