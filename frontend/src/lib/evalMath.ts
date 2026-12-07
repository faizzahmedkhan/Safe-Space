import type { EvalRow } from "@/lib/models";

/** Predicted "dangerous" when p >= threshold (the same rule the app uses). */
export type Confusion = { tp: number; fn: number; fp: number; tn: number };
export type Cell = keyof Confusion;

export function cellOf(r: EvalRow, thr: number): Cell {
  const predicted = r[5] >= thr;
  return r[2] === 1 ? (predicted ? "tp" : "fn") : predicted ? "fp" : "tn";
}

export function confusion(rows: EvalRow[], thr: number): Confusion {
  const c: Confusion = { tp: 0, fn: 0, fp: 0, tn: 0 };
  for (const r of rows) c[cellOf(r, thr)]++;
  return c;
}

const div = (a: number, b: number) => (b > 0 ? a / b : NaN);

export type Metrics = {
  n: number;
  accuracy: number;
  precision: number;
  recall: number;
  fpr: number;
  specificity: number;
  f1: number;
  macroF1: number;
};

export function metrics(c: Confusion): Metrics {
  const n = c.tp + c.fn + c.fp + c.tn;
  const precision = div(c.tp, c.tp + c.fp);
  const recall = div(c.tp, c.tp + c.fn);
  const f1 = div(2 * c.tp, 2 * c.tp + c.fp + c.fn);
  // F1 of the "normal" class, treating normal as the positive class.
  const f1Normal = div(2 * c.tn, 2 * c.tn + c.fn + c.fp);
  return {
    n,
    accuracy: div(c.tp + c.tn, n),
    precision,
    recall,
    fpr: div(c.fp, c.fp + c.tn),
    specificity: div(c.tn, c.fp + c.tn),
    f1,
    macroF1: (f1 + f1Normal) / 2,
  };
}

export type RocPoint = { thr: number; fpr: number; tpr: number };

/** ROC curve (one point per distinct score) and its area (trapezoids). */
export function roc(rows: EvalRow[]): { points: RocPoint[]; auc: number } {
  const pos = rows.filter((r) => r[2] === 1).length;
  const neg = rows.length - pos;
  const sorted = [...rows].sort((a, b) => b[5] - a[5]);
  const points: RocPoint[] = [{ thr: Infinity, fpr: 0, tpr: 0 }];
  let tp = 0, fp = 0;
  for (let i = 0; i < sorted.length; i++) {
    if (sorted[i][2] === 1) tp++;
    else fp++;
    if (i === sorted.length - 1 || sorted[i + 1][5] !== sorted[i][5]) {
      points.push({ thr: sorted[i][5], fpr: div(fp, neg) || 0, tpr: div(tp, pos) || 0 });
    }
  }
  let auc = 0;
  for (let i = 1; i < points.length; i++) {
    auc += (points[i].fpr - points[i - 1].fpr) * (points[i].tpr + points[i - 1].tpr) / 2;
  }
  return { points, auc };
}

/** Count of clips per score bin, by true label. */
export function histogram(rows: EvalRow[], bins = 20): { lo: number; hi: number; dangerous: number; normal: number }[] {
  const out = Array.from({ length: bins }, (_, i) => ({ lo: i / bins, hi: (i + 1) / bins, dangerous: 0, normal: 0 }));
  for (const r of rows) {
    const b = Math.min(bins - 1, Math.floor(r[5] * bins));
    if (r[2] === 1) out[b].dangerous++;
    else out[b].normal++;
  }
  return out;
}

export type GroupStat = { key: string; dangerous: number; normal: number; recall: number; fpr: number; c: Confusion };

export function breakdown(rows: EvalRow[], thr: number, keyOf: (r: EvalRow) => string): GroupStat[] {
  const groups = new Map<string, EvalRow[]>();
  for (const r of rows) {
    const k = keyOf(r);
    groups.set(k, [...(groups.get(k) ?? []), r]);
  }
  return [...groups.entries()]
    .map(([key, rs]) => {
      const c = confusion(rs, thr);
      return { key, dangerous: c.tp + c.fn, normal: c.fp + c.tn, recall: div(c.tp, c.tp + c.fn), fpr: div(c.fp, c.fp + c.tn), c };
    })
    .sort((a, b) => b.dangerous + b.normal - (a.dangerous + a.normal));
}
