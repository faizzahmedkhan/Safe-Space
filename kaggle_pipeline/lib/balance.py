"""Sampling weights that make crowd density uninformative about the label."""
import math
from collections import Counter, defaultdict

import numpy as np


def sample_weights(rows, cfg):
    """Every density bin gets mass ~ sqrt(size), split danger_share / rest, so the
    crowd level on its own carries no information about the label."""
    # Too few dangerous clips above 40 people to balance D alone: C and D are
    # balanced together ("C+"), so a dense scene never implies "safe".
    if cfg.get("merge_cd", True):
        rows = [dict(r, density_bin="C") if r["density_bin"] == "D" else r for r in rows]
    cells = Counter((r["label"], r["density_bin"]) for r in rows)
    bins = Counter(r["density_bin"] for r in rows)
    scenes = Counter((r["label"], r["density_bin"], r["scene_id"]) for r in rows)
    scene_norm = defaultdict(float)
    for (l, b, s), n in scenes.items():
        scene_norm[(l, b)] += math.sqrt(n)
    w = []
    for r in rows:
        l, b, s = r["label"], r["density_bin"], r["scene_id"]
        share = cfg["danger_share"] if l == "dangerous" else 1 - cfg["danger_share"]
        if ("dangerous", b) not in cells or ("normal", b) not in cells:
            share = 0.5 * share  # one-sided bin: down-weight, it cannot be balanced
        mass = math.sqrt(bins[b]) * share * cfg["cell_boost"].get(f"{l}/{b}", 1.0)
        n = scenes[(l, b, s)]
        w.append(mass * (math.sqrt(n) / scene_norm[(l, b)]) / n)
    w = np.array(w)
    w /= w.sum()
    w = np.minimum(w, 10.0 / len(w))  # no clip drawn > ~10x average
    w /= w.sum()
    for src, cap in cfg["source_cap"].items():
        m = np.array([r["source_dataset"] == src for r in rows])
        cur = w[m].sum()
        if cur > cap:
            w[m] *= cap / cur
            w[~m] *= (1 - cap) / (1 - cur)
    return w
