"""Leakage-free split, count-only shortcut probe and review sheets (runs on the Mac).

  ~/.local/kaggle-env/bin/python split.py
Reads out/index/{manifest_indexed.csv,thumbs.zip} and label_overrides.csv.
Writes out/manifest_final.csv, out/split_report.json, out/sheets/*.jpg.
"""
import csv
import json
import os
import random
import sys
import zipfile
from collections import Counter

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict, StratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
from balance import sample_weights  # noqa: E402

OUT = os.path.join(HERE, "out")
UNSEEN = {"BusViolence", "ViolentFlows"}
TRAIN_ONLY = {"Kinetics"}  # broadcast footage: never counts towards test scores
SEED = 42


def probe(rows, weights=None):
    """AUC of predicting the label from the person count alone (0.5 = no shortcut)."""
    x = np.log1p([[float(r["person_count_median"]), float(r["person_count_max"])] for r in rows])
    y = np.array([r["label"] == "dangerous" for r in rows])
    w = np.ones(len(rows)) if weights is None else np.asarray(weights) * len(rows)
    # person count enters as bin one-hot too, so non-monotonic shortcuts are visible
    bins = np.array([[r["density_bin"] == b for b in "SMCD"] for r in rows], float)
    x = np.hstack([x, bins])
    pred = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(x, y):
        m = LogisticRegression(max_iter=2000).fit(x[tr], y[tr], sample_weight=w[tr])
        pred[te] = m.predict_proba(x[te])[:, 1]
    return float(roc_auc_score(y, pred, sample_weight=w))


def crosstab(rows):
    return {f"{k[0]}/{k[1]}/{k[2]}": v for k, v in
            sorted(Counter((r["split"], r["label"], r["density_bin"]) for r in rows).items())}


def sheets(rows, thumbs):
    d = os.path.join(OUT, "sheets")
    os.makedirs(d, exist_ok=True)
    rng = random.Random(SEED)
    z = zipfile.ZipFile(thumbs)

    def draw(name, items):
        tiles = []
        for r in items:
            img = cv2.imdecode(np.frombuffer(z.read(r["clip_id"] + ".jpg"), np.uint8), 1)
            img = cv2.resize(img, (300, 180))
            cv2.rectangle(img, (0, 0), (300, 16), (0, 0, 0), -1)
            cv2.putText(img, f"{r['clip_id']} {r['orig_label'][:12]} n={r['person_count_median']}", (2, 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
            tiles.append(img)
        if tiles:
            while len(tiles) % 4:
                tiles.append(np.zeros_like(tiles[0]))
            cv2.imwrite(os.path.join(d, name + ".jpg"),
                        np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))

    kept = [r for r in rows if r["split"] != "drop"]
    for label in ("normal", "dangerous"):
        for b in "SMCD":
            c = [r for r in kept if r["label"] == label and r["density_bin"] == b]
            draw(f"cell_{label}_{b}", rng.sample(c, min(16, len(c))))
    for src in sorted({r["source_dataset"] for r in kept}):
        c = [r for r in kept if r["source_dataset"] == src and r["label"] == "normal" and r["density_bin"] in "CD"]
        draw(f"crowdnormal_{src}", rng.sample(c, min(24, len(c))))


def main():
    rows = list(csv.DictReader(open(os.path.join(OUT, "index", "manifest_indexed.csv"))))
    ov_path = os.path.join(HERE, "label_overrides.csv")
    overrides = {r["clip_id"]: r for r in csv.DictReader(open(ov_path))} if os.path.exists(ov_path) else {}
    for r in rows:
        r["split"] = "drop" if r["drop_reason"] else ""
        o = overrides.get(r["clip_id"])
        if o:
            if o["new_label"] == "drop":
                r["split"], r["drop_reason"] = "drop", "override: " + o["reason"]
            else:
                r["label"] = o["new_label"]
    live = [r for r in rows if r["split"] != "drop"]

    unseen_groups = {r["group_id"] for r in live if r["source_dataset"] in UNSEEN}
    for r in live:
        if r["source_dataset"] in UNSEEN:
            r["split"] = "test_unseen_source"
        elif r["group_id"] in unseen_groups:
            r["split"], r["drop_reason"] = "drop", "near-duplicate of unseen-source test"
    train_only_groups = {r["group_id"] for r in live if r["source_dataset"] in TRAIN_ONLY}
    for r in live:
        if not r["split"] and r["group_id"] in train_only_groups:
            r["split"] = "train"

    def take(pool, name):
        y = [r["label"] + r["density_bin"] for r in pool]
        g = [r["group_id"] for r in pool]
        _, fold = next(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(pool, y, g))
        for i in fold:
            pool[i]["split"] = name
        return [r for r in pool if not r["split"]]

    rest = take([r for r in live if not r["split"]], "test")
    rest = take(rest, "val")
    for r in rest:
        r["split"] = "train"

    kept = [r for r in rows if r["split"] != "drop"]
    for key in ("group_id", "scene_id", "md5"):
        seen = {}
        for r in kept:
            assert seen.setdefault(r[key], r["split"]) == r["split"], f"LEAK on {key}={r[key]}"

    train = [r for r in kept if r["split"] == "train"]
    w = sample_weights(train, dict(cell_boost={}, source_cap={}, danger_share=0.5))
    scvd = [r for r in kept if r["source_dataset"] == "SCVD"]
    report = {
        "rows": len(rows), "kept": len(kept),
        "splits": dict(Counter(r["split"] for r in rows)),
        "dropped": dict(Counter(r["drop_reason"].split(":")[0] for r in rows if r["split"] == "drop")),
        "crosstab_split_label_bin": crosstab(kept),
        "sources": {f"{k[0]}/{k[1]}/{k[2]}": v for k, v in sorted(Counter(
            (r["source_dataset"], r["split"], r["label"]) for r in kept).items())},
        "probe_auc_SCVD_only": probe(scvd) if len(scvd) > 50 else None,
        "probe_auc_train_raw": probe(train),
        "probe_auc_train_sampled": probe(train, w),
        "scvd_mean_person_count": {l: float(np.mean([float(r["person_count_median"]) for r in scvd if r["label"] == l]))
                                   for l in ("normal", "dangerous")} if scvd else None,
        "leakage_check": "passed (group_id, scene_id, md5)",
    }
    with open(os.path.join(OUT, "manifest_final.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    json.dump(report, open(os.path.join(OUT, "split_report.json"), "w"), indent=2)
    print(json.dumps(report, indent=2))
    sheets(rows, os.path.join(OUT, "index", "thumbs.zip"))


if __name__ == "__main__":
    main()
