"""Person counts (YOLO), exact + near-duplicate grouping and thumbnails.

Reads every clips_*.zip / manifest_*.csv found under /kaggle/input.
Writes manifest_indexed.csv, thumbs.zip, index_report.json.
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
import os
import zipfile
from collections import Counter, defaultdict
from multiprocessing import Pool

import cv2
import numpy as np

CLIPS = "/tmp/clips"
WORK = "/kaggle/working"
BINS = [("S", 4), ("M", 15), ("C", 40), ("D", 10 ** 9)]
HASH_DIST = 8          # mean Hamming distance over 3 keyframes (of 64 bits)
MAX_GROUP_FRAC = 0.05  # tighten the threshold if one near-duplicate group exceeds this


def density_bin(n: float) -> str:
    return next(b for b, hi in BINS if n <= hi)


def phash(gray):
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(small)[:8, :8].flatten()
    return d > np.median(d[1:])


def read_all(path):
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    cap.release()
    return out


def analyse(path):
    """-> (clip_id, md5, 3x64 hash bits, 3 valid flags, 6 frames, thumbnail jpg)."""
    cv2.setNumThreads(0)
    clip_id = os.path.splitext(os.path.basename(path))[0]
    with open(path, "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    frames = read_all(path)
    if not frames:
        return clip_id, md5, None, None, None, None
    n = len(frames)
    keys = [frames[int(q * (n - 1))] for q in (0.1, 0.5, 0.9)]
    grays = [cv2.cvtColor(k, cv2.COLOR_BGR2GRAY) for k in keys]
    bits = np.stack([phash(g) for g in grays])
    valid = np.array([g.std() > 8 for g in grays])  # flat frames hash meaninglessly
    six = [frames[int((i + 0.5) / 6 * n)] for i in range(6)]
    mid = keys[1]
    th = cv2.resize(mid, (int(mid.shape[1] * 180 / mid.shape[0]), 180))
    _, jpg = cv2.imencode(".jpg", th, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return clip_id, md5, bits, valid, six, jpg.tobytes()


class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def near_pairs(bits, valid, thresh):
    """bits (N,3,64) bool -> pairs with mean distance <= thresh (all 3 frames usable)."""
    usable = np.where(valid.all(1))[0]
    flat = bits[usable].reshape(len(usable), -1).astype(np.float32) * 2 - 1  # +-1
    pairs = []
    for s in range(0, len(usable), 1000):
        dot = flat[s:s + 1000] @ flat.T
        dist = (flat.shape[1] - dot) / 2 / 3
        a, b = np.where(dist <= thresh)
        a = a + s
        keep = a < b
        pairs += list(zip(usable[a[keep]], usable[b[keep]]))
    return pairs


def main(limit=None):
    import torch
    from ultralytics import YOLO

    rows = []
    for m in sorted(glob.glob("/kaggle/input/**/manifest_*.csv", recursive=True)):
        name = os.path.basename(m)[len("manifest_"):-4]
        zpath = os.path.join(os.path.dirname(m), f"clips_{name}.zip")
        if not os.path.isfile(zpath):
            # Kaggle may auto-extract zips: fall back to a directory with the clips
            print("no zip for", m)
        r = list(csv.DictReader(open(m)))
        if limit:
            r = r[:: max(1, len(r) // limit)][:limit]
        os.makedirs(CLIPS, exist_ok=True)
        if os.path.isfile(zpath):
            with zipfile.ZipFile(zpath) as z:
                for x in r:
                    z.extract(x["clip_file"], CLIPS)
                    x["_path"] = os.path.join(CLIPS, x["clip_file"])
        else:
            found = {os.path.basename(p): p for p in glob.glob(os.path.dirname(m) + "/**/*.mp4", recursive=True)}
            for x in r:
                x["_path"] = found[x["clip_file"]]
        for x in r:
            x["ingest"] = name
        print(name, len(r), "clips", flush=True)
        rows += r
    assert rows, "no ingest outputs found"
    assert len({r["clip_id"] for r in rows}) == len(rows), "duplicate clip_id"

    model = YOLO("yolo11s.pt")
    bits = np.zeros((len(rows), 3, 64), bool)
    valid = np.zeros((len(rows), 3), bool)
    pos = {r["clip_id"]: i for i, r in enumerate(rows)}
    thumbs = zipfile.ZipFile(os.path.join(WORK, "thumbs.zip"), "w", zipfile.ZIP_STORED)
    bad = []

    def run(imgs, size):
        gpu = torch.cuda.is_available()
        out = []
        for s in range(0, len(imgs), 32):
            res = model.predict(imgs[s:s + 32], imgsz=size, conf=0.2, classes=[0], device=0 if gpu else "cpu",
                                half=gpu, verbose=False, max_det=500)
            out += [len(r.boxes) for r in res]
        return out

    def tiles(f):
        h, w = f.shape[:2]
        return [f[y:y + h // 2, x:x + w // 2] for y in (0, h - h // 2) for x in (0, w - w // 2)]

    def detect(batch):
        # Clips are 360p, where people in dense scenes are tiny: count on the whole
        # frame AND on four upscaled quadrants, keep the larger.
        imgs = [f for _, six in batch for f in six]
        full = run(imgs, 960)
        quad = run([t for f in imgs for t in tiles(f)], 960)
        for k, (i, six) in enumerate(batch):
            counts = [max(full[k * 6 + j], sum(quad[(k * 6 + j) * 4:(k * 6 + j) * 4 + 4])) for j in range(6)]
            rows[i]["person_count_median"] = int(round(float(np.median(counts))))
            rows[i]["person_count_max"] = int(max(counts))
            rows[i]["density_bin"] = density_bin(rows[i]["person_count_median"])

    batch = []
    with Pool(os.cpu_count()) as pool:
        for n, (cid, md5, b, v, six, jpg) in enumerate(pool.imap(analyse, [r["_path"] for r in rows], chunksize=2)):
            i = pos[cid]
            rows[i]["md5"] = md5
            if six is None:
                bad.append(cid)
                continue
            bits[i], valid[i] = b, v
            thumbs.writestr(cid + ".jpg", jpg)
            batch.append((i, six))
            if len(batch) == 8:
                detect(batch)
                batch = []
            if (n + 1) % 500 == 0:
                print(f"indexed {n + 1}/{len(rows)}", flush=True)
    if batch:
        detect(batch)
    thumbs.close()

    # ---- grouping: exact duplicates, near duplicates, shared scene
    thresh = HASH_DIST
    while True:
        dsu = DSU(len(rows))
        pairs = near_pairs(bits, valid, thresh)
        for a, b in pairs:
            dsu.union(a, b)
        sizes = Counter(dsu.find(i) for i in range(len(rows)))
        biggest = max(sizes.values()) / len(rows)
        print(f"hash<= {thresh}: {len(pairs)} pairs, biggest near-dup group {biggest:.1%}", flush=True)
        if biggest <= MAX_GROUP_FRAC or thresh <= 2:
            break
        thresh -= 2
    cross = Counter(tuple(sorted((rows[a]["source_dataset"], rows[b]["source_dataset"]))) for a, b in pairs
                    if rows[a]["source_dataset"] != rows[b]["source_dataset"])
    phash_group = [dsu.find(i) for i in range(len(rows))]
    for key in ("md5", "scene_id"):
        first = {}
        for i, r in enumerate(rows):
            if r[key] in first:
                dsu.union(first[r[key]], i)
            else:
                first[r[key]] = i
    ids = {}
    for i, r in enumerate(rows):
        r["phash_cluster_id"] = phash_group[i]
        r["group_id"] = ids.setdefault(dsu.find(i), len(ids))

    # exact duplicates: keep one copy; conflicting labels -> drop all copies
    by_md5 = defaultdict(list)
    for r in rows:
        r["drop_reason"] = "unreadable" if r["clip_id"] in bad else ""
        by_md5[r["md5"]].append(r)
    for g in by_md5.values():
        if len(g) > 1:
            conflict = len({r["label"] for r in g}) > 1
            for r in (g if conflict else g[1:]):
                r["drop_reason"] = "exact_dup_label_conflict" if conflict else "exact_duplicate"
    # near-identical pictures with opposite labels from DIFFERENT sources: review
    conflicts = [(rows[a]["clip_id"], rows[b]["clip_id"]) for a, b in pairs
                 if rows[a]["label"] != rows[b]["label"] and rows[a]["source_dataset"] != rows[b]["source_dataset"]]

    for r in rows:
        r.pop("_path", None)
        r.setdefault("person_count_median", "")
        r.setdefault("person_count_max", "")
        r.setdefault("density_bin", "")
    with open(os.path.join(WORK, "manifest_indexed.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    group_sizes = Counter(r["group_id"] for r in rows)
    report = {
        "clips": len(rows), "unreadable": len(bad), "hash_threshold": thresh,
        "groups": len(group_sizes), "largest_groups": group_sizes.most_common(10),
        "dropped": dict(Counter(r["drop_reason"] for r in rows if r["drop_reason"])),
        "cross_source_near_dups": {" ~ ".join(k): v for k, v in cross.items()},
        "cross_source_label_conflicts": len(conflicts), "conflict_samples": conflicts[:60],
        "crosstab_label_bin": {f"{k[0]}/{k[1]}": v for k, v in sorted(Counter((r["label"], r["density_bin"]) for r in rows).items())},
        "crosstab_source_label_bin": {"/".join(k): v for k, v in sorted(Counter((r["source_dataset"], r["label"], r["density_bin"]) for r in rows).items())},
    }
    with open(os.path.join(WORK, "index_report.json"), "w") as f:
        json.dump(report, f, indent=2, default=int)
    print(json.dumps(report, indent=2, default=int))
    print("INDEX DONE")
