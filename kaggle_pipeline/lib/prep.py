"""Clips -> model-ready frames using the LIVE preprocessing (frame_prep).

Reads manifest_final.csv (code dataset) and clips_*.zip (ingest outputs).
Writes prep_XXX.npy shards, uint8 (N, 47, 112, 112, 3) RGB, and prep_index.csv
(manifest rows + shard, idx).  Frame 0 of each clip only primes the motion
detector, exactly as in the live loop.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import zipfile
from multiprocessing import Pool

import cv2
import numpy as np

from frame_prep import prepare_for_model

CLIPS = "/tmp/clips"
WORK = "/kaggle/working"
T = 47
SHARD = 500


def prep_clip(path):
    cv2.setNumThreads(0)
    cap = cv2.VideoCapture(path)
    prev, out, i = None, [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb, _meta, prev = prepare_for_model(frame, prev, person_box_cache=None, run_person_detector=False)
        if i > 0:
            out.append(rgb)
        i += 1
    cap.release()
    if not out:
        return None
    while len(out) < T:
        out.append(out[-1])
    return np.stack(out[:T])


def main(limit=None):
    manifest = glob.glob("/kaggle/input/**/manifest_final.csv", recursive=True)[0]
    rows = [r for r in csv.DictReader(open(manifest)) if r["split"] not in ("", "drop")]
    if limit:
        rows = rows[:: max(1, len(rows) // limit)][:limit]
    want = {r["clip_file"] for r in rows}
    paths = {}
    os.makedirs(CLIPS, exist_ok=True)
    for z in glob.glob("/kaggle/input/**/clips_*.zip", recursive=True):
        with zipfile.ZipFile(z) as zf:
            for n in zf.namelist():
                if n in want:
                    zf.extract(n, CLIPS)
                    paths[n] = os.path.join(CLIPS, n)
    for p in glob.glob("/kaggle/input/**/*.mp4", recursive=True):
        if os.path.basename(p) in want:
            paths.setdefault(os.path.basename(p), p)
    missing = want - set(paths)
    assert not missing, f"{len(missing)} clips missing, e.g. {list(missing)[:5]}"
    index = []
    with Pool(os.cpu_count()) as pool:
        for s in range(0, len(rows), SHARD):
            chunk = rows[s:s + SHARD]
            name = f"prep_{s // SHARD:03d}.npy"
            arr = np.lib.format.open_memmap(os.path.join(WORK, name), mode="w+", dtype=np.uint8,
                                            shape=(len(chunk), T, 112, 112, 3))
            for j, a in enumerate(pool.imap(prep_clip, [paths[r["clip_file"]] for r in chunk], chunksize=4)):
                assert a is not None, chunk[j]["clip_id"]
                arr[j] = a
                index.append(dict(chunk[j], shard=name, idx=j))
            arr.flush()
            del arr
            for r in chunk:
                p = paths[r["clip_file"]]
                if p.startswith(CLIPS):
                    os.remove(p)
            print(f"{name}: {s + len(chunk)}/{len(rows)}", flush=True)
    with open(os.path.join(WORK, "prep_index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(index[0].keys()))
        w.writeheader()
        w.writerows(index)
    # parity check with the app's tensor conversion
    from inference_core import preprocess_clip
    a = np.load(os.path.join(WORK, index[0]["shard"]), mmap_mode="r")[0]
    t = preprocess_clip(list(a[:16]))
    assert tuple(t.shape) == (3, 16, 112, 112) and 0 <= float(t.min()) and float(t.max()) <= 1
    print(json.dumps({"clips": len(index), "tensor": list(t.shape)}))
    print("PREP DONE")
