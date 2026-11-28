"""Turn any source (video file or frame folder) into standard clips.

Standard clip: 15 fps, short side <= 360 px, 48 frames (3.2 s), H.264, no audio.
One manifest row per clip.  Clips are zipped (stored) because Kaggle kernel
outputs handle a few large files far better than thousands of small ones.

A task is a dict:
  path        video file path, OR
  frames      sorted list of image paths (needs src_fps)
  src_fps     native fps for frame folders
  source, label ("normal"|"dangerous"), orig_label, video_id, scene_id,
  camera_type, license, redistributable
  max_clips   clips to take from this source video
  segments    optional [(start_s, end_s)]: clips lie inside these
"""
from __future__ import annotations

import csv
import json
import math
import os
import random
import shutil
import subprocess
import traceback
import zipfile
from collections import Counter, defaultdict
from multiprocessing import Pool

import cv2
import numpy as np

FPS = 15
CLIP_FRAMES = 48
MIN_FRAMES = 17  # 1 priming frame + 16 model frames
SHORT_SIDE = 360
TMP = "/tmp/safespace_ingest"  # Kaggle: /tmp has far more space than /kaggle/working
WORK = "/kaggle/working" if os.path.isdir("/kaggle") else "./out"

FIELDS = [
    "clip_id", "label", "orig_label", "source_dataset", "source_video_id", "scene_id",
    "start_s", "end_s", "n_frames", "fps", "width", "height", "camera_type",
    "license", "redistributable", "clip_file",
]


def _resize(frame):
    h, w = frame.shape[:2]
    scale = min(1.0, SHORT_SIDE / float(min(h, w)))
    nw, nh = int(round(w * scale)) // 2 * 2, int(round(h * scale)) // 2 * 2
    if (nw, nh) != (w, h):
        frame = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    return frame


class _Source:
    """Random access by source-frame index with cheap forward reads."""

    def __init__(self, task):
        self.frames = task.get("frames")
        self.cap = None
        self.cache = None
        if self.frames:
            self.n = len(self.frames)
            self.fps = float(task["src_fps"])
            return
        self.cap = cv2.VideoCapture(task["path"])
        if not self.cap.isOpened():
            raise IOError("cannot open video")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and math.isfinite(fps) and 1 < fps < 240 else 30.0
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.pos = 0
        if self.n <= 0:  # unknown length: decode (capped at ~2 min)
            self.cache = []
            while len(self.cache) < int(self.fps * 120):
                ok, f = self.cap.read()
                if not ok:
                    break
                self.cache.append(_resize(f))
            self.n = len(self.cache)

    def read(self, indices):
        """Yield frames for ascending source indices (repeats allowed)."""
        last_i, last_f = None, None
        for i in indices:
            if i == last_i:
                yield last_f
                continue
            if self.frames:
                f = cv2.imread(self.frames[i])
                f = None if f is None else _resize(f)
            elif self.cache is not None:
                f = self.cache[i]
            else:
                if i < self.pos or i - self.pos > 120:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                    self.pos = i
                while self.pos < i:
                    self.cap.grab()
                    self.pos += 1
                ok, f = self.cap.read()
                self.pos += 1
                f = _resize(f) if ok else None
            if f is None:
                f = last_f  # truncated tail: hold last frame
            if f is None:
                raise IOError(f"no frame at {i}")
            last_i, last_f = i, f
            yield f

    def close(self):
        if self.cap is not None:
            self.cap.release()


def plan_windows(duration_s, max_clips, segments=None):
    """Start indices (on the 15 fps timeline) and length of non-overlapping clips."""
    total = int(duration_s * FPS)
    if total < MIN_FRAMES:
        return []
    if segments is None:
        length = min(CLIP_FRAMES, total)
        windows = [(s, length) for s in range(0, total - length + 1, length)]
    else:
        # Clips lie entirely inside a labelled event, so no calm frames get the
        # event's label.  Events shorter than a clip become a shorter clip.
        windows = []
        for st, e in sorted(segments):
            a, b = int(math.ceil(max(0.0, st) * FPS)), min(total, int(e * FPS))
            if b - a < MIN_FRAMES:
                continue
            length = min(CLIP_FRAMES, b - a)
            n = (b - a) // length
            offset = (b - a - n * length) // 2
            windows += [(a + offset + k * length, length) for k in range(n)]
    if len(windows) > max_clips:
        step = len(windows) / float(max_clips)
        windows = [windows[int(step * (k + 0.5))] for k in range(max_clips)]
    return windows


def _encode(path, frames):
    h, w = frames[0].shape[:2]
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
           "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-threads", "1", path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    buf = b"".join((f if f.shape[:2] == (h, w) else cv2.resize(f, (w, h))).tobytes() for f in frames)
    _, err = p.communicate(buf)
    if p.returncode != 0:
        raise IOError("ffmpeg: " + err.decode(errors="ignore")[-300:])
    return w, h


def process_task(args):
    idx, task, clip_dir = args
    cv2.setNumThreads(0)
    rows = []
    try:
        src = _Source(task)
        windows = plan_windows(src.n / src.fps, task["max_clips"], task.get("segments"))
        for k, (start, length) in enumerate(windows):
            # source frame shown at each 15 fps timestamp
            ids = [min(src.n - 1, int(math.floor((start + j) * src.fps / FPS + 1e-6))) for j in range(length)]
            frames = list(src.read(ids))
            clip_id = f"{task['source']}_{idx:05d}_{k:02d}".lower()
            w, h = _encode(os.path.join(clip_dir, clip_id + ".mp4"), frames)
            rows.append(dict(
                clip_id=clip_id, label=task["label"], orig_label=task["orig_label"],
                source_dataset=task["source"], source_video_id=task["video_id"],
                scene_id=f"{task['source']}:{task['scene_id']}",
                start_s=round(start / FPS, 3), end_s=round((start + length) / FPS, 3),
                n_frames=length, fps=FPS, width=w, height=h,
                camera_type=task.get("camera_type", "cctv"), license=task.get("license", "research"),
                redistributable=task.get("redistributable", False), clip_file=clip_id + ".mp4"))
        src.close()
        err = None if windows else "no usable window"
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    return rows, err, task.get("path") or (task.get("frames") or ["?"])[0], task["source"]


def cap_per_scene(tasks, max_clips_per_scene=30, seed=42):
    """Drop tasks once a (source, scene) has enough planned clips."""
    rng = random.Random(seed)
    order = list(tasks)
    rng.shuffle(order)
    used = Counter()
    out = []
    for t in order:
        key = (t["source"], t["scene_id"], t["label"])
        if used[key] >= max_clips_per_scene:
            continue
        t = dict(t, max_clips=min(t["max_clips"], max_clips_per_scene - used[key]))
        used[key] += t["max_clips"]
        out.append(t)
    return out


def run(name, tasks, limit=None, workers=None, notes=None):
    """Process tasks -> /kaggle/working/{name}.zip + manifest_{name}.csv + report."""
    tasks = sorted(tasks, key=lambda t: (t["source"], t["label"], str(t.get("path") or t.get("frames", [""])[0])))
    found = Counter(f"{t['source']}/{t['label']}" for t in tasks)
    print("tasks found:", dict(found), flush=True)
    if limit:
        rng = random.Random(0)
        groups = defaultdict(list)
        for t in tasks:
            groups[(t["source"], t["label"])].append(t)
        per = max(1, limit // max(1, len(groups)))
        tasks = [t for g in groups.values() for t in rng.sample(g, min(per, len(g)))]
    clip_dir = os.path.join(TMP, name)
    shutil.rmtree(clip_dir, ignore_errors=True)
    os.makedirs(clip_dir)
    os.makedirs(WORK, exist_ok=True)
    rows, errors = [], []
    with Pool(workers or os.cpu_count()) as pool:
        for i, (r, err, path, source) in enumerate(pool.imap_unordered(
                process_task, [(i, t, clip_dir) for i, t in enumerate(tasks)], chunksize=1)):
            rows += r
            if err:
                errors.append({"source": source, "path": path, "error": err})
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(tasks)} videos, {len(rows)} clips, {len(errors)} errors", flush=True)
    rows.sort(key=lambda r: r["clip_id"])
    with open(os.path.join(WORK, f"manifest_{name}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    with zipfile.ZipFile(os.path.join(WORK, f"clips_{name}.zip"), "w", zipfile.ZIP_STORED) as z:
        for r in rows:
            z.write(os.path.join(clip_dir, r["clip_file"]), r["clip_file"])
    shutil.rmtree(clip_dir, ignore_errors=True)
    report = {
        "name": name, "videos_found": dict(found), "videos_processed": len(tasks),
        "clips": dict(Counter(f"{r['source_dataset']}/{r['label']}" for r in rows)),
        "total_clips": len(rows), "errors": len(errors), "error_samples": errors[:40],
        "notes": notes or [], "limit": limit,
    }
    with open(os.path.join(WORK, f"report_{name}.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(json.dumps(report, indent=2, default=str)[:6000])
    print("INGEST DONE", name)
    return report
