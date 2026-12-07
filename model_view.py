"""Keeps the exact frames handed to the model so the dashboard can show them.

A "window" is the 16 prepared 112x112 RGB frames of one forward pass, stored
as one lossless PNG strip (16 frames side by side, oldest first).  The only
thing done to these pixels before the model sees them is dividing by 255.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import uuid
from collections import deque
from datetime import datetime
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

LIVE_WINDOWS_KEPT = 60  # about 30 s at one window every 8 frames of 15 fps
RUNS_KEPT = 6
_RUN_ID = re.compile(r"^\d{8}_\d{6}_[0-9a-f]{8}$")


def strip_png(frames_rgb: List[np.ndarray]) -> bytes:
    strip = np.concatenate(list(frames_rgb), axis=1)
    ok, png = cv2.imencode(".png", cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("Could not encode model-view image.")
    return png.tobytes()


class LiveModelView:
    """Ring buffer of the most recent windows scored for one camera."""

    def __init__(self, maxlen: int = LIVE_WINDOWS_KEPT):
        self._lock = threading.Lock()
        self._items: deque = deque(maxlen=maxlen)
        self._seq = 0
        self.stream_id = uuid.uuid4().hex[:12]

    def add(self, frames: List[np.ndarray], meta: Dict[str, Any]) -> int:
        # Frames are never modified after preparation, so references are enough;
        # PNG encoding happens only if somebody looks.
        with self._lock:
            self._seq += 1
            self._items.append((self._seq, list(frames), dict(meta)))
            return self._seq

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._seq = 0
            self.stream_id = uuid.uuid4().hex[:12]

    def since(self, after: int = 0) -> Dict[str, Any]:
        with self._lock:
            windows = [{**meta, "seq": seq} for seq, _, meta in self._items if seq > after]
            return {"stream_id": self.stream_id, "latest_seq": self._seq, "windows": windows}

    def frames(self, stream_id: str, seq: int) -> Optional[List[np.ndarray]]:
        with self._lock:
            if stream_id != self.stream_id:
                return None
            return next((f for s, f, _ in self._items if s == seq), None)

    def meta(self, stream_id: str, seq: int) -> Optional[Dict[str, Any]]:
        with self._lock:
            if stream_id != self.stream_id:
                return None
            return next((dict(m) for s, _, m in self._items if s == seq), None)

    def png(self, stream_id: str, seq: int) -> Optional[bytes]:
        frames = self.frames(stream_id, seq)
        return None if frames is None else strip_png(frames)


class RunRecorder:
    """Writes the windows of one offline analysis to <root>/<run_id>/.

    <index>.png       the 16 frames of window <index>, exactly as scored
    frames/<n>.jpg    small copy of source frame n, uncropped (one per frame)
    masks/<n>.png     its motion mask (white = changed since the previous frame)
    context.json      per frame: how the crop was chosen; per window: its frames
    """

    def __init__(self, root: str, keep: int = RUNS_KEPT, model_id: Optional[str] = None):
        self.run_id = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}"
        self.directory = os.path.join(root, self.run_id)
        self.count = 0
        self.model_id = model_id
        self._frames: Dict[int, Dict[str, Any]] = {}
        self._windows: List[Optional[List[int]]] = []
        os.makedirs(os.path.join(self.directory, "frames"), exist_ok=True)
        os.makedirs(os.path.join(self.directory, "masks"), exist_ok=True)
        _prune_runs(root, keep, current=self.run_id)

    def add(self, frames: List[np.ndarray], notes: Optional[List[Optional[dict]]] = None) -> None:
        with open(os.path.join(self.directory, f"{self.count:06d}.png"), "wb") as f:
            f.write(strip_png(frames))
        self.count += 1
        if not notes or any(n is None for n in notes):
            self._windows.append(None)
            return
        for note in notes:
            n = int(note["frame"])
            if n in self._frames:
                continue
            ok, jpg = cv2.imencode(".jpg", note["image"], [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                with open(os.path.join(self.directory, "frames", f"{n}.jpg"), "wb") as f:
                    f.write(jpg.tobytes())
            if note.get("mask") is not None:
                ok, png = cv2.imencode(".png", note["mask"])
                if ok:
                    with open(os.path.join(self.directory, "masks", f"{n}.png"), "wb") as f:
                        f.write(png.tobytes())
            self._frames[n] = {
                **{k: v for k, v in note.items() if k not in ("image", "mask")},
                "has_mask": note.get("mask") is not None,
            }
        self._windows.append([int(n["frame"]) for n in notes])

    def finish(self) -> None:
        """Write context.json (call once, after the last window)."""
        data = {
            "model_id": self.model_id,
            "windows": self._windows,
            "frames": {str(k): v for k, v in sorted(self._frames.items())},
        }
        with open(os.path.join(self.directory, "context.json"), "w") as f:
            json.dump(data, f, separators=(",", ":"))

    def discard(self) -> None:
        shutil.rmtree(self.directory, ignore_errors=True)


def _prune_runs(root: str, keep: int, current: str) -> None:
    """Keep the newest `keep` runs (the current one always counts as newest)."""
    others = [d for d in os.listdir(root) if _RUN_ID.match(d) and d != current]
    others.sort(key=lambda d: os.path.getmtime(os.path.join(root, d)))
    for name in others[: max(0, len(others) - (keep - 1))]:
        shutil.rmtree(os.path.join(root, name), ignore_errors=True)


def run_file_path(root: str, run_id: str, kind: str, n: int) -> Optional[str]:
    """frames/<n>.jpg or masks/<n>.png of a run, or None."""
    ext = {"frames": "jpg", "masks": "png"}.get(kind)
    if ext is None or not _RUN_ID.match(run_id) or n < 0:
        return None
    path = os.path.join(root, run_id, kind, f"{n}.{ext}")
    return path if os.path.isfile(path) else None


def run_context(root: str, run_id: str) -> Optional[Dict[str, Any]]:
    if not _RUN_ID.match(run_id):
        return None
    path = os.path.join(root, run_id, "context.json")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)


def load_strip(png_bytes: bytes, n: int = 16) -> List[np.ndarray]:
    """Inverse of strip_png: the exact RGB frames back (PNG is lossless)."""
    bgr = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape[1] % n:
        raise ValueError("Not a model-view strip.")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return [np.ascontiguousarray(f) for f in np.split(rgb, n, axis=1)]


def run_window_path(root: str, run_id: str, index: int) -> Optional[str]:
    """Path of a stored window, or None.  Rejects anything but our own names."""
    if not _RUN_ID.match(run_id) or index < 0:
        return None
    path = os.path.join(root, run_id, f"{index:06d}.png")
    return path if os.path.isfile(path) else None
