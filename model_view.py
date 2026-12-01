"""Keeps the exact frames handed to the model so the dashboard can show them.

A "window" is the 16 prepared 112x112 RGB frames of one forward pass, stored
as one lossless PNG strip (16 frames side by side, oldest first).  The only
thing done to these pixels before the model sees them is dividing by 255.
"""

from __future__ import annotations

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

    def png(self, stream_id: str, seq: int) -> Optional[bytes]:
        with self._lock:
            if stream_id != self.stream_id:
                return None
            frames = next((f for s, f, _ in self._items if s == seq), None)
        return None if frames is None else strip_png(frames)


class RunRecorder:
    """Writes the windows of one offline analysis to <root>/<run_id>/."""

    def __init__(self, root: str, keep: int = RUNS_KEPT):
        self.run_id = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}"
        self.directory = os.path.join(root, self.run_id)
        self.count = 0
        os.makedirs(self.directory, exist_ok=True)
        _prune_runs(root, keep, current=self.run_id)

    def add(self, frames: List[np.ndarray]) -> None:
        with open(os.path.join(self.directory, f"{self.count:06d}.png"), "wb") as f:
            f.write(strip_png(frames))
        self.count += 1

    def discard(self) -> None:
        shutil.rmtree(self.directory, ignore_errors=True)


def _prune_runs(root: str, keep: int, current: str) -> None:
    """Keep the newest `keep` runs (the current one always counts as newest)."""
    others = [d for d in os.listdir(root) if _RUN_ID.match(d) and d != current]
    others.sort(key=lambda d: os.path.getmtime(os.path.join(root, d)))
    for name in others[: max(0, len(others) - (keep - 1))]:
        shutil.rmtree(os.path.join(root, name), ignore_errors=True)


def run_window_path(root: str, run_id: str, index: int) -> Optional[str]:
    """Path of a stored window, or None.  Rejects anything but our own names."""
    if not _RUN_ID.match(run_id) or index < 0:
        return None
    path = os.path.join(root, run_id, f"{index:06d}.png")
    return path if os.path.isfile(path) else None
