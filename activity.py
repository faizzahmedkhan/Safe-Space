"""Activity log for the person using SafeSpace (pure stdlib).

The system log in main.py is for developers: it is technical and lives in
memory.  This one records the few things a customer needs to look back on
(camera went offline, incident detected, clip reviewed, ...).  Each entry is an
event name plus its facts; the dashboard turns that into a sentence.  Entries
are appended to a JSON-lines file, so they survive a restart.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections import deque
from datetime import datetime
from typing import Any, Deque, Dict, List, Optional

log = logging.getLogger("safespace.activity")

EVENTS = frozenset({
    "monitoring_started",
    "camera_connected", "camera_disconnected", "camera_removed",
    "camera_renamed", "camera_offline", "camera_online", "camera_frozen",
    "camera_unfrozen", "camera_slow", "camera_recovered",
    "incident_detected", "clip_saved", "clip_failed", "incident_reviewed",
})


class ActivityLog:
    def __init__(self, path: str, max_entries: int = 2000):
        self.path = path
        self.max_entries = max_entries
        self._lock = threading.Lock()
        self._entries: Deque[Dict[str, Any]] = deque(maxlen=max_entries)
        self._next_id = 1
        self._load()

    def _load(self) -> None:
        if not os.path.isfile(self.path):
            return
        lines = 0
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    lines += 1
                    try:
                        e = json.loads(line)
                        e["id"] = int(e["id"])
                    except (ValueError, KeyError, TypeError):
                        continue  # a half-written last line after a crash
                    self._entries.append(e)
        except OSError as e:
            log.error("Could not read %s: %s", self.path, e)
        if self._entries:
            self._next_id = self._entries[-1]["id"] + 1
        if lines > len(self._entries):
            self._rewrite()

    def _rewrite(self) -> None:
        tmp = self.path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                for e in self._entries:
                    f.write(json.dumps(e) + "\n")
            os.replace(tmp, self.path)
        except OSError as e:
            log.error("Could not compact %s: %s", self.path, e)

    def add(self, event: str, **facts: Any) -> Dict[str, Any]:
        if event not in EVENTS:
            raise ValueError(f"unknown activity event '{event}'")
        with self._lock:
            entry = {
                "id": self._next_id,
                "timestamp": datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
                "event": event,
                **{k: v for k, v in facts.items() if v is not None},
            }
            self._next_id += 1
            self._entries.append(entry)
            try:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry) + "\n")
            except OSError as e:
                log.error("Could not write %s: %s", self.path, e)
        return entry

    def recent(self, limit: int = 200, before: Optional[int] = None) -> List[Dict[str, Any]]:
        """Newest first.  `before` is the id of the last entry already shown."""
        with self._lock:
            items = [e for e in self._entries if before is None or e["id"] < before]
        return list(reversed(items[-limit:])) if limit > 0 else []
