"""Test bench: recorded, reproducible test runs that can be shown as proof.

A *test* is one video plus what a person says should happen in it (ground
truth).  A *run* is that video scored by one model with one set of settings.
A test can hold several runs (e.g. the same video through v3 and the crowd
model), so results can be compared side by side.

Everything a reviewer needs to trust a result is stored with it:
  * the input: original name / URL, size, SHA-256, resolution, fps, duration
  * the system under test: model id + version (weights hash), every
    threshold, the app's git commit, device, run time and duration
  * the output: incidents, cut clips, the score of every scored window
  * people's words: what happens in the video, observations per run

Verdicts are *derived* (never stored), so correcting the ground truth later
re-grades every run consistently.

Layout (outside uploads/, so disk retention never touches it):
    testbench/<test_id>/test.json
    testbench/<test_id>/video.<ext>
    testbench/<test_id>/runs/<run_id>/<clip>.mp4

Pure Python apart from an optional OpenCV probe, so it is unit-testable.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SCHEMA = 1
RECORD = "test.json"

CATEGORIES = {
    "real_fight": "Real fight",
    "staged_fight": "Staged fight",
    "crowd": "Crowd, normal",
    "close_contact": "Close contact, normal (hugs, play)",
    "normal": "Normal activity",
    "animals": "Animals",
    "accident": "Accident / fall",
    "other": "Other",
}
EXPECTED = {
    "alert": "Should alert",
    "none": "Should stay quiet",
    "explore": "Exploratory (no expectation)",
}

_ID_RE = re.compile(r"^[A-Za-z0-9][\w\-]{0,99}$")
_NAME_RE = re.compile(r"^[\w.\-]{1,200}$")
MAX_TEXT = 4000
MAX_SHORT = 200
MAX_INTERVALS = 50


# ------------------------------------------------------------------ helpers
def is_test_id(value: Any) -> bool:
    return isinstance(value, str) and bool(_ID_RE.fullmatch(value)) and ".." not in value


def is_file_name(value: Any) -> bool:
    return isinstance(value, str) and bool(_NAME_RE.fullmatch(value)) and ".." not in value


def slug(text: str, limit: int = 40) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "-", text or "").strip("-").lower()
    return (s[:limit].strip("-")) or "test"


def new_id(title: str, now: Optional[datetime] = None) -> str:
    now = now or datetime.now()
    return f"{now.strftime('%Y%m%d_%H%M%S')}_{slug(title)}"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_video(path: str) -> Dict[str, Any]:
    """Resolution / fps / duration via OpenCV; empty fields if unavailable."""
    out: Dict[str, Any] = {"width": None, "height": None, "fps": None, "frames": None, "duration_sec": None}
    try:
        import cv2  # local import: keeps this module importable without OpenCV

        cap = cv2.VideoCapture(path)
        try:
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        finally:
            cap.release()
        out.update(width=w or None, height=h or None, fps=round(fps, 3) if fps > 0 else None, frames=n or None)
        if fps > 0 and n > 0:
            out["duration_sec"] = round(n / fps, 2)
    except Exception:
        pass
    return out


_GIT: Optional[Dict[str, Any]] = None


def app_version(repo_dir: str = ".") -> Dict[str, Any]:
    """Git commit of the running code (cached), '+dirty' when there are local edits."""
    global _GIT
    if _GIT is None:
        info: Dict[str, Any] = {"commit": None, "branch": None, "dirty": None}
        try:
            run = lambda *a: subprocess.run(  # noqa: E731
                ["git", *a], cwd=repo_dir, capture_output=True, text=True, timeout=5
            )
            c = run("rev-parse", "--short=10", "HEAD")
            if c.returncode == 0:
                info["commit"] = c.stdout.strip()
                b = run("rev-parse", "--abbrev-ref", "HEAD")
                info["branch"] = b.stdout.strip() if b.returncode == 0 else None
                d = run("status", "--porcelain", "--untracked-files=no")
                info["dirty"] = bool(d.stdout.strip()) if d.returncode == 0 else None
        except Exception:
            pass
        _GIT = info
    return dict(_GIT)


# ------------------------------------------------------------------ validation
def _text(value: Any, limit: int, field: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{field} must be text.")
    value = value.strip()
    if len(value) > limit:
        raise ValueError(f"{field} is too long (max {limit} characters).")
    return value


def parse_intervals(value: Any, duration: Optional[float] = None) -> List[Dict[str, float]]:
    """Ground-truth seconds where violence happens: [{"start":s,"end":e}, ...]
    (also accepts [[s, e], ...] or a JSON string of either).  Sorted, merged
    where they overlap, clipped to the video length when it is known."""
    if value in (None, "", []):
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as e:
            raise ValueError("Ground-truth intervals are not valid JSON.") from e
    if not isinstance(value, list) or len(value) > MAX_INTERVALS:
        raise ValueError(f"Ground-truth intervals must be a list (at most {MAX_INTERVALS}).")
    pairs: List[Tuple[float, float]] = []
    for item in value:
        if isinstance(item, dict):
            s, e = item.get("start"), item.get("end")
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            s, e = item
        else:
            raise ValueError("Each interval needs a start and an end (seconds).")
        try:
            s, e = float(s), float(e)
        except (TypeError, ValueError) as err:
            raise ValueError("Interval start and end must be numbers.") from err
        if s != s or e != e or s < 0 or e <= s:  # NaN, negative or empty
            raise ValueError(f"Interval {s:g}-{e:g} s is not valid (start >= 0, end > start).")
        if duration:
            if s >= duration:
                raise ValueError(f"Interval {s:g}-{e:g} s starts after the video ends ({duration:g} s).")
            e = min(e, duration)
        pairs.append((s, e))
    pairs.sort()
    merged: List[List[float]] = []
    for s, e in pairs:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [{"start": round(s, 2), "end": round(e, 2)} for s, e in merged]


def clean_meta(fields: Dict[str, Any], duration: Optional[float] = None, partial: bool = False) -> Dict[str, Any]:
    """Validate the human-entered fields of a test.  partial=True for PATCH."""
    out: Dict[str, Any] = {}
    if not partial or "title" in fields:
        out["title"] = _text(fields.get("title"), MAX_SHORT, "Title")
        if not out["title"]:
            raise ValueError("Title is required.")
    if not partial or "category" in fields:
        cat = fields.get("category") or "other"
        if cat not in CATEGORIES:
            raise ValueError(f"Unknown category '{cat}'.")
        out["category"] = cat
    if not partial or "expected" in fields:
        exp = fields.get("expected") or "explore"
        if exp not in EXPECTED:
            raise ValueError(f"Expected outcome must be one of {', '.join(EXPECTED)}.")
        out["expected"] = exp
    if not partial or "ground_truth" in fields:
        out["ground_truth"] = parse_intervals(fields.get("ground_truth"), duration)
    for key, limit, label in (
        ("description", MAX_TEXT, "Description"),
        ("tester", MAX_SHORT, "Tester"),
        ("source_url", 2000, "Source URL"),
        ("source_credit", MAX_SHORT, "Source credit"),
    ):
        if not partial or key in fields:
            out[key] = _text(fields.get(key), limit, label)
    if out.get("source_url") and not re.match(r"^https?://\S+$", out["source_url"], re.I):
        raise ValueError("Source URL must start with http:// or https://.")
    if out.get("expected") == "none" and out.get("ground_truth"):
        raise ValueError("A test that should stay quiet cannot have violent intervals.")
    return out


# ------------------------------------------------------------------ results
def run_stats(per_sample_log: Sequence[dict], alert: float, spike: float) -> Dict[str, Any]:
    raws = [float(s.get("raw_score", 0.0)) for s in per_sample_log]
    n = len(raws)
    if not n:
        return {"n_windows": 0, "peak_raw": None, "mean_raw": None, "frac_over_alert": None,
                "frac_over_spike": None, "frac_suitable": None, "n_global_motion": 0}
    return {
        "n_windows": n,
        "peak_raw": round(max(raws), 4),
        "mean_raw": round(sum(raws) / n, 4),
        "frac_over_alert": round(sum(r >= alert for r in raws) / n, 4),
        "frac_over_spike": round(sum(r >= spike for r in raws) / n, 4),
        "frac_suitable": round(sum(bool(s.get("suitable_for_model")) for s in per_sample_log) / n, 4),
        "n_global_motion": sum(bool(s.get("global_motion")) for s in per_sample_log),
    }


def _overlaps(a0: float, a1: float, b0: float, b1: float) -> bool:
    return a0 < b1 and b0 < a1


def verdict(expected: str, ground_truth: Sequence[dict], run: Dict[str, Any]) -> Dict[str, Any]:
    """Grade one run against the test's ground truth.

    status: detected | missed | false_alarm | quiet | observed
    passed: True / False, or None for exploratory tests.
    """
    events = run.get("events") or []
    gt = list(ground_truth or [])
    hits, extra = [], []
    for i, ev in enumerate(events):
        s, e = float(ev["start_sec"]), float(ev["end_sec"])
        (hits if gt and any(_overlaps(s, e, g["start"], g["end"]) for g in gt) else extra).append(i)
    if not gt:
        hits, extra = (list(range(len(events))), []) if expected == "alert" else ([], list(range(len(events))))

    out: Dict[str, Any] = {"n_events": len(events), "hit_events": hits, "extra_events": extra,
                           "covered_intervals": None, "first_alert_delay_sec": None}
    if gt:
        covered = [
            any(_overlaps(float(events[i]["start_sec"]), float(events[i]["end_sec"]), g["start"], g["end"]) for i in hits)
            for g in gt
        ]
        out["covered_intervals"] = sum(covered)
        # Delay: first scored window with an incident open, measured from the
        # start of the first violent interval (event clips are padded, so the
        # window log is the honest clock).
        first = next(
            (float(s["time_sec"]) for s in run.get("per_sample_log") or []
             if s.get("triggered") and any(g["start"] <= float(s["time_sec"]) <= g["end"] + 2.0 for g in gt)),
            None,
        )
        if first is not None:
            out["first_alert_delay_sec"] = round(max(0.0, first - gt[0]["start"]), 2)

    if expected == "alert":
        if hits:
            status, passed = "detected", True
            note = f"Alerted on {out['covered_intervals'] or len(hits)} of {len(gt) or 1} violent part(s)"
            if gt and out["covered_intervals"] < len(gt):
                note += f"; missed {len(gt) - out['covered_intervals']}"
            if extra:
                note += f"; {len(extra)} extra alert(s) outside the violent seconds"
        else:
            status, passed = "missed", False
            note = "No alert during the violent seconds" + (f"; {len(extra)} alert(s) at other times" if extra else "")
    elif expected == "none":
        status, passed = ("quiet", True) if not events else ("false_alarm", False)
        note = "No alerts" if not events else f"{len(events)} false alarm(s)"
    else:
        status, passed = "observed", None
        note = f"{len(events)} alert(s); no expectation set"
    out.update(status=status, passed=passed, note=note)
    return out


def build_run(
    *,
    run_id: str,
    model: Dict[str, Any],
    settings: Dict[str, Any],
    native_fps: Optional[float],
    events: List[dict],
    per_sample_log: List[dict],
    started: float,
    finished: float,
    device: str,
    tester: str = "",
) -> Dict[str, Any]:
    return {
        "run_id": run_id,
        "created_ts": round(started, 3),
        "created_at": datetime.fromtimestamp(started).isoformat(timespec="seconds"),
        "processing_sec": round(finished - started, 1),
        "tester": tester,
        "model": model,
        "settings": settings,
        "app": app_version(),
        "device": device,
        "native_fps": native_fps,
        "events": events,
        "stats": run_stats(per_sample_log, settings["alert_threshold"], settings["spike_threshold"]),
        "per_sample_log": per_sample_log,
        "observations": "",
    }


# ------------------------------------------------------------------ store
class TestBench:
    """One folder per test; test.json is rewritten atomically under a lock."""

    def __init__(self, root: str):
        self.root = root
        os.makedirs(root, exist_ok=True)
        self._lock = threading.RLock()

    # paths
    def dir(self, test_id: str) -> str:
        if not is_test_id(test_id):
            raise ValueError("Invalid test id.")
        return os.path.join(self.root, test_id)

    def video_path(self, rec: Dict[str, Any]) -> str:
        return os.path.join(self.dir(rec["test_id"]), rec["video"]["stored_name"])

    def run_dir(self, test_id: str, run_id: str) -> str:
        if not is_test_id(run_id):
            raise ValueError("Invalid run id.")
        return os.path.join(self.dir(test_id), "runs", run_id)

    def clip_path(self, test_id: str, run_id: str, name: str) -> Optional[str]:
        if not is_file_name(name):
            return None
        p = os.path.join(self.run_dir(test_id, run_id), name)
        return p if os.path.isfile(p) else None

    # create
    def create(self, meta: Dict[str, Any], source_path: str, original_name: str, *,
               source_kind: str, move: bool, now: Optional[datetime] = None) -> Dict[str, Any]:
        """Copy (or move) the video in, fingerprint it and write the record."""
        with self._lock:
            test_id = new_id(meta["title"], now)
            n = 2
            while os.path.exists(os.path.join(self.root, test_id)):
                test_id = f"{new_id(meta['title'], now)}-{n}"
                n += 1
            d = os.path.join(self.root, test_id)
            os.makedirs(os.path.join(d, "runs"))
        ext = os.path.splitext(original_name)[1].lower() or ".mp4"
        stored = f"video{ext}"
        dest = os.path.join(d, stored)
        try:
            (shutil.move if move else shutil.copy2)(source_path, dest)
            info = probe_video(dest)
            video = {
                "original_name": original_name,
                "stored_name": stored,
                "source_kind": source_kind,
                "bytes": os.path.getsize(dest),
                "sha256": sha256_file(dest),
                **info,
            }
            meta = {**meta, "ground_truth": parse_intervals(meta.get("ground_truth"), info.get("duration_sec"))}
            ts = time.time()
            rec = {
                "schema": SCHEMA,
                "test_id": test_id,
                "created_ts": round(ts, 3),
                "created_at": datetime.fromtimestamp(ts).isoformat(timespec="seconds"),
                **meta,
                "video": video,
                "runs": [],
            }
            self._write(rec)
            return rec
        except Exception:
            shutil.rmtree(d, ignore_errors=True)
            raise

    # read / write
    def _write(self, rec: Dict[str, Any]) -> None:
        path = os.path.join(self.dir(rec["test_id"]), RECORD)
        tmp = f"{path}.tmp-{os.getpid()}-{threading.get_ident()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1)
        os.replace(tmp, path)

    def load(self, test_id: str) -> Optional[Dict[str, Any]]:
        if not is_test_id(test_id):
            return None
        path = os.path.join(self.root, test_id, RECORD)
        if not os.path.isfile(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def graded(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        """Record + a verdict per run + availability flags for files."""
        out = dict(rec)
        vp = self.video_path(rec)
        out["video"] = {**rec["video"], "available": os.path.isfile(vp)}
        runs = []
        for r in rec.get("runs", []):
            r = dict(r)
            r["verdict"] = verdict(rec["expected"], rec.get("ground_truth"), r)
            mv = r.get("model_view")
            if mv:
                mv_dir = os.path.join(self.run_dir(rec["test_id"], r["run_id"]), "model_view", str(mv.get("id", "")))
                r["model_view"] = {**mv, "available": bool(mv.get("id")) and os.path.isdir(mv_dir)}
            r["events"] = [
                {**ev, "clip_available": bool(ev.get("clip") and self.clip_path(rec["test_id"], r["run_id"], ev["clip"]))}
                for ev in r.get("events", [])
            ]
            runs.append(r)
        out["runs"] = runs
        return out

    def update_meta(self, test_id: str, fields: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            rec = self.load(test_id)
            if rec is None:
                raise KeyError(test_id)
            rec.update(clean_meta(fields, rec["video"].get("duration_sec"), partial=True))
            if rec["expected"] == "none" and rec.get("ground_truth"):
                raise ValueError("A test that should stay quiet cannot have violent intervals.")
            rec["updated_at"] = datetime.now().isoformat(timespec="seconds")
            self._write(rec)
            return rec

    def add_run(self, test_id: str, run: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            rec = self.load(test_id)
            if rec is None:
                raise KeyError(test_id)
            rec["runs"].append(run)
            self._write(rec)
            return rec

    def update_run(self, test_id: str, run_id: str, observations: Any) -> Dict[str, Any]:
        with self._lock:
            rec = self.load(test_id)
            if rec is None:
                raise KeyError(test_id)
            for r in rec["runs"]:
                if r["run_id"] == run_id:
                    r["observations"] = _text(observations, MAX_TEXT, "Observations")
                    self._write(rec)
                    return rec
            raise KeyError(run_id)

    def delete_run(self, test_id: str, run_id: str) -> Dict[str, Any]:
        with self._lock:
            rec = self.load(test_id)
            if rec is None:
                raise KeyError(test_id)
            keep = [r for r in rec["runs"] if r["run_id"] != run_id]
            if len(keep) == len(rec["runs"]):
                raise KeyError(run_id)
            rec["runs"] = keep
            self._write(rec)
            shutil.rmtree(self.run_dir(test_id, run_id), ignore_errors=True)
            return rec

    def delete(self, test_id: str) -> None:
        with self._lock:
            d = self.dir(test_id)
            if not os.path.isfile(os.path.join(d, RECORD)):
                raise KeyError(test_id)
            shutil.rmtree(d)

    def ids(self) -> List[str]:
        if not os.path.isdir(self.root):
            return []
        return sorted(
            (n for n in os.listdir(self.root) if is_test_id(n) and os.path.isfile(os.path.join(self.root, n, RECORD))),
            reverse=True,
        )

    # listing
    def summaries(self) -> Dict[str, Any]:
        tests, by_model = [], {}
        for test_id in self.ids():
            try:
                rec = self.graded(self.load(test_id))
            except Exception:
                continue  # one unreadable record must not hide the rest
            runs = rec["runs"]
            latest = runs[-1] if runs else None
            tests.append({
                "test_id": test_id,
                "title": rec["title"],
                "category": rec["category"],
                "expected": rec["expected"],
                "tester": rec.get("tester", ""),
                "created_at": rec["created_at"],
                "created_ts": rec["created_ts"],
                "duration_sec": rec["video"].get("duration_sec"),
                "n_runs": len(runs),
                "runs": [
                    {"run_id": r["run_id"], "model_id": r["model"].get("id"), "model_label": r["model"].get("label"),
                     "created_at": r["created_at"], "status": r["verdict"]["status"], "passed": r["verdict"]["passed"],
                     "n_events": r["verdict"]["n_events"], "peak_raw": r["stats"]["peak_raw"]}
                    for r in runs
                ],
                "latest": None if latest is None else {"status": latest["verdict"]["status"],
                                                       "passed": latest["verdict"]["passed"],
                                                       "model_label": latest["model"].get("label")},
            })
            seen = {}  # each model's most recent run on this test
            for r in runs:
                seen[r["model"].get("id") or "?"] = r
            for mid, r in seen.items():
                m = by_model.setdefault(mid, {"model_id": mid, "model_label": r["model"].get("label"),
                                              "tests": 0, "passed": 0, "failed": 0, "observed": 0,
                                              "detected": 0, "missed": 0, "false_alarm": 0, "quiet": 0})
                m["tests"] += 1
                v = r["verdict"]
                if v["status"] != "observed":
                    m[v["status"]] += 1
                if v["passed"] is True:
                    m["passed"] += 1
                elif v["passed"] is False:
                    m["failed"] += 1
                else:
                    m["observed"] += 1
        return {"tests": tests, "by_model": sorted(by_model.values(), key=lambda m: m["model_id"]),
                "categories": CATEGORIES, "expected": EXPECTED}
