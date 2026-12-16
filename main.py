import asyncio
import html as html_lib
import json
import logging
import logging.handlers
import os
import queue
import re
import shutil
import tempfile
import threading
import time
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional
from urllib.parse import parse_qs

import cv2
import torch
import yt_dlp
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from activity import ActivityLog
from bridge_ctl import ensure_lan_bridge
from camera import CameraStream, diagnose_http_camera
from clip_sampler import window_coverage
from evidence_video import make_browser_compatible
from inference_core import (
    CAMERA_TARGET_FPS,
    CLIP_LENGTH,
    INFERENCE_STRIDE,
    POST_ROLL_SECONDS,
    make_tracker,
    preprocess_clip,
    predict_violence,
)
from model_registry import ModelEntry, ModelRegistry
import evaluation
from model_inspect import explain_window
from model_view import LiveModelView, RunRecorder, load_strip, run_context, run_file_path, run_window_path
from retention import prune_dir, retention_budgets
from validators import (
    is_clip_filename,
    is_evidence_filename,
    is_video_filename,
    keys_match,
    parse_origins,
    validate_camera_id,
    validate_host,
    validate_path,
)
from video_analyze import analyze_video_file
from video_calibration import cut_clip, process_video
import testbench
from testbench import TestBench

# ==========================================
# LOGGING (file + console).  add_log() below still feeds the dashboard feed.
# ==========================================
LOG_DIR = os.environ.get("SAFESPACE_LOG_DIR", "logs")


def _setup_logging() -> logging.Logger:
    root = logging.getLogger("safespace")
    if root.handlers:
        return root
    root.setLevel(logging.INFO)
    root.propagate = False
    fmt = logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    root.addHandler(console)
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(
            os.path.join(LOG_DIR, "safespace.log"), maxBytes=5 * 1024 * 1024, backupCount=5, encoding="utf-8"
        )
        fh.setFormatter(fmt)
        root.addHandler(fh)
    except OSError as e:  # read-only checkout etc. - console logging still works
        root.warning("File logging disabled: %s", e)
    return root


_setup_logging()
logger = logging.getLogger("safespace.app")

# --- THRESHOLDS & TIMINGS ---
# The canonical values live in inference_core / thresholds.py and may be
# overridden per model by its JSON sidecar (see load_model).  Everything below
# is read from the active model's thresholds (see MODELS below).
MAX_ALERTS = 500
MAX_LOGS = 200
FRAME_STALE_MS = 2000
# Total evidence-buffer RAM budget shared across ALL cameras, not per camera.
TOTAL_EVIDENCE_BUDGET_MB = 300
WARMUP_RESTART = 12   # scored windows ignored after a connect/restart
WARMUP_GAP = 6        # ... after a frame gap / grab failure
COVERAGE_WARN_PCT = 90.0
WATCHER_STALL_S = 20.0
RECONNECT_INTERVAL_S = 30.0
RETENTION_INTERVAL_S = 3600.0
MAX_UPLOAD_BYTES = int(float(os.environ.get("SAFESPACE_MAX_UPLOAD_MB", "500")) * 1024 * 1024)
MAX_YT_DURATION_S = 15 * 60

# NOTE: the training notebook only ever does `vframes / 255.0` - it never
# applies Kinetics mean/std normalization (see inference_core.preprocess_clip).

ALERTS_FILE = "alerts.json"
ACTIVITY_FILE = "activity.jsonl"
CAMERAS_CONFIG_FILE = "cameras_config.json"
EVIDENCE_DIR = "evidence"
POSTER_DIR = os.path.join(EVIDENCE_DIR, "posters")  # one still per clip
UPLOADS_DIR = "uploads"
MODEL_VIEW_DIR = os.path.join(UPLOADS_DIR, "model_view")  # frames shown to the model
DATA_SAFE = os.path.join("data", "safe")
DATA_UNSAFE = os.path.join("data", "unsafe")

# ---- auth / CORS (F1) ----
API_KEY = os.environ.get("SAFESPACE_API_KEY", "").strip()
AUTH_ENABLED = bool(API_KEY)
CORS_ORIGINS = parse_origins(
    os.environ.get("SAFESPACE_CORS_ORIGINS"),
    ["http://localhost:3000", "http://127.0.0.1:3000"],
)

alert_log: list = []
# F3: alert_log is mutated from the watcher, transcode worker, retention job
# and request threads; every mutation + persist happens under this lock.
alert_lock = threading.RLock()
system_logs: deque = deque(maxlen=MAX_LOGS)
activity = ActivityLog(ACTIVITY_FILE)  # what the customer sees; system_logs is for developers
_stop_evt = threading.Event()


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


_LEVELS = {"info": logging.INFO, "warning": logging.WARNING, "error": logging.ERROR, "alert": logging.WARNING}


def add_log(message: str, level: str = "info", kind: str = "system") -> None:
    entry = {
        "timestamp": _now_iso(),
        "level": level,
        "message": message,
        "kind": kind,
    }
    system_logs.append(entry)
    logging.getLogger(f"safespace.{kind}").log(_LEVELS.get(level, logging.INFO), "%s", message)


def _save_alerts_atomic(alerts: list, path: str) -> None:
    """Callers must hold alert_lock."""
    dir_name = os.path.dirname(path) or "."
    try:
        with tempfile.NamedTemporaryFile("w", dir=dir_name, delete=False, suffix=".tmp") as tmp:
            json.dump(alerts, tmp, indent=2)
            tmp_path = tmp.name
        os.replace(tmp_path, path)
    except Exception as e:
        add_log(f"Could not persist alerts: {e}", level="error", kind="system")


def _persist_alerts() -> None:
    with alert_lock:
        _save_alerts_atomic(alert_log, ALERTS_FILE)


# ==========================================
# 1. LOAD THE BRAIN (System Startup)
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info("Booting AI Core on: %s", device)

# Every selectable model (see model_registry) is loaded once.  The active one
# scores the live cameras; env SAFESPACE_MODEL picks which is active at boot.
# Thresholds come from each model's <model>.json sidecar if present.
MODELS = ModelRegistry(device=device)


def _log_active_model(entry: ModelEntry) -> None:
    t = entry.thresholds
    add_log(
        f"Active model {entry.version} on {device} (alert>={t['alert_threshold']}, spike>={t['spike_threshold']}"
        + (", thresholds from sidecar)" if entry.info["thresholds_from_sidecar"] else ", default thresholds)"),
        kind="system",
    )


_log_active_model(MODELS.active)
if not AUTH_ENABLED:
    add_log(
        "SAFESPACE_API_KEY is not set: API authentication is DISABLED. Anyone who can reach "
        "this server can view feeds and evidence. Set SAFESPACE_API_KEY before exposing it.",
        level="warning",
        kind="system",
    )

if os.path.exists(ALERTS_FILE):
    try:
        with open(ALERTS_FILE, "r") as f:
            alert_log = json.load(f)
    except Exception as e:
        logger.error("Could not load past alerts: %s", e)

os.makedirs(EVIDENCE_DIR, exist_ok=True)
os.makedirs(MODEL_VIEW_DIR, exist_ok=True)
os.makedirs(DATA_SAFE, exist_ok=True)
os.makedirs(DATA_UNSAFE, exist_ok=True)


# ---- clip reviews ----
# The verdict is stored on the alert.  The clip is also copied into data/ so
# train.py can learn from it later.
VERDICT_DIRS = {"false_alarm": DATA_SAFE, "confirmed": DATA_UNSAFE}


def _clip_name(alert: dict) -> str:
    return os.path.basename(alert.get("evidence_file") or "")


def _camera_label(camera_id: str) -> str:
    slot = cameras.get(camera_id)
    return (slot["config"].get("label") if slot else None) or camera_id


def _backfill_reviews() -> None:
    """Clips labelled before verdicts were stored on the alert: read the label
    back from the folder the clip was copied to."""
    changed = False
    with alert_lock:
        for a in alert_log:
            name = _clip_name(a)
            if "review" in a or not name:
                continue
            found = [v for v, d in VERDICT_DIRS.items() if os.path.isfile(os.path.join(d, name))]
            if len(found) == 1:
                a["review"] = {"verdict": found[0], "at": None}
                changed = True
        if changed:
            _save_alerts_atomic(alert_log, ALERTS_FILE)


def _apply_verdict(name: str, verdict: Optional[str]) -> Optional[dict]:
    """Store (or, with None, clear) the verdict and keep exactly one training
    copy of the clip, in the matching folder."""
    src = os.path.join(EVIDENCE_DIR, name)
    have_clip = os.path.isfile(src)
    dests = {v: os.path.join(d, name) for v, d in VERDICT_DIRS.items()}
    if verdict and have_clip:
        shutil.copy2(src, dests[verdict])
    for v, dest in dests.items():
        # With the original gone, a training copy may be the last one: keep it.
        if v != verdict and have_clip:
            _silent_remove(dest)
    review = {"verdict": verdict, "at": _stamp()} if verdict else None
    with alert_lock:
        for a in alert_log:
            if _clip_name(a) == name:
                a["review"] = review
        _save_alerts_atomic(alert_log, ALERTS_FILE)
    return review


_backfill_reviews()


# ==========================================
# 2. EVIDENCE TRANSCODE WORKER (E1)
# ==========================================
# ffmpeg used to run synchronously inside the asyncio watcher, freezing every
# camera while it worked.  Now one background thread drains a queue.
_transcode_q: "queue.Queue[Optional[str]]" = queue.Queue()


def _set_alert_status(path: str, status: str) -> None:
    with alert_lock:
        for a in alert_log:
            if a.get("evidence_file") == path:
                a["status"] = status
        _save_alerts_atomic(alert_log, ALERTS_FILE)


def _note_clip(path: str, ok: bool) -> None:
    name = os.path.basename(path)
    with alert_lock:
        alert = next((a for a in alert_log if _clip_name(a) == name), {})
        camera_id, label = alert.get("camera_id"), alert.get("camera_label")
    activity.add("clip_saved" if ok else "clip_failed", clip=name, camera_id=camera_id, camera=label or camera_id)


def _transcode_worker() -> None:
    while True:
        path = _transcode_q.get()
        if path is None:
            return
        try:
            ok = make_browser_compatible(path, timeout=300)
        except Exception as e:  # never let the worker die
            logger.error("Transcode crashed for %s: %s", path, e)
            ok = False
        _set_alert_status(path, "ready" if ok else "failed")
        _note_clip(path, ok)
        add_log(
            f"Evidence {os.path.basename(path)} " + ("ready." if ok else "could not be transcoded (status failed)."),
            level="info" if ok else "error",
            kind="recording",
        )


def _on_recording_finished(camera_id: str, path: str, ok: bool) -> None:
    """Called from a camera's evidence-writer thread once the file is closed."""
    if ok:
        _set_alert_status(path, "processing")
        _transcode_q.put(path)
    else:
        _set_alert_status(path, "failed")
        _note_clip(path, False)
        add_log(f"[{camera_id}] Evidence file {os.path.basename(path)} could not be written.", level="error", kind="recording")


def _recover_alert_states() -> None:
    """Old alerts have no status (they are playable -> 'ready').  Anything left
    'recording'/'processing' by a crash gets re-queued, or failed if the file
    is gone."""
    changed = False
    with alert_lock:
        for a in alert_log:
            st = a.get("status")
            if st is None:
                a["status"] = "ready"
                changed = True
            elif st in ("recording", "processing"):
                f = a.get("evidence_file") or ""
                if f and os.path.isfile(f):
                    a["status"] = "processing"
                    _transcode_q.put(f)
                else:
                    a["status"] = "failed"
                changed = True
        if changed:
            _save_alerts_atomic(alert_log, ALERTS_FILE)


_recover_alert_states()


# ==========================================
# 3. CAMERA MANAGER
# ==========================================
# Each entry in `cameras` is one independently-running CameraStream plus its
# per-camera bookkeeping (IncidentTracker, warmup, generation, ...).
_cameras_lock = threading.Lock()
cameras: dict = {}


def _default_camera_config() -> dict:
    return {
        "ip": "",
        "port": 8080,
        "path": "/video",
        "wifi_name": "",
        "stream_url": None,
        "capture_url": None,
        "via_bridge": False,
        "source": "none",
        "device_index": 0,
        "label": "",
    }


def _new_camera_slot(camera_id: str, label: str = "") -> dict:
    stream = CameraStream(src=None, target_fps=CAMERA_TARGET_FPS, show_preview=False, soft_fail=True)
    tracker = make_tracker(MODELS.active.thresholds)
    stream.on_recording_finished = lambda path, ok, _cid=camera_id: _on_recording_finished(_cid, path, ok)
    return {
        "camera_id": camera_id,
        "stream": stream,
        "config": {**_default_camera_config(), "label": label or camera_id},
        "tracker": tracker,
        # alias kept for status/preview code: IncidentTracker.history is the rolling score deque
        "score_history": tracker.history,
        "incident_alert": None,
        "model_view": LiveModelView(),
        "generation": stream.get_generation(),
        "warmup_remaining": WARMUP_RESTART,
        "last_scored_t": None,
        "scored_ts": deque(maxlen=40),
        "coverage_pct": None,
        "effective_stride_s": None,
        "last_coverage_warn": 0.0,
        "last_persist": 0.0,
        "manual_stop": False,
        "was_connected": False,
        "lock": threading.Lock(),   # serialises connect/restart vs. the reconnect supervisor
        "health": {"offline": False, "frozen": False, "degraded": False, "stale": False},
    }


def get_camera_or_404(camera_id: str) -> dict:
    slot = cameras.get(camera_id)
    if slot is None:
        raise HTTPException(status_code=404, detail=f"Unknown camera_id '{camera_id}'.")
    return slot


def _save_cameras_config() -> None:
    payload = {cid: slot["config"] for cid, slot in cameras.items()}
    try:
        with tempfile.NamedTemporaryFile("w", dir=".", delete=False, suffix=".tmp") as tmp:
            json.dump(payload, tmp, indent=2)
            tmp_path = tmp.name
        os.replace(tmp_path, CAMERAS_CONFIG_FILE)
    except Exception as e:
        add_log(f"Could not persist camera config: {e}", level="error", kind="system")


def _load_cameras_config() -> dict:
    if not os.path.exists(CAMERAS_CONFIG_FILE):
        return {}
    try:
        with open(CAMERAS_CONFIG_FILE, "r") as f:
            return json.load(f)
    except Exception as e:
        add_log(f"Could not load camera config: {e}", level="error", kind="system")
        return {}


def _rebalance_evidence_budgets() -> None:
    """Re-split TOTAL_EVIDENCE_BUDGET_MB evenly across whatever cameras exist
    right now. Call this any time a camera is added or removed."""
    n = max(1, len(cameras))
    per_camera_mb = TOTAL_EVIDENCE_BUDGET_MB / n
    for slot in cameras.values():
        slot["stream"].set_evidence_budget_mb(per_camera_mb)


def build_stream_url(ip: str, port: int = 8080, path: str = "/video") -> str:
    ip = ip.strip()
    path = path.strip() or "/video"
    if not path.startswith("/"):
        path = "/" + path
    return f"http://{ip}:{port}{path}"


def _saved_source(slot: dict):
    """The source this camera should reconnect to, or None."""
    cfg = slot["config"]
    if cfg.get("source") == "webcam":
        return int(cfg.get("device_index") or 0)
    return cfg.get("capture_url") or cfg.get("stream_url")


# Soft-start: re-create any cameras that were connected last time we ran,
# and try to auto-reconnect ones that had a saved phone stream_url.
_persisted_cameras = _load_cameras_config()
if not _persisted_cameras:
    add_log("No cameras configured yet. Add one from the dashboard.", kind="camera")
else:
    for _camera_id, _cfg in _persisted_cameras.items():
        slot = _new_camera_slot(_camera_id, label=_cfg.get("label", _camera_id))
        slot["config"] = {**_default_camera_config(), **_cfg}
        slot["was_connected"] = True
        cameras[_camera_id] = slot

        _src = _saved_source(slot)
        if _src is None:
            add_log(f"[{_camera_id}] Idle at startup. Connect from the dashboard.", kind="camera")
            continue

        ok, err = slot["stream"].restart(_src)
        slot["generation"] = slot["stream"].get_generation()
        if ok:
            add_log(f"[{_camera_id}] Camera started with src={_src}", kind="camera")
        else:
            add_log(f"[{_camera_id}] Not connected at startup ({err}). Will retry automatically.", level="warning", kind="camera")

_rebalance_evidence_budgets()


# ==========================================
# 4. INCIDENTS (C1-C4): tracker events <-> alerts + evidence
# ==========================================
def _stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def _incident_open(camera_id: str, slot: dict, ev: dict, scene: dict) -> None:
    stream = slot["stream"]
    timestamp = _stamp()
    filename = f"{EVIDENCE_DIR}/incident_{camera_id}_{timestamp}.mp4"
    recording = stream.start_recording(filename)
    alert = {
        "camera_id": camera_id,
        "camera_label": _camera_label(camera_id),
        "timestamp": timestamp,
        "confidence": round(ev["confidence"] * 100, 1),
        "trigger": ev["trigger"],
        "evidence_file": filename,
        "scene": scene,
        "status": "recording" if recording else "failed",
        "peak": round(ev["peak"] * 100, 1),
        "n_triggers": ev["n_triggers"],
        "end_timestamp": None,
        "duration_sec": None,
        "model_version": MODELS.active.version,
    }
    with alert_lock:
        alert_log.append(alert)
        if len(alert_log) > MAX_ALERTS:
            del alert_log[: len(alert_log) - MAX_ALERTS]
        _save_alerts_atomic(alert_log, ALERTS_FILE)
    slot["incident_alert"] = alert
    slot["last_persist"] = time.monotonic()
    activity.add("incident_detected", camera_id=camera_id, camera=alert["camera_label"], clip=_clip_name(alert))
    add_log(
        f"[{camera_id}] INCIDENT OPEN ({ev['trigger']}): physical altercation detected "
        f"({alert['confidence']:.1f}%). "
        + (f"Recording {filename}" if recording else "Evidence recording could not start."),
        level="alert",
        kind="alert",
    )


def _incident_extend(camera_id: str, slot: dict, ev: dict) -> None:
    alert = slot.get("incident_alert")
    if alert is None:
        return
    with alert_lock:
        alert["peak"] = round(ev["peak"] * 100, 1)
        alert["n_triggers"] = ev["n_triggers"]
        if time.monotonic() - slot["last_persist"] > 5.0:  # throttle disk writes
            slot["last_persist"] = time.monotonic()
            _save_alerts_atomic(alert_log, ALERTS_FILE)


def _incident_close(camera_id: str, slot: dict, ev: dict) -> None:
    slot["stream"].stop_recording()   # writer thread finishes -> _on_recording_finished
    alert = slot.get("incident_alert")
    slot["incident_alert"] = None
    if alert is not None:
        with alert_lock:
            alert["end_timestamp"] = _stamp()
            alert["duration_sec"] = round(ev.get("duration", 0.0), 1)
            alert["peak"] = round(ev["peak"] * 100, 1)
            alert["n_triggers"] = ev["n_triggers"]
            alert["close_reason"] = ev["reason"]
            _save_alerts_atomic(alert_log, ALERTS_FILE)
    add_log(
        f"[{camera_id}] Incident closed ({ev['reason']}), {ev.get('duration', 0.0):.0f}s, "
        f"peak {ev['peak']*100:.0f}%, {ev['n_triggers']} trigger(s).",
        kind="recording",
    )


def _apply_events(camera_id: str, slot: dict, events: list, scene: dict) -> None:
    for ev in events:
        kind = ev["type"]
        if kind == "open":
            _incident_open(camera_id, slot, ev, scene)
        elif kind == "extend":
            _incident_extend(camera_id, slot, ev)
        elif kind == "close":
            _incident_close(camera_id, slot, ev)
        elif kind == "spike_unconfirmed":
            logger.info("[%s] Spike at t=%.1f not confirmed by the next window - ignored.", camera_id, ev["spike_t"])
        elif kind == "spike_pending":
            logger.info("[%s] Spike %.0f%% - waiting for confirmation window.", camera_id, ev["score"] * 100)


def _reset_slot_state(camera_id: str, slot: dict, reason: str, warmup: int) -> None:
    """Camera generation changed (restart / frame gap / failure) or the camera
    was lost: forget score history, re-warm. An open incident is closed only on
    a restart or a lost camera; a brief gap keeps it open (see IncidentTracker.reset)."""
    keep = reason not in ("restart", "camera_lost", "model_change", "shutdown", "camera_removed", "disconnect")
    if reason in ("restart", "disconnect"):
        slot["model_view"].clear()  # never show another source's frames
    events = slot["tracker"].reset(time.monotonic(), reason=reason, keep_incident=keep)
    _apply_events(camera_id, slot, events, {})
    slot["warmup_remaining"] = warmup
    slot["last_scored_t"] = None
    slot["scored_ts"].clear()
    slot["coverage_pct"] = None
    slot["effective_stride_s"] = None
    slot["generation"] = slot["stream"].get_generation()


def _update_coverage(camera_id: str, slot: dict) -> None:
    ts = list(slot["scored_ts"])
    window_s = (CLIP_LENGTH - 1) / CAMERA_TARGET_FPS
    slot["coverage_pct"] = window_coverage(ts, window_s=window_s, horizon_s=20.0)
    if len(ts) >= 2:
        recent = ts[-10:]
        slot["effective_stride_s"] = round((recent[-1] - recent[0]) / (len(recent) - 1), 3)
    cov = slot["coverage_pct"]
    if cov is not None and cov < COVERAGE_WARN_PCT and len(ts) >= 10:
        if time.monotonic() - slot["last_coverage_warn"] > 60.0:
            slot["last_coverage_warn"] = time.monotonic()
            add_log(
                f"[{camera_id}] Only {cov:.0f}% of recent video is being scored (effective stride "
                f"{slot['effective_stride_s']}s vs target {INFERENCE_STRIDE / CAMERA_TARGET_FPS:.2f}s). "
                "Short events may be missed - inference is too slow for this many cameras.",
                level="warning",
                kind="system",
            )


# ==========================================
# 5. THE CONSUMER LOOP (Background Worker)
# ==========================================
_watcher_state = {"last_cycle": None}


def _run_inference_batch(model: torch.nn.Module, batch: torch.Tensor) -> torch.Tensor:
    """Blocking model call (run via asyncio.to_thread).  Serialised with every
    other forward pass in the process by inference_core.FORWARD_LOCK."""
    return predict_violence(model, batch)


async def _watcher_cycle(stride_s: float) -> None:
    ready_ids: list = []
    ready_snaps: list = []
    ready_tensors: list = []
    tol = 0.5 / CAMERA_TARGET_FPS  # half a frame of arrival jitter

    for camera_id, slot in list(cameras.items()):
        stream = slot["stream"]
        snap = stream.get_inference_snapshot()

        # A3/C7: any discontinuity (restart, grab failure, frame gap) bumps the
        # camera generation - drop all per-camera state and re-warm.
        if snap["generation"] != slot["generation"]:
            reason = snap["reset_reason"]
            _reset_slot_state(camera_id, slot, reason, WARMUP_RESTART if reason == "restart" else WARMUP_GAP)
            logger.info("[%s] Camera discontinuity (%s) - inference state reset.", camera_id, reason)

        age = snap["age_s"]
        if (not snap["ready"]) or age is None or age > 1.0:
            # A camera that can no longer be observed must not hold an incident open.
            tracker = slot["tracker"]
            if tracker.active and (age is None or age > POST_ROLL_SECONDS):
                _reset_slot_state(camera_id, slot, "camera_lost", WARMUP_GAP)
                add_log(f"[{camera_id}] Incident closed - camera stopped delivering frames.", level="warning", kind="recording")
            continue

        last = slot["last_scored_t"]
        if last is not None and (snap["t_end"] - last) < (stride_s - tol):
            continue

        ready_ids.append(camera_id)
        ready_snaps.append(snap)
        ready_tensors.append(preprocess_clip(snap["frames"]))

    if not ready_tensors:
        return

    batch = torch.stack(ready_tensors).to(device)  # (B, C, T, H, W)
    entry = MODELS.active
    probabilities = await asyncio.to_thread(_run_inference_batch, entry.model, batch)
    if MODELS.active is not entry:
        return  # model switched while scoring; these scores belong to the old one

    for i, camera_id in enumerate(ready_ids):
        slot = cameras.get(camera_id)
        snap = ready_snaps[i]
        if slot is None:
            continue  # camera was removed mid-cycle
        if snap["generation"] != slot["stream"].get_generation():
            continue  # discontinuity happened while scoring; drop this stale result
        current_prob = float(probabilities[i].item())
        t_end = snap["t_end"]
        slot["last_scored_t"] = t_end
        slot["scored_ts"].append(t_end)
        _update_coverage(camera_id, slot)

        window_meta = {
            "time": datetime.now().strftime("%H:%M:%S"),
            "raw_pct": round(current_prob * 100, 1),
            "smoothed_pct": None,
            "suitable": bool(snap["suitable"]),
            "global_motion": bool(snap["global_motion"]),
            "degraded": bool(snap["degraded"]),
            "warmup": slot["warmup_remaining"] > 0,
            "model_id": entry.id,
        }

        if slot["warmup_remaining"] > 0:
            slot["model_view"].add(snap["frames"], window_meta)
            slot["warmup_remaining"] -= 1
            logger.info(
                "[WARMUP][%s] %d steps left. Raw %.1f%% (suppressed)",
                camera_id, slot["warmup_remaining"], current_prob * 100,
            )
            continue

        # Framing rule of the active choice (global-motion blocking is unaffected).
        snap["suitable"] = snap["suitable_ratio"] >= entry.thresholds["suitable_fraction"]
        snap["scene"] = {**snap["scene"], "suitable_for_model": snap["suitable"]}
        window_meta["suitable"] = snap["suitable"]

        tracker = slot["tracker"]
        events = tracker.update(
            t_end,
            current_prob,
            suitable=snap["suitable"],
            degraded=snap["degraded"],
            global_motion=snap["global_motion"],
        )
        avg = tracker.average() or 0.0
        slot["model_view"].add(snap["frames"], {**window_meta, "smoothed_pct": round(avg * 100, 1)})
        logger.info(
            "[%s] raw=%.1f%% avg=%.1f%% scene=%s suitable=%s global=%s degraded=%s incident=%s",
            camera_id, current_prob * 100, avg * 100, snap["scene"].get("method"),
            snap["suitable"], snap["global_motion"], snap["degraded"], tracker.active,
        )
        _apply_events(camera_id, slot, events, snap["scene"])


async def ai_watcher():
    """
    One consumer loop for every camera.  Each cycle (deadline-scheduled, so
    inference time does not stretch the stride):
      1. Take a timestamped snapshot of every camera and sample a 16-frame clip
         on a 15 fps timeline.
      2. Batch every camera that is due into ONE forward pass.
      3. Feed each camera's IncidentTracker, which opens/extends/closes incidents.
    """
    logger.info("[AI WATCHER] Online. Waiting for camera buffers to fill...")
    stride_s = INFERENCE_STRIDE / CAMERA_TARGET_FPS
    # Poll twice per stride so a window is scored as soon as it is due (a
    # camera clock that is a few ms off never costs a whole extra cycle).
    period_s = stride_s / 2.0
    next_deadline = time.monotonic()
    last_error_log = 0.0

    while True:
        _watcher_state["last_cycle"] = time.monotonic()
        try:
            await _watcher_cycle(stride_s)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # keep the watcher alive; surface the failure
            logger.exception("AI watcher cycle failed")
            if time.monotonic() - last_error_log > 30:
                last_error_log = time.monotonic()
                add_log(f"AI watcher error (continuing): {type(e).__name__}: {e}", level="error", kind="system")
        _watcher_state["last_cycle"] = time.monotonic()

        next_deadline += period_s
        delay = next_deadline - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
        else:
            next_deadline = time.monotonic()  # overran: do not try to catch up


def _watcher_age_ms() -> Optional[float]:
    t = _watcher_state["last_cycle"]
    return None if t is None else round((time.monotonic() - t) * 1000, 1)


# ==========================================
# 6. WATCHDOG (E3), RECONNECT SUPERVISOR (E2), RETENTION (F3)
# ==========================================
def _watchdog_tick(state: dict) -> None:
    age = _watcher_age_ms()
    if age is not None:
        stalled = age / 1000.0 > WATCHER_STALL_S
        if stalled and not state["watcher_stalled"]:
            add_log(f"AI watcher has not completed a cycle for {age/1000:.0f}s. Detection may be down.", level="error", kind="system")
        elif not stalled and state["watcher_stalled"]:
            add_log("AI watcher recovered.", kind="system")
        state["watcher_stalled"] = stalled

    for camera_id, slot in list(cameras.items()):
        stream = slot["stream"]
        h = slot["health"]
        offline = stream.offline_since is not None
        if offline and not h["offline"]:
            add_log(f"[{camera_id}] Camera OFFLINE since {stream.get_offline_since_iso()}.", level="error", kind="camera")
            activity.add("camera_offline", camera_id=camera_id, camera=_camera_label(camera_id))
        elif not offline and h["offline"]:
            add_log(f"[{camera_id}] Camera back online.", kind="camera")
            activity.add("camera_online", camera_id=camera_id, camera=_camera_label(camera_id))
        h["offline"] = offline

        frozen = bool(stream.frozen) and stream.is_active()
        if frozen and not h["frozen"]:
            add_log(f"[{camera_id}] Camera FROZEN: the same image has repeated for several seconds.", level="error", kind="camera")
            activity.add("camera_frozen", camera_id=camera_id, camera=_camera_label(camera_id))
        elif not frozen and h["frozen"]:
            add_log(f"[{camera_id}] Camera no longer frozen.", kind="camera")
            activity.add("camera_unfrozen", camera_id=camera_id, camera=_camera_label(camera_id))
        h["frozen"] = frozen

        degraded = bool(stream.degraded) and stream.is_active()
        if degraded and not h["degraded"]:
            add_log(
                f"[{camera_id}] Camera DEGRADED ({stream.get_actual_fps()} fps). Alerts are suppressed until it recovers.",
                level="warning", kind="camera",
            )
            activity.add("camera_slow", camera_id=camera_id, camera=_camera_label(camera_id))
        elif not degraded and h["degraded"]:
            add_log(f"[{camera_id}] Camera frame rate recovered.", kind="camera")
            activity.add("camera_recovered", camera_id=camera_id, camera=_camera_label(camera_id))
        h["degraded"] = degraded

        fage = stream.get_last_frame_age_ms()
        stale = stream.is_active() and fage is not None and fage > 5000
        if stale and not h["stale"]:
            add_log(f"[{camera_id}] No new frames for {fage/1000:.0f}s.", level="warning", kind="camera")
        elif not stale and h["stale"]:
            add_log(f"[{camera_id}] Frames flowing again.", kind="camera")
        h["stale"] = stale


def _watchdog_loop() -> None:
    state = {"watcher_stalled": False}
    while not _stop_evt.wait(2.0):
        try:
            _watchdog_tick(state)
        except Exception:
            logger.exception("watchdog tick failed")


def _reconnect_tick() -> None:
    for camera_id, slot in list(cameras.items()):
        if slot["manual_stop"] or slot["stream"].is_active():
            continue
        src = _saved_source(slot)
        if src is None:
            continue
        if not slot["lock"].acquire(blocking=False):
            continue  # an operator connect is in progress
        try:
            if slot["manual_stop"] or slot["stream"].is_active():
                continue
            add_log(f"[{camera_id}] Auto-reconnect attempt (src={src}).", kind="camera")
            ok, err = slot["stream"].restart(src)
            slot["generation"] = slot["stream"].get_generation()
            _reset_slot_state(camera_id, slot, "restart", WARMUP_RESTART)
            if ok:
                add_log(f"[{camera_id}] Auto-reconnect succeeded.", kind="camera")
            else:
                add_log(f"[{camera_id}] Auto-reconnect failed ({err}). Next attempt in {int(RECONNECT_INTERVAL_S)}s.", level="warning", kind="camera")
        finally:
            slot["lock"].release()


def _reconnect_loop() -> None:
    while not _stop_evt.wait(RECONNECT_INTERVAL_S):
        try:
            _reconnect_tick()
        except Exception:
            logger.exception("reconnect supervisor failed")


def run_retention() -> dict:
    """F3: prune evidence/uploads/calibration by size and age.  Never touches
    evidence of open incidents or clips copied into data/."""
    budgets = retention_budgets()
    with alert_lock:
        protected = {
            os.path.basename(a.get("evidence_file") or "")
            for a in alert_log
            if a.get("status") in ("recording", "processing")
        }
    for d in (DATA_SAFE, DATA_UNSAFE):
        try:
            protected.update(os.listdir(d))
        except OSError:
            pass
    protected.discard("")

    removed = {
        "evidence": prune_dir(EVIDENCE_DIR, *budgets["evidence"], protected_names=protected),
        "uploads": prune_dir(UPLOADS_DIR, *budgets["uploads"], protected_names=protected),
        "calibration": prune_dir(CALIBRATION_DIR, *budgets["calibration"], protected_names=protected),
    }
    if removed["evidence"]:
        gone = set(removed["evidence"])
        for name in gone:
            _silent_remove(_poster_path(name))
        with alert_lock:
            for a in alert_log:
                if os.path.basename(a.get("evidence_file") or "") in gone:
                    a["evidence_pruned"] = True
            _save_alerts_atomic(alert_log, ALERTS_FILE)
    n = sum(len(v) for v in removed.values())
    if n:
        add_log(
            f"Retention removed {len(removed['evidence'])} evidence, {len(removed['uploads'])} upload, "
            f"{len(removed['calibration'])} calibration file(s).",
            kind="system",
        )
    return removed


def _retention_loop() -> None:
    while True:
        try:
            run_retention()
        except Exception:
            logger.exception("retention job failed")
        if _stop_evt.wait(RETENTION_INTERVAL_S):
            return


# ==========================================
# 7. FASTAPI ROUTING
# ==========================================
_bg_threads: list = []


@asynccontextmanager
async def lifespan(app: FastAPI):
    asyncio.create_task(ai_watcher())
    activity.add("monitoring_started", cameras=len(cameras))
    for target, name in (
        (_transcode_worker, "transcode"),
        (_watchdog_loop, "watchdog"),
        (_reconnect_loop, "reconnect"),
        (_retention_loop, "retention"),
    ):
        t = threading.Thread(target=target, name=f"safespace-{name}", daemon=True)
        t.start()
        _bg_threads.append(t)
    yield
    logger.info("Shutting down SafeSpace...")
    _stop_evt.set()
    for camera_id, slot in cameras.items():
        _reset_slot_state(camera_id, slot, "shutdown", WARMUP_RESTART)
        slot["stream"].stop()
    # Let open recordings finish; the next start converts them for playback.
    deadline = time.monotonic() + 8.0
    for camera_id, slot in cameras.items():
        if not slot["stream"].wait_for_recording(max(0.1, deadline - time.monotonic())):
            logger.warning("[%s] Recording was still being written at shutdown.", camera_id)
    _transcode_q.put(None)


app = FastAPI(title="SafeSpace AI Backend", lifespan=lifespan)


class ApiKeyMiddleware:
    """Pure-ASGI (safe for the endless MJPEG feed).  If SAFESPACE_API_KEY is set,
    every request except GET / (and CORS preflight) needs header X-SafeSpace-Key
    or ?key= (for <img>/<video> tags).  Also rejects oversize uploads early."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        method = scope["method"]
        path = scope["path"]
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}

        if AUTH_ENABLED and method != "OPTIONS" and not (path == "/" and method in ("GET", "HEAD")):
            provided = headers.get("x-safespace-key")
            if not provided:
                q = parse_qs(scope.get("query_string", b"").decode("latin-1"))
                provided = (q.get("key") or [None])[0]
            if not keys_match(provided, API_KEY):
                resp = JSONResponse({"detail": "Missing or invalid API key."}, status_code=401)
                await resp(scope, receive, send)
                return

        if method in ("POST", "PUT"):
            try:
                length = int(headers.get("content-length", "0"))
            except ValueError:
                length = 0
            if length > MAX_UPLOAD_BYTES + 1024 * 1024:
                resp = JSONResponse(
                    {"detail": f"Upload too large (limit {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)."}, status_code=413
                )
                await resp(scope, receive, send)
                return

        await self.app(scope, receive, send)


# Order matters: the LAST middleware added is the outermost.  CORS must wrap the
# auth middleware so 401/413 responses still carry CORS headers.
app.add_middleware(ApiKeyMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*", "X-SafeSpace-Key", "Content-Type"],
)


async def _save_upload(upload: UploadFile, dest: str) -> int:
    """Stream an upload to disk with a hard byte cap (413 when exceeded)."""
    total = 0
    try:
        with open(dest, "wb") as out:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Upload too large (limit {MAX_UPLOAD_BYTES // (1024 * 1024)} MB).",
                    )
                out.write(chunk)
    except HTTPException:
        _silent_remove(dest)
        raise
    except Exception as e:
        _silent_remove(dest)
        raise HTTPException(status_code=500, detail=f"Could not save upload: {e}") from e
    return total


def _silent_remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


class CameraCreateRequest(BaseModel):
    camera_id: str = Field(..., min_length=1, description="Unique id, e.g. 'entrance', 'hallway-2'")
    label: str = Field("", description="Human-friendly display name")


class CameraConnectRequest(BaseModel):
    ip: str = Field(..., min_length=1, description="Phone IP address on local Wi-Fi")
    port: int = Field(8080, ge=1, le=65535)
    path: str = Field("/video", description="Stream path, e.g. /video for IP Webcam")
    wifi_name: str = Field("", description="Operator label for the Wi-Fi network")


class WebcamConnectRequest(BaseModel):
    device_index: int = Field(0, ge=0, description="OpenCV device index, e.g. 0 or 1 for a second USB webcam")


def _evidence_basename(path: str) -> str:
    return os.path.basename(path)


def _alert_with_url(alert: dict) -> dict:
    out = dict(alert)
    out.setdefault("status", "ready")
    evidence = alert.get("evidence_file") or ""
    name = _evidence_basename(evidence)
    out["evidence_url"] = (
        f"/evidence/{name}" if name and not alert.get("evidence_pruned") else None
    )
    out["clip"] = name
    out["clip_available"] = bool(name) and os.path.isfile(os.path.join(EVIDENCE_DIR, name))
    out["camera_label"] = alert.get("camera_label") or _camera_label(alert.get("camera_id") or "")
    out.setdefault("review", None)
    return out


def _camera_receiving_frames(slot: dict) -> bool:
    stream = slot["stream"]
    if not stream.is_active():
        return False
    age = stream.get_last_frame_age_ms()
    if age is None:
        return False
    return age <= FRAME_STALE_MS


def _camera_status_payload(camera_id: str, slot: dict) -> dict:
    stream = slot["stream"]
    config = slot["config"]
    scores = list(slot["score_history"])
    tracker = slot["tracker"]
    latest_raw = round(scores[-1] * 100, 1) if scores else None
    latest_avg = round((sum(scores) / len(scores)) * 100, 1) if scores else None
    camera_active = stream.is_active()
    receiving = _camera_receiving_frames(slot)
    fill, _ready = stream.get_buffer_fill()

    return {
        "camera_id": camera_id,
        "label": config.get("label") or camera_id,
        "backend_online": True,
        "camera_active": camera_active,
        "camera_receiving": receiving,
        "camera_kind": (
            "phone" if config.get("stream_url") else ("webcam" if camera_active or receiving else "none")
        ),
        "last_frame_age_ms": stream.get_last_frame_age_ms(),
        "target_fps": stream.target_fps,
        "actual_fps": stream.get_actual_fps(),
        "stream_url": config.get("stream_url"),
        "capture_url": config.get("capture_url"),
        "via_bridge": bool(config.get("via_bridge")),
        "wifi_name": config.get("wifi_name") or "",
        "ip": config.get("ip") or "",
        "port": config.get("port", 8080),
        "path": config.get("path", "/video"),
        "buffer_fill": f"{fill}/{CLIP_LENGTH}",
        "total_frames": stream.get_frame_count(),
        "latest_raw_pct": latest_raw,
        "smoothed_avg_pct": latest_avg,
        "score_warmup": f"{len(scores)}/{tracker.history.maxlen}",
        "alert_threshold": round(tracker.alert_threshold * 100, 1),
        "open_error": stream.open_error,
        "scene": stream.get_scene_meta(),
        # --- reliability fields (A1/A3/C5/C7/E3) ---
        "degraded": bool(stream.degraded) if camera_active else False,
        "frozen": bool(stream.frozen) if camera_active else False,
        "offline_since": stream.get_offline_since_iso(),
        "coverage_pct": slot.get("coverage_pct"),
        "effective_stride_s": slot.get("effective_stride_s"),
        "generation": stream.get_generation(),
        "incident_active": tracker.active,
        "incident_clip": _clip_name(slot["incident_alert"]) if slot.get("incident_alert") else None,
        "source": config.get("source") or "none",
        "last_source": config.get("last_source"),
        "device_index": config.get("device_index") or 0,
    }


@app.get("/")
def read_root():
    return {
        "status": "SafeSpace Core is Active",
        "camera_count": len(cameras),
        "cameras_active": sum(1 for s in cameras.values() if s["stream"].is_active()),
        "watcher_last_cycle_age_ms": _watcher_age_ms(),
        "model_version": MODELS.active.version,
        "auth_enabled": AUTH_ENABLED,
    }


def _model_or_400(model_id: Optional[str]) -> ModelEntry:
    try:
        return MODELS.get(model_id)
    except KeyError:
        raise HTTPException(status_code=400, detail=f"Model '{model_id}' is not available.") from None


class ModelSelectRequest(BaseModel):
    id: str = Field(..., min_length=1, description="Model id from GET /models")


@app.get("/models")
def list_models():
    return MODELS.describe()


@app.post("/models/active")
async def select_model(body: ModelSelectRequest):
    # async on purpose: runs on the event loop, so it cannot interleave with a
    # watcher cycle except while that cycle is waiting for the model (and the
    # watcher then drops those scores).
    entry = _model_or_400(body.id)
    if entry is not MODELS.active:
        for camera_id, slot in list(cameras.items()):
            # Close open incidents and forget the old model's score history.
            _reset_slot_state(camera_id, slot, "model_change", 0)
        MODELS.set_active(entry.id)
        for slot in list(cameras.values()):
            slot["tracker"] = make_tracker(entry.thresholds)
            slot["score_history"] = slot["tracker"].history
        _log_active_model(entry)
    return MODELS.describe()


@app.get("/cameras/{camera_id}/model-view")
def camera_model_view(camera_id: str, after: int = 0):
    """Windows scored since `after`, oldest first (images are fetched separately)."""
    return get_camera_or_404(camera_id)["model_view"].since(after)


@app.get("/cameras/{camera_id}/model-view/{stream_id}/{seq}.png")
def camera_model_view_image(camera_id: str, stream_id: str, seq: int):
    png = get_camera_or_404(camera_id)["model_view"].png(stream_id, seq)
    if png is None:
        raise HTTPException(status_code=404, detail="That window is no longer available.")
    return Response(content=png, media_type="image/png", headers={"Cache-Control": "private, max-age=600"})


@app.get("/model-view/{run_id}/{index}.png")
def run_model_view_image(run_id: str, index: int):
    path = run_window_path(MODEL_VIEW_DIR, run_id, index)
    if path is None:
        raise HTTPException(status_code=404, detail="That window is no longer available.")
    return FileResponse(path, media_type="image/png")


@app.get("/model-view/{run_id}/context.json")
def run_model_view_context(run_id: str):
    """How each frame of an offline run was cropped, and which frames each window used."""
    ctx = run_context(MODEL_VIEW_DIR, run_id)
    if ctx is None:
        raise HTTPException(status_code=404, detail="No crop details for that run.")
    return ctx


@app.get("/model-view/{run_id}/{kind}/{n}.{ext}")
def run_model_view_file(run_id: str, kind: str, n: int, ext: str):
    """Small uncropped copy of a source frame (frames/<n>.jpg) or its motion mask (masks/<n>.png)."""
    path = run_file_path(MODEL_VIEW_DIR, run_id, kind, n)
    if path is None or not path.endswith("." + ext):
        raise HTTPException(status_code=404, detail="That frame is no longer available.")
    return FileResponse(path, media_type="image/jpeg" if ext == "jpg" else "image/png")


# --- Looking inside the model (Grad-CAM, frame importance, what-if tests) ---
_EXPLAIN_CACHE: "OrderedDict[tuple, dict]" = OrderedDict()
_EXPLAIN_CACHE_MAX = 24
_explain_lock: Optional[asyncio.Lock] = None  # one at a time: each takes seconds of CPU


async def _explain(key: tuple, frames: list, entry: ModelEntry) -> dict:
    global _explain_lock
    if _explain_lock is None:  # made inside the running loop (Python 3.9 binds locks to a loop)
        _explain_lock = asyncio.Lock()
    cache_key = (*key, entry.id)
    async with _explain_lock:
        if cache_key not in _EXPLAIN_CACHE:
            result = await asyncio.to_thread(explain_window, entry.model, frames)
            result["model_id"] = entry.id
            result["model_label"] = entry.label
            _EXPLAIN_CACHE[cache_key] = result
            while len(_EXPLAIN_CACHE) > _EXPLAIN_CACHE_MAX:
                _EXPLAIN_CACHE.popitem(last=False)
        _EXPLAIN_CACHE.move_to_end(cache_key)
        return _EXPLAIN_CACHE[cache_key]


@app.post("/model-view/{run_id}/{index}/explain")
async def explain_run_window(run_id: str, index: int, model: Optional[str] = None):
    path = run_window_path(MODEL_VIEW_DIR, run_id, index)
    if path is None:
        raise HTTPException(status_code=404, detail="That window is no longer available.")
    if model is None:  # default: the model that scored this run
        model = (run_context(MODEL_VIEW_DIR, run_id) or {}).get("model_id")
        if model not in MODELS.entries:
            model = None
    entry = _model_or_400(model)
    with open(path, "rb") as f:
        frames = load_strip(f.read())
    return await _explain(("run", run_id, index), frames, entry)


@app.post("/cameras/{camera_id}/model-view/{stream_id}/{seq}/explain")
async def explain_live_window(camera_id: str, stream_id: str, seq: int, model: Optional[str] = None):
    view = get_camera_or_404(camera_id)["model_view"]
    frames = view.frames(stream_id, seq)
    if frames is None:
        raise HTTPException(status_code=404, detail="That window is no longer available.")
    if model is None:
        model = (view.meta(stream_id, seq) or {}).get("model_id")
        if model not in MODELS.entries:
            model = None
    entry = _model_or_400(model)
    return await _explain(("live", camera_id, stream_id, seq), frames, entry)


@app.get("/evaluation")
def get_evaluation(model: Optional[str] = None):
    """Per-clip held-out scores for one model (confusion matrix, ROC, breakdowns)."""
    entry = _model_or_400(model)
    data = evaluation.evaluation_data(entry.id)
    if data is None:
        raise HTTPException(status_code=404, detail=f"No held-out test scores for '{entry.label}'.")
    data["model_label"] = entry.label
    data["alert_threshold"] = entry.thresholds["alert_threshold"]
    return data


@app.get("/evaluation/thumb/{clip_id}.jpg")
def get_evaluation_thumb(clip_id: str):
    jpg = evaluation.thumbnail(clip_id)
    if jpg is None:
        raise HTTPException(status_code=404, detail="No thumbnail for that clip.")
    return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})


def _analyze_recording(path: str, entry: ModelEntry) -> dict:
    """Blocking: score a recording and keep every window the model saw."""
    recorder = RunRecorder(MODEL_VIEW_DIR, model_id=entry.id)
    try:
        result = analyze_video_file(
            path,
            entry.model,
            device,
            thresholds=entry.thresholds,
            model_version=entry.version,
            on_window=recorder.add,
        )
    except Exception:
        recorder.discard()
        raise
    recorder.finish()
    result["model_id"] = entry.id
    result["model_view"] = {"run_id": recorder.run_id, "count": recorder.count}
    return result


@app.get("/cameras")
def list_cameras():
    """One entry per registered camera — this is what a multi-camera dashboard polls."""
    return {
        "total": len(cameras),
        "cameras": [_camera_status_payload(cid, slot) for cid, slot in cameras.items()],
    }


@app.post("/cameras")
def create_camera(body: CameraCreateRequest):
    camera_id = body.camera_id.strip()
    if not validate_camera_id(camera_id):
        raise HTTPException(status_code=400, detail="camera_id may only contain letters, numbers, - and _.")
    with _cameras_lock:
        if camera_id in cameras:
            raise HTTPException(status_code=409, detail=f"camera_id '{camera_id}' already exists.")
        cameras[camera_id] = _new_camera_slot(camera_id, label=body.label)
    _rebalance_evidence_budgets()
    _save_cameras_config()
    add_log(f"[{camera_id}] Camera slot created.", kind="camera")
    return {"ok": True, "camera_id": camera_id}


@app.delete("/cameras/{camera_id}")
def delete_camera(camera_id: str):
    label = _camera_label(camera_id)
    with _cameras_lock:
        slot = cameras.pop(camera_id, None)
    if slot is None:
        raise HTTPException(status_code=404, detail=f"Unknown camera_id '{camera_id}'.")
    _reset_slot_state(camera_id, slot, "camera_removed", WARMUP_RESTART)
    slot["stream"].stop()
    _rebalance_evidence_budgets()
    _save_cameras_config()
    add_log(f"[{camera_id}] Camera removed.", kind="camera")
    if slot["was_connected"]:  # a first connect that failed is not news
        activity.add("camera_removed", camera_id=camera_id, camera=label)
    return {"ok": True}


class CameraRenameRequest(BaseModel):
    label: str = Field(..., min_length=1, max_length=60)


@app.patch("/cameras/{camera_id}")
def rename_camera(camera_id: str, body: CameraRenameRequest):
    slot = get_camera_or_404(camera_id)
    label = body.label.strip()
    if not label:
        raise HTTPException(status_code=400, detail="The camera needs a name.")
    old = _camera_label(camera_id)
    if label != old:
        slot["config"]["label"] = label
        _save_cameras_config()
        activity.add("camera_renamed", camera_id=camera_id, camera=label, previous=old)
    return {"ok": True, "camera_id": camera_id, "label": label}


@app.post("/cameras/{camera_id}/reconnect")
def reconnect_camera(camera_id: str):
    """Start a camera again with the settings it was last connected with."""
    cfg = dict(get_camera_or_404(camera_id)["config"])
    source = cfg.get("source") if cfg.get("source") in ("webcam", "phone") else cfg.get("last_source")
    if source == "webcam":
        return camera_connect_webcam(camera_id, WebcamConnectRequest(device_index=cfg.get("device_index") or 0))
    if cfg.get("ip"):
        return camera_connect(camera_id, CameraConnectRequest(
            ip=cfg["ip"], port=cfg.get("port") or 8080, path=cfg.get("path") or "/video",
            wifi_name=cfg.get("wifi_name") or "",
        ))
    raise HTTPException(status_code=400, detail="This camera has never been connected.")


@app.get("/cameras/{camera_id}/status")
def camera_status(camera_id: str):
    slot = get_camera_or_404(camera_id)
    return _camera_status_payload(camera_id, slot)


def _get_or_create_slot(camera_id: str) -> dict:
    with _cameras_lock:
        slot = cameras.get(camera_id)
        if slot is None:
            if not validate_camera_id(camera_id):
                raise HTTPException(status_code=400, detail="camera_id may only contain letters, numbers, - and _.")
            slot = _new_camera_slot(camera_id)
            cameras[camera_id] = slot
            _rebalance_evidence_budgets()
    return slot


@app.post("/cameras/{camera_id}/connect")
def camera_connect(camera_id: str, body: CameraConnectRequest):
    # F2: validate before touching anything (no slot is created for bad input).
    ip = body.ip.strip()
    if not validate_host(ip):
        raise HTTPException(
            status_code=400,
            detail="Invalid IP address or hostname (use e.g. 192.168.1.5 - no http://, port or path).",
        )
    path = body.path.strip() or "/video"
    if not path.startswith("/"):
        path = "/" + path
    if not validate_path(path):
        raise HTTPException(status_code=400, detail="Invalid stream path (letters, digits, / . _ - only).")

    slot = _get_or_create_slot(camera_id)
    with slot["lock"]:
        slot["manual_stop"] = False
        stream_url = build_stream_url(ip, body.port, path)
        add_log(
            f"[{camera_id}] Connecting to camera at {stream_url}"
            + (f" (Wi-Fi: {body.wifi_name})" if body.wifi_name.strip() else ""),
            kind="camera",
        )

        capture_url = stream_url
        used_bridge = False
        diag = diagnose_http_camera(stream_url)
        if not diag["ok"]:
            add_log(
                f"[{camera_id}] Direct phone HTTP failed. Starting LAN bridge via Terminal.app...",
                level="warning",
                kind="camera",
            )
            try:
                capture_url, note = ensure_lan_bridge(stream_url, camera_id=camera_id)
                used_bridge = True
                add_log(f"[{camera_id}] {note}", kind="camera")
            except Exception as e:
                add_log(f"[{camera_id}] LAN bridge failed: {e}", level="error", kind="camera")
                slot["config"] = {
                    **_default_camera_config(),
                    "ip": ip,
                    "port": body.port,
                    "path": path,
                    "wifi_name": body.wifi_name.strip(),
                    "label": slot["config"].get("label") or camera_id,
                }
                _save_cameras_config()
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"{e} "
                        "Alternatively: System Settings -> Privacy & Security -> Local Network -> enable Cursor, "
                        "or run start_backend.command in Terminal.app."
                    ),
                )

        success, error = slot["stream"].restart(capture_url)
        _reset_slot_state(camera_id, slot, "restart", WARMUP_RESTART)

        slot["config"] = {
            **_default_camera_config(),
            "ip": ip,
            "port": body.port,
            "path": path,
            "wifi_name": body.wifi_name.strip(),
            "stream_url": stream_url if success else None,
            "capture_url": capture_url if success else None,
            "via_bridge": used_bridge,
            "source": "phone",
            "label": slot["config"].get("label") or camera_id,
        }
        _save_cameras_config()

    if not success:
        add_log(f"[{camera_id}] Camera connect failed: {error}", level="error", kind="camera")
        raise HTTPException(
            status_code=400,
            detail=error or "Could not open camera stream. Check IP Webcam is running and both devices are on the same Wi-Fi.",
        )

    time.sleep(0.5)
    slot["was_connected"] = True
    add_log(f"[{camera_id}] Camera connected successfully" + (" via LAN bridge." if used_bridge else "."), kind="camera")
    activity.add("camera_connected", camera_id=camera_id, camera=_camera_label(camera_id))
    return {
        "ok": True,
        "camera_id": camera_id,
        "stream_url": stream_url,
        "capture_url": capture_url,
        "via_bridge": used_bridge,
        "wifi_name": slot["config"]["wifi_name"],
        "camera_active": slot["stream"].is_active(),
        "camera_receiving": _camera_receiving_frames(slot),
    }


@app.post("/cameras/{camera_id}/connect-webcam")
def camera_connect_webcam(camera_id: str, body: WebcamConnectRequest = WebcamConnectRequest()):
    """Connect a local USB/built-in webcam (device_index lets you attach a 2nd USB camera)."""
    slot = _get_or_create_slot(camera_id)
    with slot["lock"]:
        slot["manual_stop"] = False
        add_log(f"[{camera_id}] Connecting webcam (device_index={body.device_index})...", kind="camera")
        success, error = slot["stream"].restart(body.device_index)
        _reset_slot_state(camera_id, slot, "restart", WARMUP_RESTART)
        slot["config"] = {
            **_default_camera_config(),
            "wifi_name": "Local webcam",
            "source": "webcam",
            "device_index": body.device_index,
            "label": slot["config"].get("label") or camera_id,
        }
        _save_cameras_config()
    if not success:
        add_log(f"[{camera_id}] Webcam connect failed: {error}", level="error", kind="camera")
        raise HTTPException(status_code=400, detail=error or "Could not open webcam.")

    time.sleep(0.3)
    slot["was_connected"] = True
    add_log(f"[{camera_id}] Webcam connected.", kind="camera")
    activity.add("camera_connected", camera_id=camera_id, camera=_camera_label(camera_id))
    return {
        "ok": True,
        "camera_id": camera_id,
        "camera_kind": "webcam",
        "camera_active": slot["stream"].is_active(),
        "camera_receiving": _camera_receiving_frames(slot),
    }


@app.post("/cameras/{camera_id}/disconnect")
def camera_disconnect(camera_id: str):
    slot = get_camera_or_404(camera_id)
    slot["manual_stop"] = True   # the reconnect supervisor must not undo an operator disconnect
    _reset_slot_state(camera_id, slot, "disconnect", WARMUP_RESTART)
    slot["stream"].stop()
    slot["stream"].offline_since = None
    cfg = slot["config"]
    last = cfg.get("source") if cfg.get("source") in ("webcam", "phone") else cfg.get("last_source")
    slot["config"] = {**cfg, "stream_url": None, "capture_url": None, "source": "none", "last_source": last}
    _save_cameras_config()
    add_log(f"[{camera_id}] Camera disconnected by operator.", kind="camera")
    activity.add("camera_disconnected", camera_id=camera_id, camera=_camera_label(camera_id))
    return {"ok": True, "camera_id": camera_id, "camera_active": False}


class LabelEvidenceRequest(BaseModel):
    label: str = Field(..., description="'safe' (false alarm) or 'unsafe' (true incident)")


@app.post("/analyze/video")
async def analyze_uploaded_video(file: UploadFile = File(...), model: Optional[str] = None):
    """
    Upload a recorded clip and run it through the same pipeline as live mode
    (same preprocessing, 15 fps resampling, thresholds and incident rules).
    Use this to check whether an alert was wrong (false positive) or missed.
    """
    entry = _model_or_400(model)
    name = os.path.basename(file.filename or "clip.mp4")
    if not is_video_filename(name):
        raise HTTPException(status_code=400, detail="Upload an mp4/avi/mov/mkv/webm video.")

    safe = re.sub(r"[^\w.\-]", "_", name)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = os.path.join(UPLOADS_DIR, f"review_{stamp}_{safe}")
    await _save_upload(file, dest)

    add_log(f"Analyzing uploaded video {dest}", kind="review")
    try:
        # E1: heavy CPU work off the event loop so every camera keeps being scored.
        result = await asyncio.to_thread(_analyze_recording, dest, entry)
    except Exception as e:
        add_log(f"Video analysis failed: {e}", level="error", kind="review")
        raise HTTPException(status_code=400, detail=str(e)) from e

    result["saved_as"] = dest
    add_log(
        f"Review result: {result['verdict']} "
        f"(peak smoothed {result['peak_smoothed_pct']}%) for {name}",
        kind="review",
    )
    return result


@app.post("/analyze/evidence/{filename}")
def analyze_evidence_file(filename: str, model: Optional[str] = None):
    """Re-run the model on a saved evidence clip from alerts."""
    if not is_evidence_filename(filename):
        raise HTTPException(status_code=400, detail="Invalid evidence filename.")
    safe_name = filename

    path = os.path.join(EVIDENCE_DIR, safe_name)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Evidence file not found.")

    entry = _model_or_400(model)
    add_log(f"Re-analyzing evidence {safe_name}", kind="review")
    try:
        result = _analyze_recording(path, entry)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    result["evidence_file"] = f"{EVIDENCE_DIR}/{safe_name}"
    return result


@app.post("/review/label-evidence/{filename}")
def label_evidence(filename: str, body: LabelEvidenceRequest):
    """
    Copy an evidence clip into data/safe (false alarm) or data/unsafe (true fight)
    so you can fine-tune later with train.py.
    """
    label = body.label.strip().lower()
    if label not in ("safe", "unsafe"):
        raise HTTPException(status_code=400, detail="label must be 'safe' or 'unsafe'.")

    if not is_evidence_filename(filename):
        raise HTTPException(status_code=400, detail="Invalid evidence filename.")
    safe_name = filename

    src = os.path.join(EVIDENCE_DIR, safe_name)
    if not os.path.isfile(src):
        raise HTTPException(status_code=404, detail="Evidence file not found.")

    verdict = "false_alarm" if label == "safe" else "confirmed"
    dest = os.path.join(VERDICT_DIRS[verdict], safe_name)
    _apply_verdict(safe_name, verdict)
    add_log(f"Labeled {safe_name} as {label} → {dest}", kind="review")
    return {
        "ok": True,
        "label": label,
        "copied_to": dest,
        "hint": (
            "When you have both safe and unsafe examples, run: python train.py "
            "(it saves a NEW timestamped model + .json sidecar and never overwrites the current one). "
            "Then restart the backend with SAFESPACE_MODEL=<the new .pth path> to use it."
        ),
    }


class ReviewRequest(BaseModel):
    verdict: Optional[str] = Field(None, description="'confirmed', 'false_alarm', or null to clear it")


@app.post("/alerts/{clip}/review")
def review_alert(clip: str, body: ReviewRequest):
    """The customer's answer to "was this a real incident?"."""
    if body.verdict is not None and body.verdict not in VERDICT_DIRS:
        raise HTTPException(status_code=400, detail="verdict must be 'confirmed', 'false_alarm' or null.")
    with alert_lock:
        alert = next((dict(a) for a in alert_log if clip and _clip_name(a) == clip), None)
    if alert is None:
        raise HTTPException(status_code=404, detail="Incident not found.")
    if body.verdict and alert.get("status") in ("recording", "processing"):
        raise HTTPException(status_code=409, detail="The clip is still being saved. Try again in a moment.")
    review = _apply_verdict(clip, body.verdict)
    if (alert.get("review") or {}).get("verdict") != body.verdict:
        activity.add(
            "incident_reviewed", verdict=body.verdict or "cleared", clip=clip,
            camera_id=alert.get("camera_id"), camera=alert.get("camera_label") or alert.get("camera_id"),
        )
    return {"ok": True, "clip": clip, "review": review}


@app.get("/activity")
def get_activity(limit: int = Query(200, ge=1, le=500), before: Optional[int] = None):
    return {"recent": activity.recent(limit, before)}


@app.get("/storage")
def get_storage():
    """How much room the clips take and how long they are kept."""
    max_mb, max_days = retention_budgets()["evidence"]
    total = count = 0
    with os.scandir(EVIDENCE_DIR) as it:
        for e in it:
            if e.is_file() and e.name.endswith(".mp4"):
                total += e.stat().st_size
                count += 1
    return {"clips": count, "used_mb": round(total / 1024 / 1024, 1), "max_mb": max_mb, "max_days": max_days}


@app.get("/alerts")
def get_alerts(camera_id: Optional[str] = None, limit: int = Query(20, ge=1, le=MAX_ALERTS)):
    with alert_lock:  # snapshot: the watcher mutates open incidents in place
        entries = [dict(a) for a in alert_log if camera_id is None or a.get("camera_id") == camera_id]
    recent = [_alert_with_url(a) for a in entries[-limit:]]
    return {
        "total_alerts": len(entries),
        "recent": list(reversed(recent)),
    }


@app.get("/logs")
def get_logs():
    return {
        "total": len(system_logs),
        "recent": list(reversed(list(system_logs)))[:100],
    }


@app.api_route("/evidence/{filename}", methods=["GET", "HEAD"])
def get_evidence(filename: str):
    # Path-safe: only basename under evidence/
    if not is_evidence_filename(filename):
        raise HTTPException(status_code=400, detail="Invalid evidence filename.")
    safe_name = filename

    path = os.path.join(EVIDENCE_DIR, safe_name)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Evidence file not found.")

    return FileResponse(
        path,
        media_type="video/mp4",
        filename=safe_name,
        headers={
            "Accept-Ranges": "bytes",
            "Cache-Control": "no-cache",
        },
    )


def _poster_path(name: str) -> str:
    return os.path.join(POSTER_DIR, os.path.splitext(name)[0] + ".jpg")


def _make_poster(src: str, dest: str) -> bool:
    """Save one still from the middle of the clip (the start is lead-in video)."""
    cap = cv2.VideoCapture(src)
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if n > 2:
            cap.set(cv2.CAP_PROP_POS_FRAMES, n // 2)
        ok, frame = cap.read()
        if not ok:
            return False
    finally:
        cap.release()
    h, w = frame.shape[:2]
    scale = min(1.0, 480.0 / w)
    frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    os.makedirs(POSTER_DIR, exist_ok=True)
    tmp = f"{dest}.{threading.get_ident()}.tmp.jpg"  # two requests may race
    if not cv2.imwrite(tmp, frame, [cv2.IMWRITE_JPEG_QUALITY, 82]):
        return False
    os.replace(tmp, dest)
    return True


@app.get("/evidence/{filename}/poster.jpg")
def get_evidence_poster(filename: str):
    if not is_evidence_filename(filename):
        raise HTTPException(status_code=400, detail="Invalid evidence filename.")
    src, dest = os.path.join(EVIDENCE_DIR, filename), _poster_path(filename)
    if not os.path.isfile(src):
        raise HTTPException(status_code=404, detail="Evidence file not found.")
    if not os.path.isfile(dest) and not _make_poster(src, dest):
        raise HTTPException(status_code=404, detail="No still available yet.")
    return FileResponse(dest, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})


@app.get("/cameras/{camera_id}/frame.jpg")
def camera_frame(camera_id: str):
    """The newest frame.  The dashboard polls this instead of /feed: an MJPEG
    stream holds a connection open, and browsers allow only six per server."""
    slot = get_camera_or_404(camera_id)
    jpeg = slot["stream"].get_latest_frame_jpeg() if slot["stream"].is_active() else None
    if jpeg is None:
        return Response(status_code=204, headers={"Cache-Control": "no-store"})
    return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


def _generate_mjpeg(camera_id: str):
    slot = get_camera_or_404(camera_id)
    stream = slot["stream"]
    while True:
        jpeg_bytes = stream.get_latest_frame_jpeg()
        if jpeg_bytes is not None:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg_bytes + b"\r\n")
        time.sleep(1.0 / CAMERA_TARGET_FPS)


@app.get("/cameras/{camera_id}/feed")
def video_feed(camera_id: str):
    get_camera_or_404(camera_id)  # 404 early, before the generator starts streaming
    return StreamingResponse(
        _generate_mjpeg(camera_id),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/cameras/{camera_id}/preview")
def preview_page(camera_id: str, request: Request):
    slot = get_camera_or_404(camera_id)
    key = request.query_params.get("key")
    feed_src = f"/cameras/{camera_id}/feed" + (f"?key={html_lib.escape(key, quote=True)}" if key else "")
    scores = list(slot["score_history"])
    latest_raw = round(scores[-1] * 100, 1) if scores else 0
    latest_avg = (
        round((sum(scores) / len(scores)) * 100, 1)
        if len(scores) == slot["tracker"].history.maxlen
        else 0
    )
    stream = slot["stream"]

    page = f"""
  <!DOCTYPE html>
  <html>
  <head>
    <title>SafeSpace Live Preview — {camera_id}</title>
    <style>
      body {{ background: #0f172a; color: #e2e8f0; font-family: sans-serif; text-align: center; padding: 20px; }}
      h1 {{ color: #2dd4bf; }}
      img {{ border: 2px solid #334155; border-radius: 12px; max-width: 90vw; }}
      .stats {{ margin-top: 16px; font-size: 18px; color: #94a3b8; }}
    </style>
  </head>
  <body>
    <h1>SafeSpace — Live Camera Preview ({camera_id})</h1>
    <p>Prefer the Next.js dashboard at <code>http://localhost:3000</code>.</p>
    <img src="{feed_src}" alt="Live Camera Feed" />
    <div class="stats">
      <p>Latest Raw Score: <strong>{latest_raw}%</strong> | Smoothed Avg: <strong>{latest_avg}%</strong></p>
      <p>Camera Active: <strong>{stream.is_active()}</strong> | Total Frames: <strong>{stream.get_frame_count()}</strong></p>
    </div>
    </body>
  </html>
  """
    return HTMLResponse(content=page)


CALIBRATION_DIR = "uploads/calibration"
os.makedirs(CALIBRATION_DIR, exist_ok=True)


def _yt_match_filter(info_dict, *, incomplete=False):
    """Reject anything longer than MAX_YT_DURATION_S (and live/unknown length)."""
    duration = info_dict.get("duration")
    if duration is None:
        return "Skipping: unknown duration (live stream?)"
    if duration > MAX_YT_DURATION_S:
        return f"Skipping: video is {duration}s, limit is {MAX_YT_DURATION_S}s"
    return None


async def _download_youtube(url: str, out_dir: str, prefix: str, kind: str) -> str:
    """Download one video (size/length capped, TLS verified) into out_dir as
    <prefix>_<id>.<ext>.  Raises RuntimeError with a readable reason."""
    add_log(f"Downloading YouTube video: {url}", kind=kind)
    ydl_opts = {
        'format': 'best[ext=mp4]/bestvideo[ext=mp4]+bestaudio[ext=m4a]/best',
        'outtmpl': os.path.join(out_dir, f'{prefix}_%(id)s.%(ext)s'),
        'merge_output_format': 'mp4',
        'quiet': True,
        'noplaylist': True,
        # F2: TLS verification stays ON; bound size and duration.
        'max_filesize': 500 * 1024 * 1024,
        'match_filter': _yt_match_filter,
    }

    def download() -> str:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            if info is None:
                raise RuntimeError("Download rejected (video too long, too large or unavailable).")
            target = ydl.prepare_filename(info)
            if os.path.exists(target):
                return target
            mp4_target = os.path.splitext(target)[0] + '.mp4'
            if os.path.exists(mp4_target):
                return mp4_target
            base = os.path.basename(target).split('.')[0]
            for f in os.listdir(out_dir):
                if base in f:
                    return os.path.join(out_dir, f)
            raise RuntimeError("Download rejected (video too long, too large or unavailable).")

    try:
        return await asyncio.to_thread(download)
    except Exception as e:
        add_log(f"YouTube download failed: {e}", level="error", kind=kind)
        raise RuntimeError(str(e)) from e


@app.post("/calibration/run")
async def run_calibration(
    video_file: Optional[UploadFile] = File(None),
    youtube_url: Optional[str] = Form(None),
    target_fps: float = Form(CAMERA_TARGET_FPS),
    spike_threshold: Optional[float] = Form(None),
    alert_threshold: Optional[float] = Form(None),
    history_len: Optional[int] = Form(None),
    pad_seconds: float = Form(2.0),
    merge_gap_seconds: float = Form(1.5),
    model: Optional[str] = Form(None),
):
    entry = _model_or_400(model)
    t = entry.thresholds
    spike_threshold = t["spike_threshold"] if spike_threshold is None else spike_threshold
    alert_threshold = t["alert_threshold"] if alert_threshold is None else alert_threshold
    history_len = int(t["score_history_len"]) if history_len is None else history_len
    if not video_file and not youtube_url:
        raise HTTPException(status_code=400, detail="Must provide video_file or youtube_url.")
    if not (1.0 <= target_fps <= 60.0):
        raise HTTPException(status_code=400, detail="target_fps must be between 1 and 60.")

    video_path = None
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if youtube_url:
        if not re.match(r"^https?://[^\s]+$", youtube_url.strip(), re.I):
            raise HTTPException(status_code=400, detail="youtube_url must be an http(s) URL.")
        youtube_url = youtube_url.strip()
        try:
            video_path = await _download_youtube(youtube_url, CALIBRATION_DIR, f"yt_{stamp}", kind="calibration")
        except RuntimeError as e:
            raise HTTPException(status_code=400, detail=f"YouTube download failed: {e}")
    else:
        name = os.path.basename(video_file.filename or "clip.mp4")
        if not is_video_filename(name):
            raise HTTPException(status_code=400, detail="Upload an mp4/avi/mov/mkv/webm video.")
        safe = re.sub(r"[^\w.\-]", "_", name)
        video_path = os.path.join(CALIBRATION_DIR, f"upload_{stamp}_{safe}")
        await _save_upload(video_file, video_path)

    add_log(f"Starting calibration analysis on {video_path}", kind="calibration")
    recorder = RunRecorder(MODEL_VIEW_DIR, model_id=entry.id)
    try:
        events, per_sample_log, native_fps = await asyncio.to_thread(
            process_video,
            video_path,
            entry.model,
            device,
            target_fps=target_fps,
            spike_threshold=spike_threshold,
            alert_threshold=alert_threshold,
            history_len=history_len,
            pad_seconds=pad_seconds,
            merge_gap_seconds=merge_gap_seconds,
            thresholds=t,
            on_window=recorder.add,
        )
    except Exception as e:
        recorder.discard()
        add_log(f"Calibration processing failed: {e}", level="error", kind="calibration")
        raise HTTPException(status_code=500, detail=f"Processing failed: {e}")
    recorder.finish()

    clips = []
    base = os.path.splitext(os.path.basename(video_path))[0]
    for i, (s, e, peak, trig) in enumerate(events, 1):
        out_name = f"{base}_event{i:02d}_{trig}_{s:.1f}s-{e:.1f}s_peak{peak:.2f}.mp4"
        out_path = os.path.join(CALIBRATION_DIR, out_name)
        try:
            await asyncio.to_thread(cut_clip, video_path, out_path, s, e)
            clips.append({
                "start_sec": round(s, 2),
                "end_sec": round(e, 2),
                "peak_score": round(peak, 4),
                "trigger": trig,
                "url": f"/calibration/clip/{out_name}"
            })
        except Exception as exc:
            add_log(f"ffmpeg failed for {s:.1f}s-{e:.1f}s: {exc}", level="error", kind="calibration")

    add_log(f"Calibration complete for {video_path}. {len(clips)} events.", kind="calibration")
    return {
        "ok": True,
        "video_path": video_path,
        "native_fps": native_fps,
        "events": clips,
        "per_sample_log": per_sample_log,
        "model_version": entry.version,
        "model_id": entry.id,
        "alert_threshold": alert_threshold,
        "model_view": {"run_id": recorder.run_id, "count": recorder.count},
    }


@app.api_route("/calibration/clip/{filename}", methods=["GET", "HEAD"])
def get_calibration_clip(filename: str):
    if not is_clip_filename(filename):
        raise HTTPException(status_code=400, detail="Invalid clip filename.")
    safe_name = filename

    path = os.path.join(CALIBRATION_DIR, safe_name)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Clip file not found.")

    return FileResponse(
        path,
        media_type="video/mp4",
        filename=safe_name,
        headers={
            "Accept-Ranges": "bytes",
            "Cache-Control": "no-cache",
        },
    )


# ---------------------------------------------------------------- test bench
# Recorded test runs that can be shown as proof: the video, its ground truth,
# the exact model and settings, and every scored window.  Lives outside
# uploads/ so retention never deletes it.  See testbench.py.
TESTBENCH_DIR = os.environ.get("SAFESPACE_TESTBENCH_DIR", "testbench")
TESTS = TestBench(TESTBENCH_DIR)


def _tb_404(what: str = "Test") -> HTTPException:
    return HTTPException(status_code=404, detail=f"{what} not found.")


def _tb_settings(entry: ModelEntry, target_fps: float, spike: Optional[float], alert: Optional[float],
                 history: Optional[int], pad: float, merge: float) -> dict:
    t = entry.thresholds
    s = {
        "target_fps": float(target_fps),
        "spike_threshold": float(t["spike_threshold"] if spike is None else spike),
        "alert_threshold": float(t["alert_threshold"] if alert is None else alert),
        "history_len": int(t["score_history_len"] if history is None else history),
        "pad_seconds": float(pad),
        "merge_gap_seconds": float(merge),
        "suitable_fraction": float(t.get("suitable_fraction", 0.5)),
    }
    if not (1.0 <= s["target_fps"] <= 60.0):
        raise HTTPException(status_code=400, detail="target_fps must be between 1 and 60.")
    for k in ("spike_threshold", "alert_threshold"):
        if not (0.0 < s[k] <= 1.0):
            raise HTTPException(status_code=400, detail=f"{k} must be in (0, 1].")
    if not (1 <= s["history_len"] <= 20):
        raise HTTPException(status_code=400, detail="history_len must be between 1 and 20.")
    if not (0 <= s["pad_seconds"] <= 30 and 0 <= s["merge_gap_seconds"] <= 30):
        raise HTTPException(status_code=400, detail="pad and merge gap must be 0-30 s.")
    s["overrides"] = [k for k, v in (("spike_threshold", spike), ("alert_threshold", alert),
                                       ("history_len", history)) if v is not None]
    return s


async def _tb_run(test_id: str, entry: ModelEntry, settings: dict, tester: str = "") -> dict:
    """Score the test's video with one model and append the run."""
    rec = TESTS.load(test_id)
    if rec is None:
        raise _tb_404()
    video_path = TESTS.video_path(rec)
    if not os.path.isfile(video_path):
        raise HTTPException(status_code=410, detail="The test's video file is missing.")
    run_id = base_id = testbench.new_id(entry.id)
    n = 2
    while os.path.exists(TESTS.run_dir(test_id, run_id)):
        run_id, n = f"{base_id}-{n}", n + 1
    run_dir = TESTS.run_dir(test_id, run_id)
    os.makedirs(run_dir)
    thresholds = {**entry.thresholds, "spike_threshold": settings["spike_threshold"],
                  "alert_threshold": settings["alert_threshold"], "score_history_len": settings["history_len"]}
    add_log(f"Test '{rec['title']}': scoring with {entry.version}", kind="tests")
    # The exact frames the model saw, kept with the run (never pruned with uploads).
    recorder = RunRecorder(os.path.join(run_dir, "model_view"), keep=1, model_id=entry.id)
    started = time.time()
    try:
        events, per_sample_log, native_fps = await asyncio.to_thread(
            process_video,
            video_path,
            entry.model,
            device,
            target_fps=settings["target_fps"],
            spike_threshold=settings["spike_threshold"],
            alert_threshold=settings["alert_threshold"],
            history_len=settings["history_len"],
            pad_seconds=settings["pad_seconds"],
            merge_gap_seconds=settings["merge_gap_seconds"],
            thresholds=thresholds,
            on_window=recorder.add,
        )
        recorder.finish()
    except Exception as e:
        shutil.rmtree(run_dir, ignore_errors=True)
        add_log(f"Test '{rec['title']}' failed: {e}", level="error", kind="tests")
        raise HTTPException(status_code=500, detail=f"Processing failed: {e}")
    clips = []
    for i, (s, e, peak, trig) in enumerate(events, 1):
        name = f"event{i:02d}_{trig}_{s:.1f}s-{e:.1f}s.mp4"
        ev = {"start_sec": round(s, 2), "end_sec": round(e, 2), "peak_score": round(peak, 4),
              "trigger": trig, "clip": None}
        try:
            await asyncio.to_thread(cut_clip, video_path, os.path.join(run_dir, name), s, e)
            ev["clip"] = name
        except Exception as exc:
            add_log(f"Test clip failed for {s:.1f}s-{e:.1f}s: {exc}", level="error", kind="tests")
        clips.append(ev)
    info = entry.info
    model = {"id": entry.id, "label": entry.label, "version": entry.version, "name": info.get("name"),
             "sha256_12": info.get("sha256_12"), "file": os.path.basename(info.get("path") or "")}
    run = testbench.build_run(run_id=run_id, model=model, settings=settings, native_fps=native_fps,
                              events=clips, per_sample_log=per_sample_log, started=started,
                              finished=time.time(), device=str(device), tester=tester)
    run["model_view"] = {"id": recorder.run_id, "count": recorder.count}
    rec = TESTS.add_run(test_id, run)
    add_log(f"Test '{rec['title']}': {len(clips)} event(s) with {entry.version}", kind="tests")
    return TESTS.graded(rec)


def _tb_source_videos() -> list:
    """Videos already on the server (calibration uploads) that can become tests."""
    out = []
    for d in (CALIBRATION_DIR, os.path.join(CALIBRATION_DIR, "inputs")):
        if not os.path.isdir(d):
            continue
        for name in os.listdir(d):
            p = os.path.join(d, name)
            if os.path.isfile(p) and is_video_filename(name) and is_clip_filename(name) and "_event" not in name:
                st = os.stat(p)
                out.append({"name": name, "bytes": st.st_size, "mtime": st.st_mtime})
    return sorted(out, key=lambda v: -v["mtime"])


@app.get("/tests")
def list_tests():
    return TESTS.summaries()


@app.get("/tests/source-videos")
def list_test_source_videos():
    return {"videos": _tb_source_videos()}


@app.post("/tests")
async def create_test(
    title: str = Form(...),
    category: str = Form("other"),
    expected: str = Form("explore"),
    ground_truth: Optional[str] = Form(None),
    description: Optional[str] = Form(None),
    tester: Optional[str] = Form(None),
    source_url: Optional[str] = Form(None),
    source_credit: Optional[str] = Form(None),
    video_file: Optional[UploadFile] = File(None),
    youtube_url: Optional[str] = Form(None),
    server_video: Optional[str] = Form(None),
    model: Optional[str] = Form(None),
    target_fps: float = Form(CAMERA_TARGET_FPS),
    spike_threshold: Optional[float] = Form(None),
    alert_threshold: Optional[float] = Form(None),
    history_len: Optional[int] = Form(None),
    pad_seconds: float = Form(2.0),
    merge_gap_seconds: float = Form(1.5),
):
    """Create a test from an upload, a YouTube URL or a video already on the
    server, then run it once with the chosen model."""
    entry = _model_or_400(model)
    settings = _tb_settings(entry, target_fps, spike_threshold, alert_threshold, history_len,
                            pad_seconds, merge_gap_seconds)
    try:
        meta = testbench.clean_meta({
            "title": title, "category": category, "expected": expected, "ground_truth": ground_truth,
            "description": description, "tester": tester, "source_url": source_url,
            "source_credit": source_credit,
        })
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    sources = sum(bool(x) for x in (video_file, youtube_url, server_video))
    if sources != 1:
        raise HTTPException(status_code=400, detail="Give exactly one video: a file, a YouTube URL or a server video.")

    tmp_dir = tempfile.mkdtemp(prefix="tb_", dir=TESTBENCH_DIR)
    try:
        if video_file:
            name = os.path.basename(video_file.filename or "clip.mp4")
            if not is_video_filename(name):
                raise HTTPException(status_code=400, detail="Upload an mp4/avi/mov/mkv/webm video.")
            path = os.path.join(tmp_dir, "upload" + os.path.splitext(name)[1].lower())
            await _save_upload(video_file, path)
            kind, move = "upload", True
        elif youtube_url:
            youtube_url = youtube_url.strip()
            if not re.match(r"^https?://[^\s]+$", youtube_url, re.I):
                raise HTTPException(status_code=400, detail="youtube_url must be an http(s) URL.")
            try:
                path = await _download_youtube(youtube_url, tmp_dir, "yt", kind="tests")
            except RuntimeError as e:
                raise HTTPException(status_code=400, detail=f"YouTube download failed: {e}")
            name, kind, move = os.path.basename(path), "youtube", True
            if not meta["source_url"]:
                meta["source_url"] = youtube_url
        else:
            if not is_clip_filename(server_video) or server_video not in {v["name"] for v in _tb_source_videos()}:
                raise HTTPException(status_code=404, detail="That server video was not found.")
            name = server_video
            path = next(p for p in (os.path.join(CALIBRATION_DIR, name), os.path.join(CALIBRATION_DIR, "inputs", name))
                        if os.path.isfile(p))
            kind, move = "server", False
        try:
            rec = await asyncio.to_thread(TESTS.create, meta, path, name, source_kind=kind, move=move)
        except ValueError as e:  # e.g. ground truth past the end of the video
            raise HTTPException(status_code=400, detail=str(e))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    add_log(f"Test created: {rec['test_id']} ({rec['title']})", kind="tests")
    return await _tb_run(rec["test_id"], entry, settings, tester=meta.get("tester", ""))


@app.get("/tests/{test_id}")
def get_test(test_id: str):
    rec = TESTS.load(test_id)
    if rec is None:
        raise _tb_404()
    return TESTS.graded(rec)


class TestMetaUpdate(BaseModel):
    title: Optional[str] = None
    category: Optional[str] = None
    expected: Optional[str] = None
    ground_truth: Optional[list] = None
    description: Optional[str] = None
    tester: Optional[str] = None
    source_url: Optional[str] = None
    source_credit: Optional[str] = None


@app.patch("/tests/{test_id}")
def update_test(test_id: str, body: TestMetaUpdate):
    fields = body.model_dump(exclude_unset=True) if hasattr(body, "model_dump") else body.dict(exclude_unset=True)
    try:
        rec = TESTS.update_meta(test_id, fields)
    except KeyError:
        raise _tb_404()
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return TESTS.graded(rec)


@app.post("/tests/{test_id}/runs")
async def rerun_test(
    test_id: str,
    model: Optional[str] = Form(None),
    tester: Optional[str] = Form(None),
    target_fps: float = Form(CAMERA_TARGET_FPS),
    spike_threshold: Optional[float] = Form(None),
    alert_threshold: Optional[float] = Form(None),
    history_len: Optional[int] = Form(None),
    pad_seconds: float = Form(2.0),
    merge_gap_seconds: float = Form(1.5),
):
    """Score the same video again (another model, or other thresholds)."""
    if TESTS.load(test_id) is None:
        raise _tb_404()
    entry = _model_or_400(model)
    settings = _tb_settings(entry, target_fps, spike_threshold, alert_threshold, history_len,
                            pad_seconds, merge_gap_seconds)
    return await _tb_run(test_id, entry, settings, tester=(tester or "").strip()[:200])


class RunNotes(BaseModel):
    observations: str = Field("", max_length=4000)


@app.patch("/tests/{test_id}/runs/{run_id}")
def update_test_run(test_id: str, run_id: str, body: RunNotes):
    try:
        rec = TESTS.update_run(test_id, run_id, body.observations)
    except KeyError:
        raise _tb_404("Run")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return TESTS.graded(rec)


@app.delete("/tests/{test_id}/runs/{run_id}")
def delete_test_run(test_id: str, run_id: str):
    try:
        rec = TESTS.delete_run(test_id, run_id)
    except (KeyError, ValueError):
        raise _tb_404("Run")
    add_log(f"Test {test_id}: run {run_id} deleted", kind="tests")
    return TESTS.graded(rec)


@app.delete("/tests/{test_id}")
def delete_test(test_id: str):
    try:
        TESTS.delete(test_id)
    except (KeyError, ValueError):
        raise _tb_404()
    add_log(f"Test {test_id} deleted", kind="tests")
    return {"ok": True}


def _tb_view(test_id: str, run_id: str):
    """(root, model-view id, run) of a test run's recorded frames, or 404."""
    rec = TESTS.load(test_id) if testbench.is_test_id(test_id) else None
    run = next((r for r in (rec or {}).get("runs", []) if r["run_id"] == run_id), None)
    mv = (run or {}).get("model_view") or {}
    if not run or not mv.get("id"):
        raise HTTPException(status_code=404, detail="This run has no recorded frames (re-run the test to record them).")
    return os.path.join(TESTS.run_dir(test_id, run_id), "model_view"), mv["id"], run


@app.get("/tests/{test_id}/runs/{run_id}/model-view/{index}.png")
def test_view_window(test_id: str, run_id: str, index: int):
    root, mv_id, _ = _tb_view(test_id, run_id)
    path = run_window_path(root, mv_id, index)
    if path is None:
        raise _tb_404("Window")
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "private, max-age=86400"})


@app.get("/tests/{test_id}/runs/{run_id}/model-view/context.json")
def test_view_context(test_id: str, run_id: str):
    root, mv_id, _ = _tb_view(test_id, run_id)
    ctx = run_context(root, mv_id)
    if ctx is None:
        raise _tb_404("Crop details")
    return ctx


@app.get("/tests/{test_id}/runs/{run_id}/model-view/{kind}/{n}.{ext}")
def test_view_file(test_id: str, run_id: str, kind: str, n: int, ext: str):
    root, mv_id, _ = _tb_view(test_id, run_id)
    path = run_file_path(root, mv_id, kind, n)
    if path is None or not path.endswith("." + ext):
        raise _tb_404("Frame")
    return FileResponse(path, media_type="image/jpeg" if ext == "jpg" else "image/png")


@app.post("/tests/{test_id}/runs/{run_id}/model-view/{index}/explain")
async def test_view_explain(test_id: str, run_id: str, index: int, model: Optional[str] = None):
    """Grad-CAM, frame importance and what-if tests on one recorded window
    (default: the model that scored this run)."""
    root, mv_id, run = _tb_view(test_id, run_id)
    path = run_window_path(root, mv_id, index)
    if path is None:
        raise _tb_404("Window")
    if model is None:
        model = run["model"].get("id")
        if model not in MODELS.entries:
            model = None
    entry = _model_or_400(model)
    with open(path, "rb") as f:
        frames = load_strip(f.read())
    return await _explain(("test", test_id, run_id, index), frames, entry)


def _tb_file(path: Optional[str]) -> FileResponse:
    if not path or not os.path.isfile(path):
        raise _tb_404("File")
    return FileResponse(path, media_type="video/mp4", headers={"Accept-Ranges": "bytes", "Cache-Control": "no-cache"})


@app.api_route("/tests/{test_id}/video", methods=["GET", "HEAD"])
def get_test_video(test_id: str):
    rec = TESTS.load(test_id)
    if rec is None:
        raise _tb_404()
    return _tb_file(TESTS.video_path(rec))


@app.api_route("/tests/{test_id}/runs/{run_id}/clips/{name}", methods=["GET", "HEAD"])
def get_test_clip(test_id: str, run_id: str, name: str):
    if not testbench.is_test_id(test_id) or not testbench.is_test_id(run_id):
        raise _tb_404("File")
    return _tb_file(TESTS.clip_path(test_id, run_id, name))
