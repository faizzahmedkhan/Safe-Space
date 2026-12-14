"""SafeSpace engine: the existing FastAPI backend, run for the desktop app.

The desktop shell starts this process.  It does not change main.py; it sets
the backend up the way an installed app needs before importing it:

  * every file the backend writes (alerts.json, evidence/, cameras_config.json,
    logs/ ...) goes to SAFESPACE_DATA_DIR instead of the install folder
  * models come only from a signed manifest, as .safetensors (no pickle)
  * the API listens on 127.0.0.1 only, on the port and key the shell chose
  * developer-only routes (uploads, calibration, test bench, evaluation, model
    view) are removed unless SAFESPACE_PROFILE=developer
  * the engine exits when the shell goes away (its stdin closes)

Environment, all set by the shell:
  SAFESPACE_DATA_DIR    writable per-install folder (required)
  SAFESPACE_MODELS_DIR  folder with models.manifest.json/.sig and *.safetensors
  SAFESPACE_PORT        port on 127.0.0.1 (default 8000)
  SAFESPACE_API_KEY     session key; every request but GET / must carry it
  SAFESPACE_PROFILE     "desktop" (default) or "developer"
  SAFESPACE_BACKEND_DIR folder with main.py, only when running from source
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
import types

log = logging.getLogger("safespace.desktop")

FROZEN = getattr(sys, "frozen", False)
HERE = os.path.dirname(os.path.abspath(__file__))

# Route prefixes that only the developer dashboard uses.
DEVELOPER_PREFIXES = (
    "/analyze",            # video upload and re-analysis
    "/calibration",        # threshold tuning with uploaded / YouTube clips
    "/tests",              # test bench
    "/evaluation",         # held-out evaluation page
    "/model-view",         # framing overlays / explain
    "/docs", "/redoc", "/openapi.json",
)
DEVELOPER_SUBSTRINGS = ("/model-view",)  # /cameras/{id}/model-view/...
# The desktop app runs one fixed model, so switching is off.
REMOVED_PATHS = ("/models/active",)

TAURI_ORIGINS = "tauri://localhost,http://tauri.localhost,https://tauri.localhost"

# 15 fps camera, a new 16-frame window every 8 frames (thresholds.py).
WINDOWS_PER_CAMERA_PER_S = 15 / 8


def _fail(msg: str, code: int = 2) -> None:
    # One line on stderr: the shell shows it to the user.
    sys.stderr.write(f"SAFESPACE_ENGINE_ERROR: {msg}\n")
    sys.stderr.flush()
    sys.exit(code)


def _setup_paths() -> dict:
    data_dir = os.environ.get("SAFESPACE_DATA_DIR", "").strip()
    if not data_dir:
        _fail("SAFESPACE_DATA_DIR is not set")
    data_dir = os.path.abspath(data_dir)
    os.makedirs(data_dir, exist_ok=True)

    if FROZEN:
        models_default = os.path.join(os.path.dirname(sys.executable), "..", "models")
    else:
        backend = os.environ.get("SAFESPACE_BACKEND_DIR") or os.path.join(HERE, "..", "..")
        backend = os.path.abspath(backend)
        if not os.path.isfile(os.path.join(backend, "main.py")):
            _fail(f"main.py not found in {backend}; set SAFESPACE_BACKEND_DIR")
        sys.path.insert(0, backend)
        models_default = os.path.join(HERE, "..", "models")
    sys.path.insert(0, HERE)

    models_dir = os.path.abspath(os.environ.get("SAFESPACE_MODELS_DIR") or models_default)

    # main.py uses paths relative to the working folder; make that the data folder.
    os.chdir(data_dir)
    os.environ.setdefault("SAFESPACE_LOG_DIR", os.path.join(data_dir, "logs"))
    extra = os.environ.get("SAFESPACE_CORS_ORIGINS", "")
    os.environ["SAFESPACE_CORS_ORIGINS"] = ",".join(o for o in (TAURI_ORIGINS, extra) if o)
    os.environ.pop("SAFESPACE_MODEL", None)  # models come from the manifest only
    return {"data_dir": data_dir, "models_dir": models_dir}


def _stub_developer_only_modules(profile: str) -> None:
    """yt-dlp is only used by calibration downloads, which the desktop build
    removes, so it is not bundled.  main.py still imports it at the top."""
    if profile == "developer":
        return
    try:
        import yt_dlp  # noqa: F401
    except ImportError:
        stub = types.ModuleType("yt_dlp")

        class _Unavailable:
            def __init__(self, *a, **k):
                raise RuntimeError("YouTube download is not part of the desktop app")

        stub.YoutubeDL = _Unavailable
        sys.modules["yt_dlp"] = stub

    # The LAN bridge was a workaround for running the backend inside an editor
    # on macOS.  A signed app gets Local Network permission directly.
    import bridge_ctl

    def _no_bridge(upstream, wait_seconds=20.0, camera_id=None):
        raise RuntimeError(
            "Could not reach the phone camera. Check that IP Webcam is running and that "
            "the phone and this computer are on the same Wi-Fi."
        )

    bridge_ctl.ensure_lan_bridge = _no_bridge


def _install_signed_models(models_dir: str) -> None:
    import model_registry
    from model_manifest import ModelIntegrityError, load_verified_manifest, make_secure_loader
    from trusted_key import PUBLIC_KEY_HEX

    try:
        models = load_verified_manifest(models_dir, PUBLIC_KEY_HEX)
    except ModelIntegrityError as e:
        _fail(f"Model files failed the integrity check: {e}. Reinstall SafeSpace.", code=3)

    loader = make_secure_loader(models)
    first_for_file: dict = {}
    choices = []
    for m in models:
        if m.file not in first_for_file:
            first_for_file[m.file] = m
            choices.append((m.id, m.label, m.file))
        else:
            # Same weights, different rule (e.g. crowd_relaxed): registry applies
            # these thresholds on top and stamps "+id" on the version.
            choices.append((m.id, m.label, m.file, m.thresholds))
    model_registry.MODEL_CHOICES[:] = choices

    base = model_registry.ModelRegistry

    class SignedModelRegistry(base):
        def __init__(self, device=None, choices=None, **_ignored):
            super().__init__(device=device, choices=choices, loader=loader)

    model_registry.ModelRegistry = SignedModelRegistry


def _remove_developer_routes(app, profile: str) -> int:
    if profile == "developer":
        return 0
    keep, removed = [], 0
    for r in app.router.routes:
        path = getattr(r, "path", "")
        if (
            path.startswith(DEVELOPER_PREFIXES)
            or path in REMOVED_PATHS
            or any(s in path for s in DEVELOPER_SUBSTRINGS)
        ):
            removed += 1
        else:
            keep.append(r)
    app.router.routes[:] = keep
    return removed


def _add_desktop_routes(app, main, server_ref: dict, data_dir: str) -> None:
    from fastapi import HTTPException

    profile_path = os.path.join(data_dir, "hardware_profile.json")
    bench_lock = threading.Lock()

    @app.get("/desktop/hardware-check")
    def get_hardware_profile():
        if not os.path.isfile(profile_path):
            return {"done": False}
        with open(profile_path, "r", encoding="utf-8") as f:
            return {"done": True, **json.load(f)}

    @app.post("/desktop/hardware-check")
    def run_hardware_check():
        """Time the active model on this computer and estimate how many cameras
        it can watch.  Uses dummy input of the real shape (1, 3, 16, 112, 112)."""
        import platform

        import torch

        import inference_core as core

        if not bench_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="A hardware check is already running.")
        try:
            entry = main.MODELS.active
            device = next(entry.model.parameters()).device
            x = torch.zeros(1, 3, core.CLIP_LENGTH, 112, 112, device=device)
            for _ in range(3):  # warm-up
                core.predict_violence(entry.model, x)
            times = []
            for _ in range(15):
                t0 = time.perf_counter()
                core.predict_violence(entry.model, x)
                times.append((time.perf_counter() - t0) * 1000.0)
            times.sort()
            ms = times[len(times) // 2]
            windows_per_s = 1000.0 / ms if ms > 0 else 0.0
            # Leave 30% headroom for decoding frames, motion crops and the UI.
            cameras = int((windows_per_s * 0.7) // WINDOWS_PER_CAMERA_PER_S)
            result = {
                "device": str(device),
                "cpu": platform.processor() or platform.machine(),
                "cpu_threads": torch.get_num_threads(),
                "cuda_available": torch.cuda.is_available(),
                "model_version": entry.version,
                "ms_per_window": round(ms, 1),
                "windows_per_second": round(windows_per_s, 2),
                "max_cameras": max(cameras, 0),
                "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            with open(profile_path, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2)
            return {"done": True, **result}
        finally:
            bench_lock.release()

    @app.post("/desktop/shutdown")
    def shutdown():
        server = server_ref.get("server")
        if server is not None:
            server.should_exit = True
        return {"ok": True}


def _exit_when_shell_closes(server_ref: dict) -> None:
    """The shell holds our stdin open.  If the shell dies or quits, stdin hits
    EOF and the engine shuts down instead of holding the camera forever."""
    if os.environ.get("SAFESPACE_NO_STDIN_WATCH") == "1" or sys.stdin is None:
        return

    def watch():
        try:
            while sys.stdin.read(1024):
                pass
        except Exception:
            pass
        log.info("Shell closed; shutting down engine")
        server = server_ref.get("server")
        if server is not None:
            server.should_exit = True
        time.sleep(15)  # clean shutdown should finish well before this
        os._exit(0)

    threading.Thread(target=watch, name="safespace-stdin-watch", daemon=True).start()


def main_entry() -> None:
    profile = os.environ.get("SAFESPACE_PROFILE", "desktop").strip().lower() or "desktop"
    port = int(os.environ.get("SAFESPACE_PORT", "8000"))
    if not os.environ.get("SAFESPACE_API_KEY", "").strip():
        _fail("SAFESPACE_API_KEY is not set; the shell must pass a session key")

    paths = _setup_paths()
    _stub_developer_only_modules(profile)
    _install_signed_models(paths["models_dir"])

    import main  # the existing backend: loads models, restores cameras and alerts

    removed = _remove_developer_routes(main.app, profile)
    server_ref: dict = {}
    _add_desktop_routes(main.app, main, server_ref, paths["data_dir"])
    main.add_log(
        f"Desktop engine ready (profile={profile}, data={paths['data_dir']}, "
        f"{removed} developer routes off)",
        kind="system",
    )

    import uvicorn

    config = uvicorn.Config(main.app, host="127.0.0.1", port=port, log_level="info", access_log=False)
    server = uvicorn.Server(config)
    server_ref["server"] = server
    _exit_when_shell_closes(server_ref)
    # The shell waits for this line, then polls GET / until it answers.
    print(f"SAFESPACE_ENGINE_LISTENING 127.0.0.1:{port}", flush=True)
    server.run()


if __name__ == "__main__":
    main_entry()
