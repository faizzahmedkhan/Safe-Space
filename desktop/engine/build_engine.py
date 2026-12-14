"""Freeze the engine with PyInstaller into desktop/engine/dist/safespace-engine/.

Run on each platform you ship (PyInstaller does not cross-compile):

    python desktop/engine/build_engine.py

The Tauri build then copies that folder into the app (see tauri.conf.json,
bundle.resources).  --onedir is used because --onefile would unpack about
a gigabyte of torch into a temp folder on every start.
"""

from __future__ import annotations

import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BACKEND = os.path.abspath(os.path.join(HERE, "..", ".."))
DIST = os.path.join(HERE, "dist")
WORK = os.path.join(HERE, "build")


def main() -> None:
    import PyInstaller.__main__

    if not os.path.isfile(os.path.join(BACKEND, "main.py")):
        sys.exit(f"main.py not found in {BACKEND}")
    from trusted_key import PUBLIC_KEY_HEX  # noqa: E402  (HERE is on sys.path when run as a script)

    if set(PUBLIC_KEY_HEX) == {"0"}:
        print("WARNING: engine/trusted_key.py still has the placeholder key; the app will refuse to load models.")

    args = [
        os.path.join(HERE, "safespace_engine.py"),
        "--name", "safespace-engine",
        "--onedir",
        "--console",            # the shell hides the window (CREATE_NO_WINDOW); stdin must work
        "--noconfirm",
        "--clean",
        "--distpath", DIST,
        "--workpath", WORK,
        "--specpath", WORK,
        "--paths", BACKEND,
        "--paths", HERE,
        "--hidden-import", "main",
        "--collect-submodules", "uvicorn",
        "--collect-all", "imageio_ffmpeg",   # bundles the ffmpeg binary for evidence clips
        "--collect-all", "torchvision",      # includes torchvision's compiled ops (_C)
        # Developer-only or unused: keep the app smaller.
        "--exclude-module", "yt_dlp",
        "--exclude-module", "tkinter",
        "--exclude-module", "matplotlib",
        "--exclude-module", "IPython",
        "--exclude-module", "notebook",
        "--exclude-module", "pytest",
    ]
    PyInstaller.__main__.run(args)
    shutil.rmtree(WORK, ignore_errors=True)
    exe = "safespace-engine.exe" if os.name == "nt" else "safespace-engine"
    print(f"Built {os.path.join(DIST, 'safespace-engine', exe)}")


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    main()
