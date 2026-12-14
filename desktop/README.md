# SafeSpace desktop app

A Tauri 2 desktop app that runs the existing SafeSpace backend on the user's own computer and shows a dashboard. **The backend code (`main.py` and the rest) is not changed.** The engine wrapper sets it up the way an installed app needs.

This README covers building on Windows. For a Mac, see [README-macOS.md](README-macOS.md).

```
desktop/
  engine/                  the backend, wrapped for the desktop app
    safespace_engine.py    entry point: data folder, session key, signed models, desktop-only routes
    model_manifest.py      verifies the signed manifest, loads .safetensors (no pickle)
    trusted_key.py         public key that model bundles must be signed with
    build_engine.py        freezes the engine with PyInstaller
    requirements-desktop.txt
  tools/
    prepare_models.py      keygen / build (convert + sign) / verify
    models.spec.json       which .pth files become which models, with thresholds
  models/                  output of prepare_models.py (not in git)
  ui/                      temporary dashboard until the Next.js one is final
  src-tauri/               the desktop shell (Rust)
```

## How it runs

1. The shell picks a free port on `127.0.0.1` and makes a random 64-character session key.
2. It starts the engine with `SAFESPACE_DATA_DIR`, `SAFESPACE_PORT`, `SAFESPACE_API_KEY` and `SAFESPACE_MODELS_DIR`.
3. The engine verifies the model signature and hashes. If anything is wrong it exits with code 3 and the app shows "Model files failed the integrity check". It does not restart in that case.
4. The engine moves into the data folder, so `alerts.json`, `evidence/`, `cameras_config.json` and `logs/` land there. It removes the developer routes (upload, calibration, test bench, evaluation, model view, `/docs`) and starts listening.
5. The shell polls `GET /` until it answers, then tells the dashboard the URL and key (`engine_info` command, `engine-status` event).
6. If the engine crashes, the shell restarts it. After 3 quick failures it stops and shows the reason.
7. Closing the window hides it to the tray and monitoring continues. **Quit** in the tray menu asks the engine to shut down cleanly. If the shell itself dies, the engine sees its stdin close and exits, so no orphan process keeps the camera.
8. New alerts raise an OS notification from the shell, even while the window is hidden.

Data folder: `%APPDATA%\SafeSpace` on Windows, `~/Library/Application Support/SafeSpace` on macOS, `~/.local/share/SafeSpace` on Linux. The engine also writes `hardware_profile.json` there after the hardware check.

## One-time setup (Windows)

All commands below are for **PowerShell**, run from the `Safe-Space` folder unless a step says `cd desktop`.

- **Rust** from https://rustup.rs (pick the MSVC toolchain) and **Node.js 18+**.
- **Visual Studio Build Tools** with "Desktop development with C++". WebView2 is already on Windows 10 and 11.
- A Python 3.10+ venv for the engine, separate from the developer `.venv`:

```powershell
py -3.11 -m venv .venv-desktop
.\.venv-desktop\Scripts\Activate.ps1
python -m pip install -r desktop\engine\requirements-desktop.txt
cd desktop; npm install; cd ..
```

If PowerShell blocks `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

Every later step assumes the venv is active: your prompt starts with `(.venv-desktop)`. Then `python` is the venv's Python. `py` is not: it always starts the system Python.

## Step 1: make the signing key (once per team)

```powershell
python desktop\tools\prepare_models.py keygen --out ~\safespace-signing.key
```

Paste the printed public key into `desktop\engine\trusted_key.py` and commit that. **Never commit the `.key` file or share it in chat.** Keep it in one place the team trusts, such as a password manager. Anyone with it can sign models the app will trust.

## Step 2: build the signed model bundle

The app ships one model: the crowd model with relaxed framing (`safespace_crowd_r3d_20261128.pth`, alert 0.60, spike 0.90, a window may alert when 25% of its frames are well framed). There is no model picker, and the engine turns off `POST /models/active`. `desktop\tools\models.spec.json` holds these settings.

```powershell
python desktop\tools\prepare_models.py build --spec desktop\tools\models.spec.json --key ~\safespace-signing.key --out desktop\models
```

This converts each `.pth` to `.safetensors`, checks that the converted model gives exactly the same output, writes `models.manifest.json` with each file's SHA-256 and thresholds, and signs it. Alerts keep the same model version string as the developer backend (`safespace_crowd_r3d_20261128@<first 12 of the .pth hash>+crowd_relaxed`). Re-run it whenever a model or a threshold changes.

To check a bundle without the private key:

```powershell
python desktop\tools\prepare_models.py verify --models-dir desktop\models
```

## Run in development

The engine runs from source, so backend edits show up on the next start:

```powershell
cd desktop
$env:SAFESPACE_ENGINE_PY = (Resolve-Path ..\.venv-desktop\Scripts\python.exe).Path
npm run dev
```

The path must be absolute (`Resolve-Path` does that), because the engine starts inside the data folder. `$env:` lasts only for this PowerShell window.

Engine output goes to `%APPDATA%\SafeSpace\logs\engine-console.log`. The backend's own log is `safespace.log` next to it.

## Build the installer

```powershell
python desktop\engine\build_engine.py      # -> desktop\engine\dist\safespace-engine\
cd desktop
npm run build                              # -> desktop\src-tauri\target\release\bundle\ (.msi and -setup.exe)
```

Build on the platform you ship to: neither PyInstaller nor Tauri cross-compiles. A macOS version would need the same steps on a Mac.

`npm run build` adds `tauri.bundle.conf.json`, which copies the frozen engine and `models/` into the app.

Size: the engine folder is mostly PyTorch. PyPI's torch wheels for Windows and macOS are CPU-only (macOS includes MPS), so those builds stay reasonable. On Linux the default wheel includes CUDA and the engine came out at 5.2 GB in testing. A GPU edition for Windows needs the CUDA wheel from pytorch.org's own package index and will be about 2 GB bigger.

## Switching to the Next.js dashboard

When the Next.js frontend is final, the shell can load it instead of `ui/`:

1. `frontend/next.config.ts`: add `output: "export"` and `images: { unoptimized: true }`.
2. Remove or rework `app/tests/[id]`. The test bench is developer-only and a static export cannot serve that dynamic route. Use `tests/view?id=` if you keep it.
3. `frontend/src/lib/api.ts`: read the URL and key from the shell instead of `NEXT_PUBLIC_*`:

   ```ts
   let API_URL = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";
   let API_KEY = process.env.NEXT_PUBLIC_SAFESPACE_KEY || "";

   /** Call once before the first request (e.g. in a client gate in layout.tsx). */
   export async function initDesktopApi(): Promise<void> {
     const tauri = (window as any).__TAURI__;
     if (!tauri) return; // plain browser: keep the env values
     const apply = (i: { url: string; key: string }) => { API_URL = i.url; API_KEY = i.key; };
     apply(await tauri.core.invoke("engine_info"));
     tauri.event.listen("engine-status", (e: any) => apply(e.payload)); // port changes after a restart
   }
   ```

   Then show "Starting engine..." until `engine_info().state` is `"ready"`.
4. `src-tauri/tauri.conf.json`: set `"frontendDist": "../../frontend/out"`, and for development add `"devUrl": "http://localhost:3000"` and `"beforeDevCommand": "npm --prefix ../frontend run dev"`. The dev server needs `'unsafe-eval'` in `script-src`, so loosen the CSP in development only.

## Not done yet

- **App updates:** add `tauri-plugin-updater` once you have a release host. Run `npx tauri signer generate`, put the public key in the config, and keep the private key with the model signing key.
- **OS code signing:** Apple Developer ID and notarization on macOS (the bundled engine binaries must be signed too), Authenticode on Windows. Unsigned builds work but show a warning on first launch.
- **Apple GPU:** `main.py` picks `cuda` or `cpu`. Adding `mps` is a one-line change there, but test that scores match the CPU first.
- **RTSP cameras** and keeping camera passwords in the OS keychain.

## What was tested (13 Dec 2026, Linux, CPU only)

- `prepare_models.py`: keygen, conversion of `safespace_bullying_model.pth` with identical outputs, signing, verify.
- The engine from source and frozen with PyInstaller: starts, loads the signed model, requires the key (401 without it), returns 404 for developer routes, sends CORS headers for `tauri://localhost`, runs the hardware check, and exits when stdin closes.
- Tampered manifest and tampered weights: the engine refuses to start, with exit code 3.
- The Tauri shell compiles. In a virtual display it started the engine, the dashboard connected with the session key and ran the hardware check, and the engine exited when the shell was killed.
- Not tested here: real webcams, the tray Quit path, notifications, and Windows or macOS builds.
