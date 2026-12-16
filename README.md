# SafeSpace - AI Safety Monitor

SafeSpace watches camera feeds (laptop webcam, phone IP Webcam, or a phone screen),
looks for fights and bullying, and saves an evidence clip when an incident happens.

It has two parts that run at the same time:

- **Backend** (Python: FastAPI + PyTorch R3D-18) on `http://127.0.0.1:8000`
- **Dashboard** (Next.js) on `http://localhost:3000`, which is what you open in the browser

---

## Quick start

### What you need

- **Python 3.9+**
- **Node.js 18.18+** (includes `npm`)
- **The model weights** (`.pth` files). They are too big for git, so get them from the
  project owner and put them in the project root folder (next to `main.py`):
  - `safespace_bullying_model_v3_weaponized.pth` (+ its `.json`)
  - `safespace_crowd_r3d_20261128.pth` (+ its `.json`)

### Step 1: Get the code

```bash
git clone <repo_url>
cd <repo_folder>
```

### Step 2: Install the backend (Python)

**macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> If PowerShell blocks the activate script, run
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

### Step 3: Install the dashboard (Node)

```bash
cd frontend
npm install
cd ..
```

### Step 4: Set up the API key

The API key is a password you make up. The backend refuses any request that does not
carry it, and the dashboard sends it automatically. You put the **same key in two files**.

**4a. Make up a key.** Any long random string works. To generate one:

```bash
python3 -c "import secrets; print(secrets.token_urlsafe(32))"
```

**4b. Backend key:** copy `.env.example` to `.env` in the project root and paste your key:

```bash
cp .env.example .env                 # Windows: copy .env.example .env
```

```ini
# .env
SAFESPACE_API_KEY=paste-your-key-here
```

**4c. Dashboard key:** copy `frontend/.env.example` to `frontend/.env.local` and paste the
**same** key:

```bash
cp frontend/.env.example frontend/.env.local      # Windows: copy frontend\.env.example frontend\.env.local
```

```ini
# frontend/.env.local
NEXT_PUBLIC_API_URL=http://127.0.0.1:8000
NEXT_PUBLIC_SAFESPACE_KEY=paste-your-key-here
```

Both files are git-ignored, so the key is never committed. The start scripts load `.env`
for you. If you change either file, restart the backend **and** the dashboard.

**Checking it works:** the backend log prints a warning at startup if no key is set, and
`http://127.0.0.1:8000/` shows `"auth_enabled": true` when it is. If the dashboard shows
*"API key missing or invalid"*, the two keys do not match, or the dashboard was not
restarted after editing `frontend/.env.local`.

> You can leave `SAFESPACE_API_KEY` empty to switch authentication off. Only do this when
> the backend listens on your own computer (the default). Always set a key if you use
> `SAFESPACE_LAN=1`.

### Step 5: Run it

**macOS, one click:** double-click `start_all.command` (or run `./start_all.command` in
Terminal). It starts the backend and the dashboard and opens the browser. Press `Ctrl+C`
in that Terminal window to stop both.

**Or run the two parts separately** (two terminals, both from the project root):

Terminal 1, backend:

```bash
./start_backend.command        # macOS (use Terminal.app so it can reach a phone on Wi-Fi)
.\start_backend.ps1            # Windows PowerShell
```

Terminal 2, dashboard:

```bash
cd frontend
npm run dev
```

Then open **http://localhost:3000**.

Start the backend first. Do not add `--reload` to uvicorn: a reload restarts the AI watcher
and drops live cameras. If `uvicorn` is not found, the virtual environment is not active.

### What is in the app

This branch holds the **customer app**. It has three views and a settings window:

- **Live**: every camera, with its state in words. Add, rename, turn off or remove a camera.
- **Incidents**: the saved clips. Watch one and mark it **real fight** or **false alarm**.
- **Activity**: a plain-language log (camera lost, possible fight seen, clip reviewed).
- **Settings**: alarm sound, dark or light appearance, how long clips are kept.

A possible fight shows a red bar and sounds an alarm until someone acknowledges it.

The developer pages (video upload, calibration, evaluation, test bench, model picker and
model view) are not in this branch. Use `feature/test-bench` for them. Their backend
endpoints are still here, but the desktop app switches them off.

### Troubleshooting

| Problem | Fix |
| --- | --- |
| Dashboard says "API key missing or invalid" | Keys in `.env` and `frontend/.env.local` must match exactly; restart both parts. |
| Dashboard shows nothing / cannot reach backend | Backend not running, or `NEXT_PUBLIC_API_URL` is wrong. Open `http://127.0.0.1:8000/` to check. |
| `uvicorn: command not found` | Activate the venv (Step 2) first. |
| "No model weights found" at startup | Put the `.pth` files in the project root, or set `SAFESPACE_MODEL`. |
| Port 8000 or 3000 already in use | Stop the old backend/dashboard (`Ctrl+C`) or close the other app using the port. |

---

## Model weights and thresholds

The `.pth` weights are **not** stored in normal git history (`*.pth` is git-ignored;
`.gitattributes` marks `*.pth` for Git LFS if you choose to track them with
`git add -f`). Use `git lfs pull` if your remote stores them in LFS.

### Model options

The backend loads every model it finds at startup. The customer app always uses the
default, **new crowd model + relaxed framing**. Developers can switch with
`POST /models/active`.

| Option | Weights file | Notes |
| --- | --- | --- |
| Current model (v3) | `safespace_bullying_model_v3_weaponized.pth` | Original model. |
| New crowd model | `safespace_crowd_r3d_20261128.pth` | From the R8 training run (trained with crowd fight footage). |
| New crowd model + relaxed framing | same file as above | Lets a window alert when only 25% of its frames are well framed. |

A missing file only hides its option (a warning is logged). The default is set by
`DEFAULT_MODEL_ID` in `model_registry.py`; if it is missing, the first available one is
used. This applies unless `SAFESPACE_MODEL` points at one of these
files. If `SAFESPACE_MODEL` points at any other `.pth` file, it is added as an extra
"custom" option and selected.

At boot it logs the file's SHA-256 (first 12 chars) and every alert is stamped with
`model_version` (`<file stem>@<sha12>`).

**Thresholds sidecar:** if `<model_stem>.json` exists next to the weights it can carry the
thresholds tuned for that model (any of `alert_threshold`, `spike_threshold`,
`score_history_len`, `alert_cooldown_seconds`, `post_roll_seconds`,
`min_incident_seconds`, `max_incident_seconds`, `spike_requires_confirmation`, either at
the top level or under a `"thresholds"` key). Otherwise the defaults in `thresholds.py` /
`inference_core.py` apply (alert 0.67, spike 0.90). Re-run `video_calibration.py` for each
new model and update its sidecar.

## Reference

The server binds **127.0.0.1 by default**. Set `SAFESPACE_LAN=1` to listen on all
interfaces, and always set `SAFESPACE_API_KEY` when you do.

### Configuration (environment variables)

| Variable | Default | Purpose |
| --- | --- | --- |
| `SAFESPACE_API_KEY` | unset | Set it in `.env` (see Step 4). If set, every endpoint except `GET /` needs header `X-SafeSpace-Key: <key>` or query `?key=<key>` (the query form is for `<img>`/`<video>` tags). Unset = auth disabled (a warning is logged at startup). |
| `SAFESPACE_CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Comma-separated dashboard origins (also used by the LAN bridge). |
| `SAFESPACE_LAN` | unset | `1` makes the start scripts bind `0.0.0.0` instead of `127.0.0.1`. |
| `SAFESPACE_MODEL` | auto | Path to the `.pth` weights (see above). |
| `SAFESPACE_EVAL_THUMBS` | `kaggle_pipeline/out/index/thumbs.zip` | Thumbnails for the Evaluation page (optional). |
| `SAFESPACE_MAX_UPLOAD_MB` | `500` | Upload cap for `/analyze/video` and `/calibration/run` (HTTP 413 above it). |
| `SAFESPACE_LOG_DIR` | `logs` | Rotating log file `safespace.log` (5 MB x 5). |
| `SAFESPACE_EVIDENCE_MAX_MB` / `_MAX_DAYS` | `5000` / `30` | Retention for `evidence/`. |
| `SAFESPACE_UPLOADS_MAX_MB` / `_MAX_DAYS` | `2000` / `7` | Retention for `uploads/`. |
| `SAFESPACE_CALIBRATION_MAX_MB` / `_MAX_DAYS` | `2000` / `7` | Retention for `uploads/calibration/`. |

### Authentication

Setup steps are in [Step 4](#step-4-set-up-the-api-key). How it works:

With `SAFESPACE_API_KEY` set, the dashboard must send `X-SafeSpace-Key` on API calls and
`?key=` on `<img>`/`<video>` URLs (feed, evidence, calibration clips). Requests without a
valid key get `401`. `GET /` (health: includes `model_version`, `auth_enabled`,
`watcher_last_cycle_age_ms`) stays open.

### Retention

At startup and then hourly, a retention job prunes `evidence/`, `uploads/` and
`uploads/calibration/` by age and total size (budgets above; set a value to `0` to disable
that limit). It never deletes evidence of incidents that are still recording/processing,
files that were copied into `data/safe` or `data/unsafe`, or files younger than 10 minutes.
Alerts whose clip was pruned keep their record with `evidence_pruned: true` and no
`evidence_url`.

### Test bench

The Tests page keeps a permanent record of every test, so results can be shown to others.
A test is a video (uploaded, downloaded from YouTube, or picked from Calibration uploads)
plus its ground truth: the category, whether it should alert, the seconds where violence
happens, and a description written before the result is seen. Each run of a test stores:

- the input: original file name, source URL and credit, size, resolution, frame rate,
  length and the video's SHA-256 fingerprint;
- the system under test: model, weights hash, every threshold, the app's git commit, the
  device and how long scoring took;
- the output: each alert (with its cut clip), the score of every scored window and summary
  numbers;
- a reviewer's observations.

Verdicts (detected, missed, false alarm, correctly quiet, or observed for exploratory tests)
are worked out when a test is read, so correcting the ground truth re-grades every run. An
alert counts as a detection only if it overlaps the marked violent seconds. Run a test again
with another model to compare them; every run is kept. Each test page prints as a report
(Print / save as PDF) and downloads as JSON.

Records live in `testbench/<test_id>/` (`test.json`, the video and each run's clips). The
folder is outside `uploads/`, so retention never deletes it, and it is not in git. Set
`SAFESPACE_TESTBENCH_DIR` to keep it elsewhere.

### How incidents work

One fight = one alert. An incident **opens** on a confirmed spike (a window >= 0.90 that
is confirmed by the next window >= 0.67) or on a sustained average (2 consecutive windows
with the 4-window average >= 0.67). It stays open while scores re-trigger, and **closes**
after 5 s of calm (min 10 s, max 120 s), then a 5 s cooldown applies. Alerts carry
`status` (`recording` -> `processing` -> `ready` / `failed`), `trigger`, `peak`,
`n_triggers`, `end_timestamp` and `model_version`. Degraded cameras (< 8 real fps),
global-motion clips (shake / lighting changes) and unsuitable framing only **block opening**
new incidents; they never stop an active recording.

### Useful backend endpoints

- `http://127.0.0.1:8000/` — health (open even when an API key is set)
- `http://127.0.0.1:8000/cameras` — per-camera diagnostics JSON
- `http://127.0.0.1:8000/alerts` — recent alerts
- `http://127.0.0.1:8000/logs` — system logs
- `http://127.0.0.1:8000/cameras/<id>/preview` — legacy HTML preview

## Phone Camera (IP Webcam) Setup

1. Put the **phone and PC on the same Wi-Fi**.
2. Install **IP Webcam** (Android) or an equivalent IP camera app on the phone.
3. Start the stream server in the app and note the phone's IP address (for example, `192.168.1.5`).
4. Close any browser tabs already viewing `http://PHONE_IP:8080`, since many phone camera apps only allow one client.
5. In the SafeSpace dashboard:
   - Click **Add camera** and choose **On the network**
   - Give it a name and type the address the phone shows, e.g. `192.168.1.5:8080`
   - Click **Connect camera**

If the phone connection fails, Windows firewall or phone app access can be the issue. Allow Python/PowerShell or the browser through the firewall, and try again.

### Phone screen as a camera (Android, USB)

`screen_bridge.py` streams an Android phone's screen to SafeSpace as if it were an IP
Webcam, for example to test with a video playing on the phone. It needs `adb` and
`ffmpeg` installed and the phone connected by USB with USB debugging on.

```bash
python screen_bridge.py                       # optional: --crop LEFT,TOP,WIDTH,HEIGHT (percent) --port 8090
```

Then add a camera **On the network** with the address `127.0.0.1:8090`.
Everything on the phone screen is captured, notifications included.

### Quick test without a phone

Use the laptop webcam option in the dashboard if no phone stream is available.

## Training & Fine-Tuning

To fine-tune the model using custom videos:

1. Prepare your training folders:
   - `data/safe/` → short `.mp4` videos of normal behavior
   - `data/unsafe/` → short `.mp4` videos of fights/incidents
     _(Both folders are required. Do not train with only one class.)_

2. Run the training script:

```powershell
python train.py
```

`train.py` fine-tunes the currently selected model (layer4 at 1e-5, fc at 1e-3, earlier
layers frozen, sqrt class weights, 15% validation hold-out, fixed seed) using the same
frame preparation as live mode. It **never overwrites** weights: it writes
`safespace_bullying_model_ft_<timestamp>.pth` plus a `.json` sidecar.

3. Restart the backend with the new weights, then re-run `video_calibration.py` on some
   footage and adjust the sidecar thresholds if needed:

```powershell
$env:SAFESPACE_MODEL = "safespace_bullying_model_ft_<timestamp>.pth"
.\start_backend.ps1
```

## API Overview

| Method | Path                                | Purpose                                                |
| ------ | ----------------------------------- | ------------------------------------------------------ |
| GET    | `/`                                 | Health (open): model version, watcher heartbeat, auth |
| GET    | `/cameras`                          | All cameras: fps, degraded/frozen/offline, coverage    |
| POST   | `/cameras/{id}/connect`             | `{ ip, port?, path?, wifi_name? }` (ip validated)      |
| POST   | `/cameras/{id}/disconnect`          | Stop camera                                            |
| PATCH  | `/cameras/{id}`                     | Rename: `{ label }`                                    |
| POST   | `/cameras/{id}/reconnect`           | Start again with the last settings                     |
| GET    | `/cameras/{id}/frame.jpg`           | Newest frame (204 when there is none)                  |
| GET    | `/alerts?limit=`                    | Newest alerts (one per incident), verdict, clip state  |
| POST   | `/alerts/{clip}/review`             | `{ verdict }`: `confirmed`, `false_alarm` or `null`    |
| GET    | `/activity?limit=&before=`          | Customer activity log, newest first                    |
| GET    | `/storage`                          | Clip count, disk use and retention limits              |
| GET    | `/evidence/{filename}/poster.jpg`   | Still image for a clip                                 |
| GET    | `/logs`                             | System event log                                       |
| GET    | `/cameras/{id}/feed`                | Live MJPEG stream                                      |
| GET    | `/evidence/{filename}`              | Play/download an evidence MP4                          |
| POST   | `/analyze/video`                    | Upload a recording; get would_alert / safe verdict     |
| POST   | `/analyze/evidence/{filename}`      | Re-analyze a saved evidence clip                       |
| POST   | `/review/label-evidence/{filename}` | Copy clip to `data/safe` or `data/unsafe` for training |
| GET    | `/tests`                            | All tests, each run's verdict, totals per model        |
| POST   | `/tests`                            | Create a test from a video and run it once             |
| GET    | `/tests/{id}`                       | Full test record with verdicts and window scores       |
| PATCH  | `/tests/{id}`                       | Edit ground truth / description (runs are re-graded)   |
| POST   | `/tests/{id}/runs`                  | Run the test again (another model or thresholds)       |
| PATCH  | `/tests/{id}/runs/{run_id}`         | Save a reviewer's observations                         |
| DELETE | `/tests/{id}` / `/tests/{id}/runs/{run_id}` | Delete a test or one run                       |

## Notes for Windows users

- Use PowerShell or Command Prompt as administrator if you hit permission errors.
- If camera access is blocked, allow Python, PowerShell, and your browser through Windows Firewall.
- There is no built-in Windows version of `start_lan_bridge.command`; the app is intended to run directly on the local network. On non-macOS systems the LAN bridge is never auto-started (the helper prints a clear message instead).
- If the phone app offers a browser preview, close that preview before connecting from the dashboard.

## Reliability notes

- **Timing:** every frame is timestamped and clips are built by sampling at 1/15 s steps
  back from the newest frame, so a slow camera never makes motion look faster. Below 8
  real fps a camera is `degraded` and cannot open incidents.
- **Discontinuities:** a grab failure, a frame gap > 0.3 s or a reconnect clears the clip
  buffer and bumps the camera `generation`; the watcher resets score history and warms up.
- **Watchdog:** the dashboard log reports a stalled AI watcher, frozen streams (same image
  for ~3 s), offline cameras and low fps. Stopped cameras with a saved source are retried
  every 30 s (an operator Disconnect is respected).
- **LAN bridge:** each camera has its own upstream (`/shot/<camera_id>.jpg`); only private
  LAN hosts can be configured and CORS is limited to the dashboard origins.
- **Logs:** `logs/safespace.log` (rotating) in addition to the dashboard log feed.
