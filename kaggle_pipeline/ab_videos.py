"""Old vs new model on the local videos (run from repo root with .venv python).
Usage: ab_videos.py <new run name, e.g. r3>
"""
import hashlib, json, glob, os, subprocess, sys

run = sys.argv[1]
MODELS = {run: f"kaggle_pipeline/out/{run}/model.pth"}
if "--no-v3" not in sys.argv:
    MODELS = {"v3": "safespace_bullying_model_v3_weaponized.pth", **MODELS}
videos, seen = [], set()
for pat in ("uploads/*.mp4", "evidence/*.mp4", "data/safe/*.mp4", "data/unsafe/*.mp4"):
    for v in sorted(glob.glob(pat)):
        h = hashlib.md5(open(v, "rb").read()).hexdigest()
        if h not in seen:  # skip byte-identical copies
            seen.add(h)
            videos.append(v)
for i, v in enumerate(videos):
    for tag, pth in MODELS.items():
        out = f"calibration_out/{tag}/{os.path.splitext(v.replace('/', '__'))[0]}"
        r = subprocess.run([sys.executable, "video_calibration.py", v, "--model-path", pth, "--out", out],
                           capture_output=True, text=True)
        os.makedirs(out, exist_ok=True)
        open(f"{out}/stdout.txt", "w").write(r.stdout + r.stderr)
        print(f"[{i + 1}/{len(videos)}] {tag} {v} exit={r.returncode}", flush=True)
        print("\n".join(r.stdout.strip().splitlines()[-8:]), flush=True)
print("AB DONE")
