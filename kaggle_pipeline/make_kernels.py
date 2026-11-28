"""Generate kernel folders and sync the private code dataset.

Usage:
  python make_kernels.py sync "message"          # push code dataset version
  python make_kernels.py ingest [--limit N] g..  # write ingest kernels
"""
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
USER = "faizzahmedkhan"
K = os.path.expanduser("~/.local/kaggle-env/bin/kaggle")
CODE = f"{USER}/safespace-code"

INGEST_SOURCES = {
    "scvd": ["toluwaniaremu/smartcity-cctv-violence-detection-dataset-scvd"],
    "rwf": ["daniazehra/rwf-2000"],
    "ubi": ["kathmapriyan/ubi-fights"],
    "xd": ["bypktt/xd-violence"],
    "crowd": ["hoangxuanviet/crohd-head-tracking-21", "nikanvasei/shanghaitech-campus-dataset",
              "rohanmallick/kinetics-train-5per"],
    "vscrowd": [],
    "web": ["kabeleswarpe/violent-flows"],
}

BOOT = '''import glob, os, sys
code = os.path.dirname(glob.glob("/kaggle/input/**/frame_prep.py", recursive=True)[0])
sys.path.insert(0, code)
'''


def write_kernel(slug, body, gpu=False, datasets=(), kernels=()):
    d = os.path.join(HERE, "kernels", slug)
    os.makedirs(d, exist_ok=True)
    meta = {"id": f"{USER}/safespace-{slug}", "title": f"safespace-{slug}", "code_file": "run.py",
            "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": gpu, "enable_internet": True,
            "dataset_sources": [CODE, *datasets],
            "kernel_sources": [f"{USER}/safespace-{k}" for k in kernels], "competition_sources": []}
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    open(os.path.join(d, "run.py"), "w").write(BOOT + body)
    return d


def sync(msg):
    out = os.path.join(HERE, "code_dataset")
    for f in ["frame_prep.py", "inference_core.py", "thresholds.py", "clip_sampler.py", "incident.py"]:
        shutil.copy(os.path.join(ROOT, f), out)
    for f in os.listdir(os.path.join(HERE, "lib")):
        if f.endswith(".py"):
            shutil.copy(os.path.join(HERE, "lib", f), out)
    man = os.path.join(HERE, "out", "manifest_final.csv")
    if os.path.exists(man):
        shutil.copy(man, out)
    subprocess.run([K, "datasets", "version", "-p", out, "-m", msg], check=True)


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "sync":
        sync(args[0])
    elif cmd == "ingest":
        limit = None
        if args and args[0] == "--limit":
            limit, args = int(args[1]), args[2:]
        for g in args:
            d = write_kernel(f"02-ingest-{g}", f"import sources\nsources.run_group({g!r}, limit={limit})\n",
                             datasets=INGEST_SOURCES[g])
            print(d)
