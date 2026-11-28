"""Per-source adapters: turn each dataset's real layout into ingest tasks.

Layouts were confirmed by the `safespace-00-explore` kernel.
"""
from __future__ import annotations

import glob
import os
import random
import re
import subprocess
import urllib.request
import zipfile

import cv2
import numpy as np

IN = "/kaggle/input"
EXT = "/tmp/ext"
UA = {"User-Agent": "dataset-fetch"}
NOTES = []


def find_dir(*parts):
    """First directory under /kaggle/input whose path ends with the given parts."""
    suffix = "/".join(parts)
    for root, dirs, _ in os.walk(IN):
        if root.endswith("/" + suffix):
            return root
        if root.count("/") > 9:
            dirs[:] = []
    raise FileNotFoundError(suffix)


def videos(d):
    return sorted(p for p in glob.glob(os.path.join(glob.escape(d), "*"))
                  if p.lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".webm")))


def task(source, path, label, orig, video_id, scene_id, max_clips, **kw):
    return dict(source=source, path=path, label=label, orig_label=orig, video_id=video_id,
                scene_id=str(scene_id), max_clips=max_clips, **kw)


def stem(p):
    return os.path.splitext(os.path.basename(p))[0]


# ------------------------------------------------------------------ mounted
def scvd():
    base = find_dir("SCVD", "SCVD_converted")
    out = []
    for split in ("Train", "Test"):
        for cls in ("Normal", "Violence", "Weaponized"):
            for p in videos(os.path.join(base, split, cls)):
                label = "normal" if cls == "Normal" else "dangerous"
                vid = f"{split}_{stem(p)}"
                out.append(task("SCVD", p, label, cls, vid, vid, 3, license="SCVD research"))
    return out


def rwf():
    base = find_dir("rwf-2000", "RWF-2000")
    out = []
    for split in ("train", "val"):
        for cls, label in (("Fight", "dangerous"), ("NonFight", "normal")):
            for p in videos(os.path.join(base, split, cls)):
                yt = re.sub(r"_\d+$", "", stem(p))  # clips of one YouTube video
                out.append(task("RWF2000", p, label, cls, f"{split}_{cls}_{stem(p)}", yt, 1,
                                license="RWF-2000 research"))
    return out


def ubi():
    base = None
    for root, dirs, _ in os.walk(IN):
        if root.endswith("UBI_FIGHTS") and "annotation" in dirs and "videos" in dirs:
            base = root
            break
    assert base, "UBI_FIGHTS with annotations not found"
    out, missing = [], 0
    for p in videos(os.path.join(base, "videos", "normal")):
        out.append(task("UBI", p, "normal", "normal", stem(p), stem(p), 1, license="UBI-Fights research"))
    for p in videos(os.path.join(base, "videos", "fight")):
        ann = os.path.join(base, "annotation", stem(p) + ".csv")
        if not os.path.isfile(ann):
            missing += 1
            continue
        flags = np.array([int(float(x.split(",")[0])) for x in open(ann).read().split() if x.strip()])
        cap = cv2.VideoCapture(p)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        edges = np.flatnonzero(np.diff(np.concatenate([[0], flags, [0]])))
        segs = [(a / fps, b / fps) for a, b in zip(edges[::2], edges[1::2]) if b - a >= fps]
        if segs:
            out.append(task("UBI", p, "dangerous", "fight", stem(p), stem(p), 3, segments=segs,
                            license="UBI-Fights research"))
    NOTES.append(f"UBI fight videos without annotation: {missing}")
    return out


def xd(n_normal=450, seed=42):
    """YouTube-sourced (v=...) XD videos only; films and games are excluded."""
    url = "https://roc-ng.github.io/XD-Violence/images/annotations.txt"
    text = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120).read().decode()

    def key(name):
        return re.sub(r"[#_]", "", name)

    ann = {}
    for line in text.splitlines():
        parts = line.split()
        if parts:
            nums = [int(v) for v in parts[1:]]
            ann[key(parts[0])] = list(zip(nums[::2], nums[1::2]))
    base = find_dir("xd-violence")
    out, normals, unmatched = [], [], 0
    for split in ("train", "test"):
        for p in sorted(glob.glob(f"{base}/{split}/*/*.mp4")):
            name = stem(p).split("_", 1)[1]  # drop the category prefix
            if not name.startswith("v="):
                continue
            yt = name[2:].split("__")[0]
            labels = name.rsplit("_label_", 1)[1].split("-")
            if labels[0] == "A":
                normals.append(task("XD", p, "normal", "A", f"{split}_{name}", yt, 1,
                                    camera_type="web", license="XD-Violence research"))
            elif split == "test" and {"B1", "B4"} & set(labels):
                frames = ann.get(key(name))
                if not frames:
                    unmatched += 1
                    continue
                cap = cv2.VideoCapture(p)
                fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
                cap.release()
                orig = "Riot" if "B4" in labels else "Fighting"
                out.append(task("XD", p, "dangerous", orig, f"{split}_{name}", yt, 4,
                                segments=[(a / fps, b / fps) for a, b in frames],
                                camera_type="web", license="XD-Violence research"))
    NOTES.append(f"XD: {len(normals)} YouTube normals available, sampled {min(n_normal, len(normals))}; "
                 f"{len(out)} dangerous videos, {unmatched} without annotation")
    random.Random(seed).shuffle(normals)
    return out + normals[:n_normal]


def violent_flows():
    base = find_dir("violent-flows", "movies")
    out = []
    for p in sorted(glob.glob(f"{base}/*/*/*.avi")):
        cls = p.split("/")[-2]
        label = "dangerous" if cls == "Violence" else "normal"
        out.append(task("ViolentFlows", p, label, cls, stem(p), stem(p), 1, camera_type="web"))
    return out


KINETICS = ["marching", "celebrating", "cheerleading", "applauding", "country line dancing",
            "square dancing", "zumba", "jumpstyle dancing", "headbanging", "dancing gangnam style"]


def kinetics():
    base = find_dir("kinetics400_5per", "train")
    out, used = [], []
    for cls in KINETICS:
        vs = videos(os.path.join(base, cls))
        if vs:
            used.append(f"{cls}({len(vs)})")
        for p in vs:
            out.append(task("Kinetics", p, "normal", cls, stem(p), stem(p), 1, camera_type="broadcast",
                            license="Kinetics (YouTube) research"))
    NOTES.append("Kinetics classes: " + ", ".join(used))
    return out


def crohd():
    base = find_dir("HT21")
    out = []
    for d in sorted(glob.glob(f"{base}/*/HT21-*")):
        frames = sorted(glob.glob(d + "/img1/*.jpg"))
        fps = 25.0
        ini = os.path.join(d, "seqinfo.ini")
        if os.path.isfile(ini):
            m = re.search(r"frameRate\s*=\s*([\d.]+)", open(ini).read())
            fps = float(m.group(1)) if m else fps
        name = os.path.basename(d)
        out.append(dict(task("CroHD", None, "normal", "crowd", name, name, 28,
                             license="CC BY-NC-SA 3.0"), frames=frames, src_fps=fps))
    return out


def shanghaitech():
    base = find_dir("SHANGHAI", "SHANGHAI_TRAIN")
    out, skipped = [], 0
    for d in sorted(glob.glob(f"{base}/frames/*")):
        name = os.path.basename(d)
        lab = f"{base}/label/{name}.npy"
        # This mirror uses the weakly-supervised re-split: some "train" videos
        # contain anomalies.  Keep only videos whose frame labels are all zero.
        if not os.path.isfile(lab) or np.load(lab).max() != 0:
            skipped += 1
            continue
        frames = sorted(glob.glob(d + "/*.jpg"))
        out.append(dict(task("ShanghaiTech", None, "normal", "campus", name, name.split("_")[0], 2,
                             license="ShanghaiTech research"), frames=frames, src_fps=25.0))
    NOTES.append(f"ShanghaiTech: {len(out)} all-normal videos, {skipped} skipped (anomalies/no label)")
    return out


# ------------------------------------------------------------------ downloads
def _fetch(url, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=600) as r, open(dst, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                return dst
            f.write(b)


def _clone(repo):
    d = f"{EXT}/{repo.split('/')[1]}"
    if not os.path.isdir(d):
        subprocess.run(["git", "clone", "--depth", "1", f"https://github.com/{repo}", d], check=True, timeout=1800)
    return d


def scf():
    d = _clone("sayibet/fight-detection-surv-dataset")
    out = []
    for cls, label in (("fight", "dangerous"), ("noFight", "normal")):
        for p in videos(f"{d}/{cls}"):
            out.append(task("SCF", p, label, cls, stem(p), stem(p), 1))
    return out


def vioperu():
    d = _clone("hhuillcen/VioPeru")
    out = []
    for sub, cls, label in (("train/Fight", "Fight", "dangerous"), ("val/Fight", "Fight", "dangerous"),
                            ("train/NonFight", "NonFight", "normal"), ("val/NonFight", "NonFight", "normal"),
                            ("false_positives_validation", "FPval", "normal")):
        for p in videos(f"{d}/{sub}"):
            vid = f"{sub.replace('/', '_')}_{stem(p)}"
            out.append(task("VioPeru", p, label, cls, vid, vid, 1))
    return out


def bus(per_class=150, seed=42):
    z = _fetch("https://zenodo.org/api/records/7044203/files/bus-violence.zip/content", f"{EXT}/bus.zip")
    with zipfile.ZipFile(z) as zf:
        zf.extractall(f"{EXT}/bus")
    pools = {"dangerous": [], "normal": []}
    for p in sorted(glob.glob(f"{EXT}/bus/**/*.*", recursive=True)):
        if not p.lower().endswith((".mp4", ".avi")):
            continue
        parts = [x.lower().replace("-", "").replace("_", "").replace(" ", "") for x in p.split("/")[-4:-1]]
        if any(x in ("noviolence", "nonviolence", "noviolent", "nonviolent") for x in parts):
            pools["normal"].append(p)
        elif any(x in ("violence", "violent") for x in parts):
            pools["dangerous"].append(p)
    NOTES.append(f"Bus files: { {k: len(v) for k, v in pools.items()} }; example {sum(pools.values(), [])[:3]}")
    assert pools["normal"] and pools["dangerous"], NOTES[-1]
    out = []
    for label, ps in pools.items():
        random.Random(seed).shuffle(ps)
        for p in ps[:per_class]:
            vid = "_".join(p.split("/")[-3:])
            out.append(task("BusViolence", p, label, label, vid, vid, 1, license="CC BY-NC"))
    return out


def vscrowd(max_videos=634):
    from huggingface_hub import snapshot_download
    d = snapshot_download("HopLeeTop/VSCrowd", repo_type="dataset", local_dir=f"{EXT}/vscrowd",
                          allow_patterns=["videos.z*"])
    full = f"{EXT}/vscrowd_full.zip"
    subprocess.run(f"cd {d} && zip -q -s 0 videos.zip --out {full}", shell=True, check=True)
    for p in glob.glob(f"{d}/videos.z*"):
        os.remove(p)
    subprocess.run(["unzip", "-q", "-o", full, "-d", f"{EXT}/vscrowd_x"], check=True)
    os.remove(full)
    root = f"{EXT}/vscrowd_x"
    out = []
    for dp, _, files in os.walk(root):
        jpgs = sorted(f for f in files if f.lower().endswith((".jpg", ".png", ".jpeg")))
        if len(jpgs) >= 17:
            name = os.path.relpath(dp, root).replace("/", "_")
            out.append(dict(task("VSCrowd", None, "normal", "crowd", name, name, 1, license="MIT"),
                            frames=[os.path.join(dp, f) for f in jpgs], src_fps=25.0))
        for f in files:
            if f.lower().endswith((".mp4", ".avi", ".mov")):
                name = stem(f)
                out.append(task("VSCrowd", os.path.join(dp, f), "normal", "crowd", name, name, 1, license="MIT"))
    NOTES.append(f"VSCrowd: {len(out)} videos/sequences")
    return sorted(out, key=lambda t: t["video_id"])[:max_videos]


def fdst():
    subprocess.run("pip install -q gdown", shell=True, check=True)
    d = f"{EXT}/fdst"
    subprocess.run(["gdown", "--folder", "--remaining-ok", "-O", d,
                    "https://drive.google.com/drive/folders/19c2X529VTNjl3YL1EYweBg60G70G2D-w"],
                   check=False, timeout=3600)
    for z in glob.glob(f"{d}/**/*.zip", recursive=True):
        subprocess.run(["unzip", "-q", "-o", z, "-d", z[:-4]], check=False)
    out = []
    for dp, _, files in os.walk(d):
        jpgs = sorted((f for f in files if f.lower().endswith(".jpg")),
                      key=lambda f: [int(x) for x in re.findall(r"\d+", f)] or [0])
        if len(jpgs) >= 17:
            name = os.path.relpath(dp, d).replace("/", "_")
            out.append(dict(task("FDST", None, "normal", "crowd", name, name, 2),
                            frames=[os.path.join(dp, f) for f in jpgs], src_fps=30.0))
    NOTES.append(f"FDST: {len(out)} sequences")
    return out


GROUPS = {
    "scvd": [scvd], "rwf": [rwf], "ubi": [ubi], "xd": [xd],
    "crowd": [crohd, shanghaitech, kinetics], "vscrowd": [vscrowd],
    "web": [scf, vioperu, bus, violent_flows, fdst],
}


def run_group(name, limit=None):
    import ingest
    tasks = []
    for fn in GROUPS[name]:
        try:
            got = fn()
            print(fn.__name__, len(got), "tasks", flush=True)
            tasks += got
        except Exception as e:
            import traceback
            traceback.print_exc()
            NOTES.append(f"SOURCE FAILED {fn.__name__}: {type(e).__name__}: {e}")
    assert tasks, NOTES
    tasks = ingest.cap_per_scene(tasks, 30)
    return ingest.run(name, tasks, limit=limit, notes=NOTES)
