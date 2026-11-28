import os, json, subprocess, urllib.request, collections
def tree(root, depth=0, maxd=6):
    try: entries = sorted(os.scandir(root), key=lambda e: e.name)
    except Exception as e: print("ERR", root, e); return
    dirs = [e for e in entries if e.is_dir()]; files = [e.name for e in entries if e.is_file()]
    ext = collections.Counter(os.path.splitext(f)[1].lower() for f in files)
    print("  "*depth + root.split("/")[-1] + f"/  d={len(dirs)} f={len(files)} {dict(ext)} " + (str(files[:4]) if files else ""), flush=True)
    if depth >= maxd: return
    shown = dirs if (len(dirs) <= 12) else dirs[:3]
    for d in shown: tree(d.path, depth+1, maxd)
    if len(dirs) > 12: print("  "*(depth+1) + f"... {len(dirs)} dirs, names: {[d.name for d in dirs][:80]}")
for r in sorted(os.listdir("/kaggle/input")):
    print("=====", r); tree("/kaggle/input/"+r, maxd=7)
# XD naming sample
import glob
xd = glob.glob("/kaggle/input/**/*label_*.mp4", recursive=True)
print("XD total", len(xd))
for split in ("train","test","Train","Test"):
    n=[os.path.relpath(p,"/kaggle/input") for p in xd if f"/{split}/" in p]
    if n:
        print(split, len(n)); 
        for p in n[::max(1,len(n)//60)][:70]: print("  ", p)
def get(u):
    try:
        return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent":"dataset-fetch"}), timeout=60).read().decode()
    except Exception as e: return "ERR "+str(e)
print("== zenodo bus"); t=get("https://zenodo.org/api/records/7044203")
try: print([(f["key"], f["size"], f["links"]["self"]) for f in json.loads(t)["files"]])
except Exception as e: print(t[:500])
print("== vscrowd"); t=get("https://huggingface.co/api/datasets/HopLeeTop/VSCrowd")
try: s=[x["rfilename"] for x in json.loads(t)["siblings"]]; print(len(s), s[:40], s[-10:])
except Exception as e: print(t[:500])
for repo in ["sayibet/fight-detection-surv-dataset", "hhuillcen/VioPeru", "sweetyy83/Lstn_fdst_dataset", "KAU-Smart-Crowd/HAJJv2_dataset"]:
    d="/tmp/"+repo.split("/")[1]
    p=subprocess.run(["git","clone","--depth","1",f"https://github.com/{repo}",d],capture_output=True,text=True,timeout=900)
    print("=====", repo, p.returncode, p.stderr[-300:])
    if p.returncode==0:
        tree(d, maxd=4)
        for f in glob.glob(d+"/*.md"): print(open(f, errors="ignore").read()[:2500])
print("EXPLORE DONE")
