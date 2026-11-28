import os, sys, glob, shutil, subprocess, urllib.request
print(subprocess.run("nvidia-smi", shell=True, capture_output=True, text=True).stdout)
import torch, cv2
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.version.cuda)
if torch.cuda.is_available():
    x = torch.randn(1, 3, 16, 112, 112).cuda()
    import torchvision
    m = torchvision.models.video.r3d_18().cuda()
    print("forward ok", m(x).shape, torch.cuda.get_device_name(0), torch.cuda.device_count())
for p in ["/kaggle/working", "/kaggle/tmp", "/tmp"]:
    if os.path.exists(p):
        u = shutil.disk_usage(p); print(p, "free GB", u.free / 1e9)
for u in ["https://huggingface.co/datasets/HopLeeTop/VSCrowd", "https://zenodo.org/record/7044203", "https://github.com/sayibet/fight-detection-surv-dataset"]:
    try:
        print(u, urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "dataset-fetch"}), timeout=30).status)
    except Exception as e:
        print(u, "ERR", e)
hits = glob.glob("/kaggle/input/**/frame_prep.py", recursive=True)
print("code dir", hits)
sys.path.insert(0, os.path.dirname(hits[0]))
import frame_prep, inference_core
m, info = inference_core.load_model(os.path.join(os.path.dirname(hits[0]), "safespace_bullying_model_v3_weaponized.pth"))
print("model", info["version"])
for root, dirs, files in os.walk("/kaggle/input"):
    if root.count("/") <= 7:
        print(root, "dirs", len(dirs), "files", len(files))
print("CHECK DONE")
