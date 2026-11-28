"""Train and evaluate the crowd-aware SafeSpace model on the prepared shards.

Model stays inference_core.build_model() (r3d_18, 2 classes) so the .pth drops
straight into the app.  Outputs: model.pth, model.json (app sidecar),
metrics.json, metrics_table.md, scores.csv, FP/FN sheets.
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os
import random
import shutil
from collections import Counter, defaultdict

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import torchvision.models.video as video_models

from balance import sample_weights
from inference_core import build_model

IN = "/kaggle/input"
WORK = "/kaggle/working"
LOCAL = "/tmp/prep"
CUDA = torch.cuda.is_available()
NUM_WORKERS = 4
BINS = ["S", "M", "C", "D"]

DEFAULTS = dict(
    run_id="R1", seed=42, epochs=12, batch_size=16, lr_layer4=1e-4, lr_fc=1e-3, lr_layer3=0.0,
    weight_decay=1e-4, init="kinetics",   # or "v3"
    cell_boost={},        # e.g. {"normal/D": 2.0}
    source_cap={},        # e.g. {"SCVD": 0.35}: max share of sampled clips
    danger_share=0.5,     # sampled share of dangerous clips inside every density bin
    hflip=0.5, jitter=0.2, limit=None,
    freeze_block0=False,  # also freeze layer4[0]: only layer4[1] and fc train
    crop=0.0,             # >0: train-time random crop, side scale drawn from [crop, 1]
)


# ------------------------------------------------------------------ data
def load_index():
    path = glob.glob(IN + "/**/prep_index.csv", recursive=True)[0]
    rows = list(csv.DictReader(open(path)))
    os.makedirs(LOCAL, exist_ok=True)
    for name in sorted({r["shard"] for r in rows}):
        dst = os.path.join(LOCAL, name)
        if not os.path.exists(dst):
            shutil.copy(os.path.join(os.path.dirname(path), name), dst)
    return rows


class Clips(Dataset):
    def __init__(self, rows, train, cfg):
        self.rows, self.train, self.cfg = rows, train, cfg
        self.maps = {}

    def __len__(self):
        return len(self.rows)

    def frames(self, r):
        m = self.maps.get(r["shard"])
        if m is None:
            m = self.maps[r["shard"]] = np.load(os.path.join(LOCAL, r["shard"]), mmap_mode="r")
        return m[int(r["idx"])]

    def __getitem__(self, i):
        r = self.rows[i]
        a = self.frames(r)
        n = max(16, min(int(r["n_frames"]) - 1, len(a)))  # real frames, ignore padding
        label = 1 if r["label"] == "dangerous" else 0
        if self.train:
            s = random.randint(0, n - 16)
            x = torch.from_numpy(np.array(a[s:s + 16])).permute(3, 0, 1, 2).float() / 255.0
            if random.random() < self.cfg["hflip"]:
                x = x.flip(-1)
            if self.cfg.get("crop"):  # same crop for all 16 frames, resized back to 112
                side = int(round(112 * random.uniform(self.cfg["crop"], 1.0)))
                top, left = random.randint(0, 112 - side), random.randint(0, 112 - side)
                x = F.interpolate(x[..., top:top + side, left:left + side], size=(112, 112),
                                  mode="bilinear", align_corners=False)
            j = self.cfg["jitter"]
            if j:
                c, b = 1 + random.uniform(-j, j), random.uniform(-j, j) / 2
                x = ((x - 0.5) * c + 0.5 + b).clamp(0, 1)
            return x, label
        starts = [0, (n - 16) // 2, n - 16]
        x = torch.stack([torch.from_numpy(np.array(a[s:s + 16])).permute(3, 0, 1, 2) for s in starts])
        return x.float() / 255.0, label


# ------------------------------------------------------------------ eval
@torch.no_grad()
def score(model, rows, cfg, device, bs=24):
    """Clip score = max dangerous probability over 3 windows."""
    model.eval()
    loader = DataLoader(Clips(rows, False, cfg), batch_size=bs, num_workers=NUM_WORKERS)
    out = []
    for x, _ in loader:
        b = x.shape[0]
        with torch.autocast("cuda", enabled=CUDA):
            logits = model(x.flatten(0, 1).to(device))
        p = F.softmax(logits.float(), 1)[:, 1].view(b, 3)
        out += p.max(1).values.cpu().tolist()
    return np.array(out)


def metrics(rows, p, t):
    y = np.array([r["label"] == "dangerous" for r in rows])
    pred = p >= t
    out = {"n": int(len(y)), "threshold": float(t)}
    if not len(y):
        return out
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    fn, tn = int((~pred & y).sum()), int((~pred & ~y).sum())

    def f1(a, b, c):
        return 2 * a / (2 * a + b + c) if (2 * a + b + c) else 0.0

    out.update(tp=tp, fp=fp, fn=fn, tn=tn, accuracy=(tp + tn) / len(y),
               recall=tp / (tp + fn) if tp + fn else None,
               fpr=fp / (fp + tn) if fp + tn else None,
               macro_f1=(f1(tp, fp, fn) + f1(tn, fn, fp)) / 2)
    if y.any() and (~y).any():
        order = np.argsort(p, kind="stable")
        ranks = np.empty(len(p))
        sp = p[order]
        i = 0
        while i < len(p):
            j = i
            while j + 1 < len(p) and sp[j + 1] == sp[i]:
                j += 1
            ranks[order[i:j + 1]] = (i + j) / 2 + 1
            i = j + 1
        npos, nneg = y.sum(), (~y).sum()
        out["auc"] = float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))
    return out


def per_bin(rows, p, t):
    out = {}
    for b in BINS + ["C+"]:
        m = np.array([r["density_bin"] in (("C", "D") if b == "C+" else (b,)) for r in rows])
        if m.any():
            out[b] = metrics([r for r, k in zip(rows, m) if k], p[m], t)
    return out


def val_score(rows, p, t=0.5):
    bins = per_bin(rows, p, t)
    fprs = [bins[b]["fpr"] for b in ("C", "D") if b in bins and bins[b].get("fpr") is not None
            and bins[b]["fp"] + bins[b]["tn"] >= 20]
    return metrics(rows, p, t)["macro_f1"] - 0.5 * (max(fprs) if fprs else 0.0)


def choose_threshold(rows, p):
    """Lowest threshold keeping Normal FPR <= 10% in every bin; else best macro-F1."""
    grid = np.round(np.arange(0.30, 0.96, 0.01), 2)
    for t in grid:
        bins = per_bin(rows, p, t)
        if all(v["fpr"] <= 0.10 for v in bins.values() if v.get("fpr") is not None and v["fp"] + v["tn"] >= 20):
            if metrics(rows, p, t)["recall"] >= 0.70:
                return float(t), "fpr<=10% in every bin"
            break
    best = max(grid, key=lambda t: metrics(rows, p, t)["macro_f1"])
    return float(best), "max val macro-F1 (FPR target not reachable at recall >= 70%)"


def sheet(ds, items, path, cols=6):
    tiles = []
    for r, s in items:
        a = ds.frames(r)
        img = np.concatenate([cv2.resize(np.array(a[k])[:, :, ::-1], (150, 150)) for k in (4, 20, 36)], 1)
        img = cv2.copyMakeBorder(img, 18, 2, 2, 2, cv2.BORDER_CONSTANT, value=(30, 30, 30))
        cv2.putText(img, f"{r['clip_id']} {r['density_bin']} p={s:.2f}", (4, 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        tiles.append(img)
    if not tiles:
        return
    cols = 3
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(path, np.concatenate([np.concatenate(tiles[i:i + cols], 1) for i in range(0, len(tiles), cols)], 0))


# ------------------------------------------------------------------ train
def main(**overrides):
    cfg = {**DEFAULTS, **overrides}
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if CUDA else "cpu")
    rows = load_index()
    if cfg["limit"]:
        rows = rows[:: max(1, len(rows) // cfg["limit"])]
    split = defaultdict(list)
    for r in rows:
        split[r["split"]].append(r)
    train_rows, val_rows = split["train"], split["val"]
    print({k: len(v) for k, v in split.items()}, flush=True)

    v3_path = glob.glob(IN + "/**/safespace_bullying_model_v3_weaponized.pth", recursive=True)[0]
    v3_state = torch.load(v3_path, map_location="cpu", weights_only=True)
    model = build_model()
    if cfg["init"] == "v3":
        model.load_state_dict(v3_state)
    else:
        kin = video_models.r3d_18(weights=video_models.R3D_18_Weights.DEFAULT).state_dict()
        model.load_state_dict({k: v for k, v in kin.items() if not k.startswith("fc.")}, strict=False)
    model.to(device)
    for p in model.parameters():
        p.requires_grad = False
    l4 = model.layer4[1] if cfg["freeze_block0"] else model.layer4
    groups = [(l4, cfg["lr_layer4"]), (model.fc, cfg["lr_fc"]), (model.layer3, cfg["lr_layer3"])]
    groups = [(m, lr) for m, lr in groups if lr > 0]
    for m, _ in groups:
        for p in m.parameters():
            p.requires_grad = True
    opt = torch.optim.AdamW([{"params": m.parameters(), "lr": lr} for m, lr in groups],
                            weight_decay=cfg["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=CUDA)
    w = sample_weights(train_rows, cfg)
    sampler = WeightedRandomSampler(torch.tensor(w), len(train_rows), replacement=True,
                                    generator=torch.Generator().manual_seed(cfg["seed"]))
    loader = DataLoader(Clips(train_rows, True, cfg), batch_size=cfg["batch_size"], sampler=sampler,
                        num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)
    share = Counter()
    for r, wi in zip(train_rows, w):
        share[(r["label"], r["density_bin"])] += wi
    print("sampled share per cell:", {f"{k[0]}/{k[1]}": round(float(v), 3) for k, v in sorted(share.items())})

    best, best_state, best_epoch, history = -1e9, None, -1, []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        for m in [model.stem, model.layer1, model.layer2, model.layer3, model.layer4]:
            if not any(p.requires_grad for p in m.parameters()):
                m.eval()
        if cfg["freeze_block0"]:
            model.layer4[0].eval()  # keep its batch-norm statistics fixed too
        loss_sum = correct = total = 0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device)
            opt.zero_grad()
            with torch.autocast("cuda", enabled=CUDA):
                out = model(x)
                loss = F.cross_entropy(out, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            total += len(y)
        sch.step()
        pv = score(model, val_rows, cfg, device)
        m = metrics(val_rows, pv, 0.5)
        vs = val_score(val_rows, pv)
        rec = dict(epoch=epoch, loss=loss_sum / total, train_acc=correct / total, val_score=vs,
                   val_macro_f1=m["macro_f1"], val_recall=m["recall"], val_fpr=m["fpr"],
                   val_fpr_bins={b: v.get("fpr") for b, v in per_bin(val_rows, pv, 0.5).items()})
        history.append(rec)
        print(json.dumps(rec), flush=True)
        if vs > best:
            best, best_epoch = vs, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, os.path.join(WORK, "model.pth"))

    # ---------------- evaluation: new model and v3 baseline on the same clips
    model.load_state_dict(best_state)
    pv = score(model, val_rows, cfg, device)
    thr, how = choose_threshold(val_rows, pv)
    base = build_model()
    base.load_state_dict(v3_state)
    base.to(device)
    sets = {"val": val_rows, "test": split["test"], "test_unseen_source": split["test_unseen_source"],
            "test_scvd_only": [r for r in split["test"] if r["source_dataset"] == "SCVD"]}
    result = {"config": cfg, "best_epoch": best_epoch, "best_val_score": best, "threshold": thr,
              "threshold_rule": how, "history": history, "sets": {}}
    scores = []
    for name, rs in sets.items():
        if not rs:
            continue
        entry = {}
        for tag, mdl, thrs in (("new", model, {"chosen": thr, "app_0.67": 0.67, "spike_0.90": 0.90}),
                               ("v3", base, {"app_0.67": 0.67, "0.50": 0.50, "spike_0.90": 0.90})):
            p = score(mdl, rs, cfg, device)
            entry[tag] = {k: {"overall": metrics(rs, p, t), "bins": per_bin(rs, p, t)} for k, t in thrs.items()}
            entry[tag]["sources"] = {s: metrics([r for r in rs if r["source_dataset"] == s],
                                                p[np.array([r["source_dataset"] == s for r in rs])],
                                                thr if tag == "new" else 0.67)
                                     for s in sorted({r["source_dataset"] for r in rs})}
            # v3 at its own best val threshold, for a fair comparison
            if tag == "v3":
                if name == "val":
                    base_thr = choose_threshold(rs, p)[0]
                    result["v3_val_threshold"] = base_thr
                entry[tag]["own_threshold"] = {"overall": metrics(rs, p, result["v3_val_threshold"]),
                                               "bins": per_bin(rs, p, result["v3_val_threshold"])}
            scores += [dict(set=name, model=tag, clip_id=r["clip_id"], label=r["label"], bin=r["density_bin"],
                            source=r["source_dataset"], p=round(float(v), 4)) for r, v in zip(rs, p)]
            if tag == "new" and name in ("val", "test", "test_unseen_source"):
                ds = Clips(rs, False, cfg)
                fps = sorted([(r, v) for r, v in zip(rs, p) if r["label"] == "normal" and v >= thr], key=lambda z: -z[1])
                fns = sorted([(r, v) for r, v in zip(rs, p) if r["label"] == "dangerous" and v < thr], key=lambda z: z[1])
                sheet(ds, fps[:30], os.path.join(WORK, f"sheet_fp_{name}.jpg"))
                sheet(ds, fns[:30], os.path.join(WORK, f"sheet_fn_{name}.jpg"))
        result["sets"][name] = entry

    with open(os.path.join(WORK, "scores.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(scores[0].keys()))
        wr.writeheader()
        wr.writerows(scores)
    with open(os.path.join(WORK, "metrics.json"), "w") as f:
        json.dump(result, f, indent=2, default=float)
    sidecar = {"alert_threshold": thr, "spike_threshold": round(min(0.97, max(0.90, thr + 0.15)), 2)}
    with open(os.path.join(WORK, "model.json"), "w") as f:
        json.dump(sidecar, f, indent=2)

    def fmt(v):
        return "-" if v is None else f"{v:.3f}"

    lines = [f"# {cfg['run_id']}  best epoch {best_epoch}  threshold {thr} ({how})", "",
             "| set | model | thr | n | macro-F1 | recall | FPR | FPR S/M/C/D/C+ | recall S/M/C/D/C+ |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, e in result["sets"].items():
        for tag, key in (("new", "chosen"), ("v3", "own_threshold"), ("v3", "app_0.67")):
            o, bins = e[tag][key]["overall"], e[tag][key]["bins"]
            lines.append(f"| {name} | {tag} | {o['threshold']:.2f} | {o['n']} | {fmt(o.get('macro_f1'))} | "
                         f"{fmt(o.get('recall'))} | {fmt(o.get('fpr'))} | "
                         f"{' / '.join(fmt(bins.get(b, {}).get('fpr')) for b in BINS + ['C+'])} | "
                         f"{' / '.join(fmt(bins.get(b, {}).get('recall')) for b in BINS + ['C+'])} |")
    table = "\n".join(lines)
    open(os.path.join(WORK, "metrics_table.md"), "w").write(table)
    print(table)
    print("TRAIN DONE")
