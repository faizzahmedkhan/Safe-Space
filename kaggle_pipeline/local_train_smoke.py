"""CPU smoke test of train_crowd on a tiny synthetic prep dataset."""
import csv, os, random, shutil, sys, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "lib"), os.path.dirname(HERE)]
import torch
import train_crowd as t

if __name__ == "__main__":
    tmp = tempfile.mkdtemp()
    t.IN, t.WORK, t.LOCAL, t.NUM_WORKERS = tmp + "/in", tmp + "/out", tmp + "/local", 0
    os.makedirs(t.IN); os.makedirs(t.WORK)
    shutil.copy(os.path.join(HERE, "..", "safespace_bullying_model_v3_weaponized.pth"), t.IN)
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 255, (24, 47, 112, 112, 3), dtype=np.uint8)
    np.save(t.IN + "/prep_000.npy", arr)
    rows = []
    for i in range(24):
        split = ["train"] * 3 + ["val", "test", "test_unseen_source"]
        rows.append(dict(clip_id=f"c{i}", label=["normal", "dangerous"][(i // 6) % 2], density_bin="SMCD"[i % 4],
                         scene_id=f"s{i}", source_dataset="SCVD", split=split[i % 6], shard="prep_000.npy",
                         idx=i, n_frames=48 if i % 5 else 17))
    with open(t.IN + "/prep_index.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    t.main(run_id="smoke", epochs=1, batch_size=4, init="v3", crop=0.7, freeze_block0=True)
    print(sorted(os.listdir(t.WORK)))
    m, info = __import__("inference_core").load_model(t.WORK + "/model.pth")
    print("loads in app:", info["thresholds"]["alert_threshold"], info["thresholds"]["spike_threshold"])
