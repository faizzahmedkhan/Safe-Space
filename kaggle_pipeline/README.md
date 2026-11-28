# SafeSpace crowd pipeline (private Kaggle kernels)

`lib/` runs on Kaggle; `make_kernels.py` builds kernel folders and syncs the private code dataset.
Order: ingest -> index -> `split.py` (local) -> sync -> prep -> train.

    python3 make_kernels.py sync "msg"
    python3 make_kernels.py train R9 '{"init": "v3", "lr_layer3": 3e-05}'
    kaggle kernels push -p kernels/06-train-r9 --accelerator NvidiaTeslaT4

`compare.py r3 r8` compares downloaded runs; `ab_videos.py <run>` tests local videos.
State: `STATE.md`. Run log: `EXPERIMENTS.md`. Results: `../reports/Crowd model training results.md`.
Teammates reuse prepared data by adding the `safespace-05-prep` kernel output as a notebook input.
