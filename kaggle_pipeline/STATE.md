# Pipeline state (source of truth; read first after any restart)

Plan: `~/.claude-personal/plans/lazy-wiggling-frost-of-50e7c72e-9b93-41f1-85b3-e7b30d475ee7.md`
Kaggle CLI: `~/.local/kaggle-env/bin/kaggle` (user faizzahmedkhan). Push GPU kernels with `--accelerator NvidiaTeslaT4`.

## Progress
- [x] A1 permission rules added
- [x] A2 branch `feature/crowd-dataset`, folders
- [x] A3 private dataset `faizzahmedkhan/safespace-code` v1 (code + v3 weights)
- [x] A4 `00-check` OK (T4x2, internet, model loads); `00-explore` mapped layouts
- [x] C smoke ingest OK for scvd/rwf/ubi/xd/crowd
- [ ] C full ingest running: scvd, rwf, ubi, vscrowd, web pushed; xd + crowd queued by background wait (5 CPU session limit)
- [ ] D index (+ SCVD shortcut probe)  - [ ] E split (local `split.py`)  - [ ] F prep  - [ ] G train  - [ ] H local  - [ ] I report

## GPU hours used (budget 25 h; `kaggle quota`)
0.00 h (check kernel ran seconds)

## Deviations from plan
- SCVD: ingest `SCVD_converted` only (sec_split = 1 s chunks of the same videos).
- Stage B audit merged into D (counts come from index; baseline v3 scored inside training eval) to save GPU.
- ShanghaiTech mirror is the weakly-supervised re-split: only all-zero-label videos used.
- XD: only YouTube (`v=`) files; dangerous = test split B1/B4 inside official frame annotations.
- HAJJv2 repo has no videos: skipped.
- Per-clip prep done in a separate CPU kernel as planned; audit/sheets run locally from thumbnails.

## How to run
- `python3 make_kernels.py sync "msg"` (code dataset), `python3 make_kernels.py ingest [--limit N] g...`
- `./wait.sh <kernel-slugs>` (run in background), `python3 klog.py <stage-slug without safespace->`

## Open issues
-

## Next action
When ingest finishes: check each report (klog.py), then write/push `03-index` (GPU, `--accelerator NvidiaTeslaT4`).
