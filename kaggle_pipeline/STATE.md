# Pipeline state (source of truth; read first after any restart)

Plan: `~/.claude-personal/plans/lazy-wiggling-frost-of-50e7c72e-9b93-41f1-85b3-e7b30d475ee7.md`
Kaggle CLI: `~/.local/kaggle-env/bin/kaggle` (user faizzahmedkhan). Push GPU kernels with `--accelerator NvidiaTeslaT4`.

## Progress
- [x] A setup, B (merged into D), C ingest (7,522 clips, all sources ok; FDST only 2 seqs)
- [x] D index v3 (tiled counting) -> out/index/   [x] E split.py -> out/manifest_final.csv (7,447 kept, probe AUC 0.59, leak check passed; label_overrides.csv 34 XD drops)
- [x] F prep 15 shards in kernel safespace-05-prep output
- [ ] G training: R1 done (out/r1); R2 rejected, R3 (v3 init) best; R4 rejected, R5 ~ R3; R6 (R3 seed 43) and R7 (freeze_block0) running   - [ ] H local verify  - [ ] I report

## GPU hours used (budget 25 h; `kaggle quota`)
2.91 h after R7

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
R8 (last run) pushed. Done already: R1-R7, local A/B v3 vs R3. When R8 finishes: compare.py r3 r4 r6 r8, pick
final by validation data only, copy to repo root, Phase H (A/B + pytest), Phase I report.
If R8 stays QUEUED > 2 h, finish without it.
