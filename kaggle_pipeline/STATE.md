# Pipeline state (source of truth; read first after any restart)

Plan: `~/.claude-personal/plans/lazy-wiggling-frost-of-50e7c72e-9b93-41f1-85b3-e7b30d475ee7.md`
Kaggle CLI: `~/.local/kaggle-env/bin/kaggle` (user faizzahmedkhan). Push GPU kernels with `--accelerator NvidiaTeslaT4`.

## Progress
- [x] A1 permission rules added
- [x] A2 branch `feature/crowd-dataset`, folders
- [x] A3 private dataset `faizzahmedkhan/safespace-code` v1 (code + v3 weights)
- [ ] A4 kernel `safespace-00-check` (pushed v1) / `safespace-00-explore` (pushed v1, CPU)
- [ ] B audit  - [ ] C ingest  - [ ] D index  - [ ] E split  - [ ] F prep  - [ ] G train  - [ ] H local  - [ ] I report

## GPU hours used (budget 25 h; `kaggle quota`)
0.00 h

## Deviations from plan
- SCVD: ingest `SCVD_converted` only (sec_split clips are 1 s chunks of the same videos; too short and duplicates).

## Open issues
-

## Next action
Wait for 00-check and 00-explore; then write `lib/sources.py` from the explored layouts.
