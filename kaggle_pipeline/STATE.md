# Pipeline state: DONE (29 Nov 2026)

Plan: `~/.claude-personal/plans/lazy-wiggling-frost-of-50e7c72e-9b93-41f1-85b3-e7b30d475ee7.md`
- Phases A-I complete (audit stage B merged into D). 8/8 training runs used.
- Final model: R8 -> repo root `safespace_crowd_r3d_20261128.pth` + `.json` (alert 0.60, spike 0.90). App unchanged.
- Report: `reports/Crowd model training results.md`
- GPU used: 3.22 h of 25 h budget.
- Not met: D-bin FPR .113 (<=.10), recall .840 (>=.85), F1 .847 (>=.85), unseen .697 (>=.70).
- Open problem: new model misses 2 of 3 staged indoor fights (v3 catches 3). Do not switch the app yet.

## What to do next
1. Record own fights + normal close-range clips (hold out some people/rooms), add to training, 2 seeds.
2. Request dense violent footage (NTU CCTV-Fights, MSV-PG).
3. Per-camera threshold tuning afterwards.
