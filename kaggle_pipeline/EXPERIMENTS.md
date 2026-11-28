# Experiment log

## Data build (before any training)
- People counting v1 (YOLO11s full frame, 640 px) undercounted: station scenes with 50-260 annotated
  heads scored 2-18. v2 (max of full frame and 4 upscaled quadrants, 960 px) gives CroHD median 82.
- Too few violent clips above 40 people (17) to balance bin D alone -> C and D balanced together.
- Duplicates: 41 exact copies dropped; near-duplicates across sources grouped (e.g. 71 RWF~SCF pairs).
- Manual review: 34 XD "violent" clips showing no violence (prayer, marches, police standing) dropped.
- Finding: in SCVD, Normal clips have MORE detected people (mean 5.6) than violent ones (3.0). The
  "violent = crowded" explanation is not supported by counts in SCVD itself.

## Training runs
| run | change | val score | notes |
|---|---|---|---|
| R1 | baseline recipe (Kinetics init, layer4+fc, 12 ep) | 0.602 (ep 9) | test F1 0.805, recall 0.783, FPR S/M/C/D .18/.22/.08/.16; v3 on same test at its best thr: F1 0.641, FPR .43/.47/.46/.63. Unseen acc below 0.70 target (Bus 0.61, ViolentFlows 0.73). Train acc 0.95 vs val F1 0.77 = overfit |
| R2 | R1 + train-time random crop (side 0.7-1.0), against overfit | 0.641 (ep 5) | test F1 0.777, FPR .276, unseen acc 0.61: worse than R1 on val F1, test, unseen. Rejected |
| R3 | R1 + init from v3 weights | 0.603 (ep 9) | val F1 0.802, test F1 0.839, recall 0.863, FPR C .099 / D .129 / C+ .11, SCVD-test F1 0.864, unseen acc 0.666. Best so far; new base |
| R4 | R3 + normal/C(+D) sampling weight x2 (crowd false alarms) | select .726 (ep 2) | val F1 .777 (R3 .802), test F1 .805, unseen .622. Select score +.008 comes only from val C+ FPR; worse elsewhere. Rejected |
| R5 | R3 + lower learning rates (layer4 3e-5, fc 3e-4), against overfit | select .702 | val F1 .797, test F1 .830, SCVD-test .909, unseen .676. About equal to R3 |
| R6 | R3 with seed 43 (how much is run-to-run noise?) | | |
| R7 | R3 + freeze layer4[0] (fc + last block only), against overfit | | |

R1 sheet review: some RWF "NonFight" false positives look physical (source label noise). Labels were NOT edited,
because relabelling only the clips a model gets wrong would bias val/test in its favour. R2 and R3 run in
parallel, each one change from R1.

Cross-run choice: the per-epoch val score uses the D bin alone (49 normal val clips) and is noisy, so it ranked
R2 first although R2 is worse on val macro-F1. Runs are therefore compared on val macro-F1 at the chosen
threshold minus 0.5 x C+ FPR (C and D merged, as in sampling): R1 .703, R2 .684, R3 .718. Defined after R3,
uses validation data only (test numbers had already been seen). Per-epoch selection inside a run is unchanged.
