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
| R2 | R1 + train-time random crop (side 0.7-1.0), against overfit | | |
| R3 | R1 + init from v3 weights | | |

R1 sheet review: some RWF "NonFight" false positives look physical (source label noise). Labels were NOT edited,
because relabelling only the clips a model gets wrong would bias val/test in its favour. R2 and R3 run in
parallel, each one change from R1.
