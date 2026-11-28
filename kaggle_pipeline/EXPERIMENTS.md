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
