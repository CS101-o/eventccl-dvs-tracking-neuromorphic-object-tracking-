# Results

One run, 4 December 2026, results in [`Benchmark_Results_v2/`](Benchmark_Results_v2/) (tables and
figures in [`summary/`](Benchmark_Results_v2/summary/)).

## Setup

- **Data:** 49 sequences of the INI DVS tracking dataset; 29,599 frames, of which 29,182 have a
  ground-truth box and are scored. The 417 frames without one are still fed to the trackers.
  165,902,663 events are fed to each tracker.
- **Ground truth:** the dataset's own HDF5 boxes for every frame, in the event frame. The boxes match
  the raw events flipped vertically (y' = 179 − y). Tested on 8,997 frames by how much more event
  density falls inside each box under each candidate transform: flip_y scores highest pooled over
  all frames and is significantly best in 26 sequences; the rest are inconclusive (events fill most
  of the frame).
- **Protocol:** OTB one-pass evaluation. Each tracker starts at the first scored frame's
  ground-truth centre and is fed events in consecutive 33 ms frame windows. Success counts
  IoU > threshold.
- **CSNN:** 5 folds split by sequence (seeded), each with its own validation fold for choosing the
  epoch. Every sequence is tracked with the fold model that never trained on it.

## Overall

Means over the 49 per-sequence results. Full table: `summary/overall.csv` / `overall.tex`.

| tracker | mean CLE ± SD (px) | median of seq. CLE | P@20 % | P@50 % | AUC | mean IoU % | SNN override % |
|---|---|---|---|---|---|---|---|
| A_CCL | 55.4 ± 18.8 | 51.4 | 17.3 | 53.3 | 11.8 | 10.5 | – |
| A2_Attn | 58.9 ± 20.1 | 58.0 | 16.0 | 48.9 | 11.4 | 10.1 | – |
| B_MVP6 | 55.9 ± 19.8 | 53.5 | 16.6 | 51.4 | 12.0 | 10.7 | – |
| C_SNN_Fixed | 56.3 ± 19.2 | 50.9 | 16.5 | 51.8 | 12.4 | 11.5 | 11.6 |
| D_SNN_Scale | 56.3 ± 19.2 | 50.9 | 16.5 | 51.8 | 11.3 | 10.0 | 11.6 |
| E_SNN_Kalman | 56.3 ± 19.2 | 50.9 | 16.5 | 51.8 | 11.3 | 10.0 | 11.6 |
| F_Pure_Pool | 55.5 ± 21.0 | 52.9 | 19.2 | 53.0 | 12.2 | 10.9 | – |
| F2_SNN_Pool | 62.8 ± 25.1 | 59.2 | 16.8 | 47.5 | 10.8 | 9.7 | 15.0 |
| **G_ShapeAware** | **50.3 ± 15.0** | 52.1 | **21.1** | **55.8** | **14.4** | **13.3** | 3.9 |
| *stay at start (no tracking)* | *32.3* | *26.9* | | | | | |
| *frame centre (no tracking)* | *29.4* | *29.6* | | | | | |

- **C, D and E give the same positions.** E returns the Kalman prediction only when a frame has
  ≤ 50 events, which almost never happens. D differs from C only in box size, hence the different
  AUC and IoU.
- **Not tracking scores better than every tracker on average.** A beats "stay at start" in only
  10 of 49 sequences and G in 12. Where the object dominates the events, the trackers do track
  (CLE in px):

  | sequence | stay at start | A | G |
  |---|---|---|---|
  | PROST/board | 96 | 32 | 24 |
  | PROST/lemming | 77 | 33 | 26 |
  | Cehovin/hand | 62 | 32 | 37 |
  | Cehovin/dinosaur | 58 | 42 | 32 |

  On cluttered sequences, nearest-cluster tracking jumps to background activity (BoBot/Vid_A_ball:
  stay 41, A 95, G 66).
- **Pooled over all 29,182 frames** (`summary/pooled_precision.png`): P@20 A 16.7 %, G 20.3 %;
  P@50 A 53.7 %, G 57.3 %; median frame CLE A 46.2 px, G 43.8 px.
- The dissertation reported A 62.7 px and G 61.0 px. Those numbers are not comparable: they used
  mirrored labels, hand-labelled clips, two mispaired sequences and scoring
  errors that are corrected here.

Figures: `summary/ecdf_cle.png`, `summary/box_cle.png`, `summary/box_p50.png`,
`summary/pooled_precision.png`, and a precision/success plot per sequence
(`Benchmark_Results_v2/<sequence>.png`). Per-sequence numbers: `summary/per_sequence.csv` and
`Benchmark_Results_v2/<sequence>_meta.json`.

## Paired tests

Per-sequence mean CLE, Wilcoxon signed-rank, Holm-corrected within each reference. W/T/L =
sequences better / within 1 px / worse than the reference. `summary/paired_tests.csv` / `.tex`.

| tracker | vs A_CCL: median diff (px) | p Holm | W/T/L | vs G: median diff (px) | p Holm | W/T/L |
|---|---|---|---|---|---|---|
| A_CCL | – | – | – | +4.13 | 0.088 | 16/3/30 |
| A2_Attn | +2.50 | **0.026** | 11/9/29 | +5.43 | **0.001** | 12/1/36 |
| B_MVP6 | −1.00 | 1.00 | 24/2/23 | +2.78 | 0.088 | 16/6/27 |
| C_SNN_Fixed | 0.00 | 1.00 | 10/26/13 | +5.72 | 0.058 | 15/3/31 |
| D_SNN_Scale | 0.00 | 1.00 | 10/26/13 | +5.72 | 0.058 | 15/3/31 |
| E_SNN_Kalman | 0.00 | 1.00 | 10/26/13 | +5.73 | 0.058 | 15/3/31 |
| F_Pure_Pool | +0.25 | 1.00 | 18/11/20 | +3.87 | 0.088 | 18/3/28 |
| F2_SNN_Pool | +3.32 | **0.031** | 11/10/28 | +9.05 | **<0.001** | 12/2/35 |
| G_ShapeAware | −4.13 | 0.238 (raw 0.040) | 30/3/16 | – | – | – |

Only A2 and F2 differ significantly from A, and both are worse. G is significantly better than A2
and F2 only.

## CSNN velocity accuracy

29,182 crops cut in the flipped event frame from the box labels, one per scored frame. The target
for a crop is the backward velocity label[i] − label[i−1], so it needs a labelled previous frame.
75 crops have none: the first labelled frame of each of the 49 sequences, and 26 frames that come
right after a frame with no box. That leaves n = 29,107. Each fold's model is scored on its
own held-out test fold (`models/velocity_eval.json`, scatter plot `models/velocity_eval.png`).

| | n | MAE x (px/frame) | predict-0 MAE x | MAE y | predict-0 MAE y | R² x | R² y | slope x | slope y | direction acc. (abs(v) ≥ 2 px) | preds near 0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all folds | 29,107 | 0.911 | 0.888 | 0.681 | 0.650 | 0.03 | −0.04 | 0.06 | 0.00 | 55.9 % | 83.6 % |

Per fold, R² ranges from −0.06 to 0.10, and folds 0 and 4 predict ≈ 0 for every frame. **On unseen
sequences the CSNN is no better than always predicting zero.** When it overrides EventCCL (11.6 %
of frames in C, 15.0 % in F2, 3.9 % in G's engines) it moves the estimate by an almost-zero
velocity, which in practice holds the previous position. Box-centre velocities are small (mean
absolute value about 0.9 px/frame in x and 0.65 px/frame in y), so there is little signal to learn.

## Throughput

Measured in the benchmark itself: one process, one torch thread, nothing else running. Timing
covers each tracker's whole `process_events` call (clustering, CSNN inference, box estimation, and
for G the multi-object tracking).

| tracker | events/s, pooled | median over sequences | slowest sequence | total time (s) |
|---|---|---|---|---|
| A_CCL | 3.95 M | 4.01 M | 1.32 M | 42 |
| A2_Attn | 4.15 M | 4.09 M | 1.37 M | 40 |
| B_MVP6 | 4.29 M | 4.31 M | 1.63 M | 39 |
| C_SNN_Fixed | 1.68 M | 1.77 M | 0.24 M | 99 |
| D_SNN_Scale | 1.62 M | 1.70 M | 0.22 M | 102 |
| E_SNN_Kalman | 1.62 M | 1.69 M | 0.23 M | 103 |
| F_Pure_Pool | 4.96 M | 4.84 M | 1.89 M | 33 |
| F2_SNN_Pool | 1.65 M | 1.73 M | 0.23 M | 100 |
| G_ShapeAware | 0.32 M | 0.30 M | 0.09 M | 521 |

G creates a median of 183 tracks per sequence (up to 1,541), each running its own Tracker E, which
is why it is the slowest. These numbers use the compiled EventCCL kernel; the original Python loop
clusters about 0.11 M events/s per pass.

Machine: MacBook Pro 13-inch (2022), Apple M2, 16 GB RAM. Python 3.9.6, numpy 1.26.3, numba
0.60.0, torch 2.8.0 (CPU), snntorch 0.9.4, scipy 1.13.1, h5py 3.14.0, OpenCV 4.11.0.

## Limitations

- One benchmark run; timings were not repeated, and macOS chooses performance or efficiency cores.
- The ground truth is the dataset's own boxes, used as published and not corrected by hand. They
  were compared with 830 hand-placed corrections from an earlier labelling pass (21 sequences): the
  median distance over the 21 sequences is 11.6 px, and in five sequences the corrections follow a
  different object, 48–128 px away (`verify_alignment.py`, `CSVs_fixed/alignment_report.json`).
- The orientation test is inconclusive on 21 sequences where events fill most of the frame; flip_y
  is used for all of them. Two sequences (Babenko/girl, Kwon_VTD/singer2) lean slightly towards a
  horizontal flip on the score; inspected visually, the box sits on the object only under flip_y.
