# Event-camera (DVS) object tracking: a corrected benchmark

This repository benchmarks nine single-object trackers on event-camera (DVS) data. The trackers
are built on event-based connected-component labelling (EventCCL), a foveal convolutional spiking
neural network (CSNN) and a shape-aware multi-object tracker. It is a corrected version of the
code from my dissertation: the evaluation pipeline was rebuilt and re-run on 49 sequences of the
INI DVS tracking dataset (240×180 sensor, 30 fps boxes).

![Tracker overlays on PROST/board, first 10 s](visuals/videos/overlay_PROST_board_first10s.gif)

*PROST/board: ground truth (green) and every tracker on the same events. 3×4 grid: ground truth,
A, A2, B, C, D, E, F, F2, G and two no-tracking baselines. More previews are in
[`visuals/videos/`](visuals/videos/).*

## Headline

Over 49 sequences and 29,182 scored frames, **no tracker is reliably better than the plain
EventCCL baseline (A)**. G (shape-aware MOT) has the lowest mean centre-location error (CLE,
50.3 px vs 55.4 px for A), but G vs A is not significant after Holm correction (p = 0.24;
better on 30 sequences, tied on 3, worse on 16). On average every tracker does worse than not
tracking at all: a box that stays at its start position scores 32.3 px. The trackers do track when
the object dominates the events (e.g. PROST/board: A 32 px, G 24 px, stay-at-start 96 px) and
fail on cluttered scenes. On held-out sequences the CSNN predicts velocity no better than always
predicting zero (R² ≈ 0).

| tracker | mean CLE ± SD (px) | P@20 % | P@50 % | AUC | mean IoU % |
|---|---|---|---|---|---|
| A — EventCCL | 55.4 ± 18.8 | 17.3 | 53.3 | 11.8 | 10.5 |
| A2 — EventCCL + foveal bias | 58.9 ± 20.2 | 16.0 | 48.9 | 11.4 | 10.1 |
| B — MVP6 | 55.9 ± 19.8 | 16.6 | 51.4 | 12.0 | 10.7 |
| C — CSNN, fixed box | 56.3 ± 19.2 | 16.5 | 51.8 | 12.4 | 11.5 |
| D — CSNN, scaled box | 56.3 ± 19.2 | 16.5 | 51.8 | 11.3 | 10.0 |
| E — CSNN + Kalman | 56.3 ± 19.2 | 16.5 | 51.8 | 11.3 | 10.0 |
| F — pooled EventCCL | 55.5 ± 21.0 | 19.2 | 53.0 | 12.2 | 10.9 |
| F2 — pooled CSNN | 62.8 ± 25.1 | 16.8 | 47.5 | 10.8 | 9.7 |
| **G — shape-aware MOT** | **50.3 ± 15.0** | **21.1** | **55.8** | **14.5** | **13.3** |
| *stay at start (no tracking)* | *32.3* | | | | |
| *frame centre (no tracking)* | *29.4* | | | | |

Means over the 49 per-sequence results; success counts IoU > threshold (OTB one-pass
evaluation, trackers start at the first scored ground-truth centre). Full tables, paired tests,
CSNN accuracy and throughput are in [RESULTS.md](RESULTS.md).

## Figures

| | |
|---|---|
| ![Mean error by sequence](visuals/overview/heatmap_mean_cle_by_movement.png) | ![Per-sequence mean error](visuals/overview/boxplot_mean_cle_with_baselines.png) |
| Mean error per sequence × tracker, sorted by how far the target moves | Per-sequence mean error per tracker, with the no-tracking baselines |
| ![Error over time, Godec/mountain-bike](visuals/error_over_time/error_Godec_mountain-bike.png) | ![Stills, Cehovin/hand](visuals/stills/stills_Cehovin_hand.png) |
| Per-frame error on Godec/mountain-bike | Still frames on Cehovin/hand, every tracker's box |

More in [`visuals/`](visuals/) (see its [README](visuals/README.md)) and
[`Benchmark_Results_v2/summary/`](Benchmark_Results_v2/summary/).

## Repository layout

| path | contents |
|---|---|
| `config.py` | every setting (paths, sensor size, Δt, folds, start mode); each path can be overridden by an environment variable |
| `data_utils.py` | HDF5 / label loading, the event transform, frame slicing |
| `eventCCL.py` | event-based connected-component labelling (numba kernel; `DVS_NO_NUMBA=1` uses the pure Python loop) |
| `Trackers.py` | trackers A–F2 |
| `Tracker_G_ShapeAwareMOT.py` | tracker G |
| `FovealCSNN.py`, `SCNNDataset.py` | the CSNN (snnTorch) and its crop dataset |
| `make_crops.py`, `training.py`, `eval_velocity.py` | CSNN crops, 5-fold training, held-out velocity evaluation |
| `Automated_Evaluator.py` | runs all trackers on all sequences |
| `aggregate_results.py` | tables, paired tests and figures |
| `make_visuals.py`, `viz_style.py` | overlay videos, stills, error-over-time and overview figures |
| `extract_subset.py` | optional: shrink the 1.6 GB HDF5 to the labelled spans |
| `test_frame_slices.py` | frame-slicing edge cases (asserts) |
| `CSVs_fixed/` | ground-truth labels used by the benchmark (see below) |
| `Benchmark_Results_v2/` | per-sequence metrics (`*_meta.json`), precision/success plots, and `summary/` |
| `models/` | CSNN fold split and held-out velocity evaluation (weights not included) |
| `visuals/` | figures and GIF previews |

## Running it

Requires Python 3.9+ and the INI DVS tracking dataset file
`INI_TrackingDataset_30fps_20160610.hdf5` (not included) in the repository folder, or pointed to
by `DVS_HDF5`.

```bash
pip install -r requirements.txt

# optional: one small .h5 per sequence, covering only the labelled spans
python extract_subset.py --split subset_dir
export DVS_HDF5=subset_dir

python test_frame_slices.py            # frame-slicing checks
python make_crops.py                   # CSNN crops in the tracker frame -> snnData_fixed/
python training.py --all               # 5-fold, sequence-level CSNN training -> models/
python eval_velocity.py                # held-out velocity accuracy -> models/velocity_eval.*
python Automated_Evaluator.py --plots  # all 9 trackers on 49 sequences -> Benchmark_Results_v2/
                                       #   --jobs N for parallel runs, --only Group/seq for one sequence
python aggregate_results.py            # tables, tests, figures -> Benchmark_Results_v2/summary/
python make_visuals.py --stage run     # then: videos | stills | errors | overview
```

`make_visuals.py` with no `--stage` also runs the `oldnew` stage, which compares against the
original dissertation results; those are not part of this repository, so that last stage stops
with a message.

**Labels.** `CSVs_fixed/` holds the ground truth for every frame of the 49 sequences: the
dataset's own HDF5 boxes in the event frame. The boxes match the raw events **flipped
vertically** (y' = 179 − y), not rotated 180° as the original code assumed, so the events are
flipped (`config.EVENTS_TRANSFORM = "flip_y"`) before tracking. `alignment_report.json` records
how the labels were built.

**Runtime.** With the compiled EventCCL kernel the full benchmark takes about 20 minutes on an
Apple M2 (one process, one torch thread); G is the slowest tracker because every live track runs
its own Kalman-CSNN engine. CSNN training takes about an hour on the CPU.

## Changes from the dissertation code

**BUG** = the old code did not do what it should or what the dissertation says.
**DESIGN** = a behaviour change that can be switched off. **NEW** = added.

| # | File | Type | Change |
|---|---|---|---|
| 1 | Trackers.py | BUG | Every EventCCL is built at the real sensor size (240×180, or the pooled size). It was 128×128, so A–E ignored ~62% of the sensor while F/F2/G saw all of it. |
| 2 | Automated_Evaluator.py | BUG | Success counts `IoU > th` (OTB), not `>=`. The old version added 100/21 = 4.76 to every AUC. |
| 3 | Trackers.py (E) | BUG | Kalman `statePost`/`errorCovPost` are set (OpenCV predicts from `statePost`, which was zero, so the filter started at the origin). Measurement noise is set; outputs are clamped to the sensor. |
| 4 | Trackers.py (F2) | BUG | The inner tracker starts in pooled coordinates on the pooled canvas; the no-event path returns full-resolution coordinates (it returned half-scale ones). |
| 5 | Trackers.py | BUG | Shrinking boxes have a 15 px floor (they could collapse to 0, which drove IoU to 0). |
| 6 | Trackers.py | BUG | CSNN weights load once, strictly, and raise if missing. Before, a bare `except: pass` silently ran with random weights. |
| 7 | Trackers.py (F, F2), G | BUG | Pooled centroids map back to the centre of the pooled cell (`v*p + (p-1)/2`), removing a (p−1)/2 px bias. |
| 8 | eventCCL.py | BUG | Greedy choice is the most recent valid neighbour, as Algorithm 1 states. The old rule was the first valid neighbour in raster order; `tie_break="first"` restores it. |
| 9 | eventCCL.py | BUG | Out-of-range events are counted and warned about instead of silently dropped; centroids are floats. |
| 10 | data_utils.py | BUG | Label CSVs are matched by exact name; `v_name in csv_path` let `cup` pick up `b_cup`, and paired 50 videos with 49 label files. |
| 11 | config.py / data_utils.py | BUG | **Events are flipped vertically, not rotated 180°.** The old rotation also mirrored x, so trackers were scored up to about 200 px from objects away from the horizontal centre. Transforms use the fixed sensor size, not each sequence's `max(x)+1`. |
| 12 | labels (`CSVs_fixed/`) | DESIGN | Ground truth is the dataset's own HDF5 boxes for every frame of the 49 sequences, replacing hand-labelled clips. This removes single-annotator and clip-selection bias. |
| 13 | make_crops.py | BUG | CSNN crops are cut from transformed events, so training crops match the frame the trackers see. |
| 14 | SCNNDataset.py | BUG | Velocities only come from consecutive frames (a gap between clips made one large false velocity); NaN rows are skipped; static-frame dropping is seeded. The target is the backward velocity label[i] − label[i−1], matching the events in the crop (`DVS_VELOCITY=forward` restores the old target). |
| 15 | training.py | BUG | Sequence-level 5-fold split with seeds, replacing the frame-level `random_split`, which mixed neighbouring frames into validation and trained on every benchmark sequence. Each benchmark sequence is evaluated with the fold model that never saw it. |
| 16 | Automated_Evaluator.py, data_utils.py | BUG | Events are fed in consecutive frame windows that tile the stream: no sliver calls between frames, and gaps between labelled clips go in ≤ 2-frame chunks instead of one batch. |
| 17 | Tracker_G | BUG | Detections get real boxes from the cluster spread (EventCCL now reports variance) and, once a track is locked, their own silhouette. The aspect/solidity/circularity/angle terms now depend on the detection; before, they were constant per track and could not affect matching. |
| 18 | Tracker_G | BUG | Track prediction uses the fixed Kalman filter; the empty-frame call passes a typed empty array; the visualiser's undefined `Aligned_MOT` is replaced; per-frame debug printing is off by default. |
| 19 | Automated_Evaluator.py | DESIGN | Trackers start at the first scored GT centre (OTB OPE, as the dissertation claims). `DVS_INIT=blind` restores the old start. |
| 20 | Tracker_G (`anchor_to_detection=True`) | DESIGN | A matched detection re-anchors its track's engine, so matching affects where the track goes. `DVS_G_ANCHOR=0` gives the old independent engines. |
| 21 | Tracker_G wrapper (`reacquire="nearest"`) | DESIGN | Starts on the track nearest the start point and re-acquires the track nearest the last position. `DVS_G_REACQUIRE=oldest` gives the old minimum-ID rule. |
| 22 | Automated_Evaluator.py | NEW | Saves per-frame CLE/IoU, P@20 and P@50, median CLE, events/s per tracker, SNN override rate, run config and an error log. |
| 23 | aggregate_results.py | NEW | Empirical CDFs, box plots, Holm-corrected Wilcoxon tests, win/tie/loss and LaTeX tables, replacing Gaussian curves drawn from summary statistics. |
| 24 | eval_velocity.py | NEW | Held-out CSNN accuracy: MAE, R², slope (shrinkage), direction accuracy, against a predict-zero baseline. |
| 25 | data_utils.py | BUG | Repeated frame rows are dropped (overlapping clips had been exported twice). |
| 26 | extract_subset.py | NEW | Copies only the labelled sequences and time spans. `DVS_HDF5` can point at the single file or the `--split` folder. |
| 27 | eventCCL.py | NEW | Numba kernel for the per-event loop, about 30–100× faster than the Python loop and bit-identical to it. |

**Unchanged on purpose.** Tracker B freezes when it loses the target instead of coasting.
Tracker E returns the Tracker C position whenever the frame has more than 50 events and only uses
the Kalman prediction otherwise, so C, D and E give the same positions in practice. F2's CSNN
receives pooled crops. Tracker G ends tracks after 5 unmatched frames.
