# Event-camera (DVS) object tracking: EventCCL, spiking networks and shape-aware MOT

*Code from my undergraduate dissertation (The University of Manchester, submitted June 2026), moved to this repository and
corrected in December 2026. Earlier development happened during the 2025–2026 academic year.*

This repository compares nine single-object trackers on event-camera (DVS) data. Each one adds a
single idea to a simple clustering baseline: attention, motion prediction, a spiking neural
network, a Kalman filter, spatial pooling, or multi-object tracking with shape matching. All nine
are tested under one protocol on 49 sequences of the INI DVS tracking dataset (240×180 sensor,
29,182 labelled frames).

![Tracker overlays on PROST/board, first 10 s](visuals/videos/overlay_PROST_board_first10s.gif)

*PROST/board, first 10 s. Each panel shows the same events, the ground-truth box (green) and one
tracker's box: ground truth, A, A2, B, C, D, E, F, F2, G, and two no-tracking baselines. The
number in each panel is that tracker's current centre error in pixels.*

## The idea

**Event cameras.** A DVS pixel does not record frames. It fires an *event* (x, y, timestamp,
polarity) whenever its brightness changes, with microsecond timing. A static scene produces
almost nothing and a moving edge produces a stream of events, so the sensor already does much of
the work of separating motion from background. Tracking on events should therefore be cheap,
fast and low-power, which is the appeal for neuromorphic hardware.

**EventCCL: clustering one event at a time.** All trackers here build on event-based
connected-component labelling (`eventCCL.py`). Each pixel keeps the timestamp and label of its
last event, a per-pixel *surface map*. A new event looks at its 3×3 neighbourhood: if a
neighbour fired within the time window, the event joins that neighbour's cluster (the most
recent one); otherwise it starts a new cluster. That is O(1) work per event and no frames are
built, so the clusters are always up to date. Each cluster reports its centroid, event count and
spatial spread.

**The question.** Given these clusters, how much does each added component help? The trackers
form a ladder, each changing one thing:

| tracker | idea |
|---|---|
| **A** — EventCCL | follow the cluster nearest the last position |
| **A2** — foveal bias | follow the cluster with the most events per pixel of distance (attention to large, nearby activity) |
| **B** — MVP6 | predict the next position from a smoothed velocity, pick the densest cluster near the prediction, and blend |
| **C** — CSNN | a convolutional spiking neural network looks at a 64×64 "fovea" of events around the target and predicts its velocity; when that disagrees with EventCCL, the network's prediction is used |
| **D** — CSNN + box | C, with the box sized from the event spread (5th–95th percentile) instead of a fixed 64×64 |
| **E** — CSNN + Kalman | D, with a constant-velocity Kalman filter to coast through frames with few events |
| **F** — pooled EventCCL | A on a ÷2 pooled sensor: fewer, larger clusters and less noise |
| **F2** — pooled CSNN | C on the pooled sensor |
| **G** — shape-aware MOT | track *every* object: cluster at ÷6 pooling, run one E engine per track, and match detections to tracks with the Hungarian algorithm on position plus shape (aspect, solidity, circularity, angle, silhouette); report the track of interest |

**The CSNN** (`FovealCSNN.py`, snnTorch) has two spiking convolutional layers and a spiking
fully connected layer of leaky integrate-and-fire neurons. It reads the fovea's events as 4 time
bins × 2 polarities and outputs a velocity (vx, vy). It is trained on crops cut around the
ground-truth box, with sequence-level 5-fold cross-validation, so every benchmark sequence is
tracked by a model that never saw it.

**The protocol.** OTB one-pass evaluation: every tracker starts at the first labelled
ground-truth centre and is fed the events in consecutive 33 ms windows, one per labelled frame.
Two baselines that ignore the events set the bar: *stay at start* (the box never moves) and
*frame centre*.

## Results

Over 49 sequences, **no tracker is reliably better than plain EventCCL (A)**, and on average
**every tracker does worse than not moving at all**.

| tracker | mean CLE ± SD (px) | P@20 % | P@50 % | AUC | mean IoU % |
|---|---|---|---|---|---|
| A — EventCCL | 55.4 ± 18.8 | 17.3 | 53.3 | 11.8 | 10.5 |
| A2 — foveal bias | 58.9 ± 20.2 | 16.0 | 48.9 | 11.4 | 10.1 |
| B — MVP6 | 55.9 ± 19.8 | 16.6 | 51.4 | 12.0 | 10.7 |
| C — CSNN | 56.3 ± 19.2 | 16.5 | 51.8 | 12.4 | 11.5 |
| D — CSNN + box | 56.3 ± 19.2 | 16.5 | 51.8 | 11.3 | 10.0 |
| E — CSNN + Kalman | 56.3 ± 19.2 | 16.5 | 51.8 | 11.3 | 10.0 |
| F — pooled EventCCL | 55.5 ± 21.0 | 19.2 | 53.0 | 12.2 | 10.9 |
| F2 — pooled CSNN | 62.8 ± 25.1 | 16.8 | 47.5 | 10.8 | 9.7 |
| **G — shape-aware MOT** | **50.3 ± 15.0** | **21.1** | **55.8** | **14.5** | **13.3** |
| *stay at start (no tracking)* | *32.3* | | | | |
| *frame centre (no tracking)* | *29.4* | | | | |

CLE = centre-location error, averaged per sequence and then over the 49 sequences. P@20 / P@50 =
share of frames within 20 / 50 px. Success counts IoU > threshold.

- **G is best on every metric in the table but not significantly better than A** (Wilcoxon, Holm-corrected
  p = 0.24; better on 30 sequences, tied on 3, worse on 16).
- **The trackers track when the object dominates the events**, e.g. PROST/board: A 32 px,
  G 24 px, stay-at-start 96 px. In cluttered scenes nearest-cluster logic jumps to background
  activity.
- **The CSNN learned no usable velocity.** On held-out sequences it is no better than predicting
  zero (R² ≈ 0), so C–E behave like A with a pause, and in practice C, D and E give identical
  positions.
- **Cost:** A–F2 run at 1.6–5 M events/s on one CPU core. G runs at 0.3 M events/s, because it
  keeps a median of 183 tracks per sequence alive.

Full tables, paired tests, CSNN accuracy and throughput: [RESULTS.md](RESULTS.md).

## Tracker overlays

First 10 s of each showcase sequence (10 fps, half size). Mean centre error over the whole
sequence is given for A, G and stay-at-start. The full-length MP4s are made by
`make_visuals.py --stage videos`.

### Godec/mountain-bike

![Godec/mountain-bike](visuals/videos/overlay_Godec_mountain-bike_first10s.gif)

G's best case. The whole frame is full of events and the target is small: the single-target trackers jump to background texture while G stays on the target. A 90.0, **G 31.3**, stay-at-start 27.4 px.

### Cehovin/hand

![Cehovin/hand](visuals/videos/overlay_Cehovin_hand_first10s.gif)

The hand dominates the events, so the trackers follow it and beat standing still. A 31.9, G 37.0, stay-at-start 62.4 px.

### Kwon_VTD/skating2

![Kwon_VTD/skating2](visuals/videos/overlay_Kwon_VTD_skating2_first10s.gif)

Sparse events; the skater stays close to the start position, so any drift costs more than not moving. A 46.6, G 54.0, stay-at-start 11.8 px.

### Godec/cliff-dive1

![Godec/cliff-dive1](visuals/videos/overlay_Godec_cliff-dive1_first10s.gif)

A short sequence (76 frames, so the preview is under 3 s). The trackers jump to a busier cluster in the corner. A 76.6, G 66.8, stay-at-start 14.1 px.

### BoBot/Vid_I_person_crossing

![BoBot/Vid_I_person_crossing](visuals/videos/overlay_BoBot_Vid_I_person_crossing_first10s.gif)

Two people: the trackers latch onto the larger figure in front instead of the labelled one. A 51.4, G 54.0, stay-at-start 15.2 px.

### Other/woman

![Other/woman](visuals/videos/overlay_Other_woman_first10s.gif)

A narrow target against a dense, textured background; most trackers end up on the background. A 55.4, G 48.7, stay-at-start 24.4 px.

### Other/dudek-face

![Other/dudek-face](visuals/videos/overlay_Other_dudek-face_first10s.gif)

A face in front of a cluttered background. The trackers lose and regain the face again and again over the whole sequence, with errors swinging between about 20 and 150 px. A 78.4, G 68.9, stay-at-start 47.2 px.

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
| `config.py` | every setting (paths, sensor size, Δt, folds, start mode); each can be overridden by an environment variable |
| `data_utils.py` | HDF5 / label loading, the event transform, frame slicing |
| `eventCCL.py` | event-based connected-component labelling (numba kernel; `DVS_NO_NUMBA=1` uses the pure Python loop) |
| `Trackers.py` | trackers A–F2 |
| `Tracker_G_ShapeAwareMOT.py` | tracker G |
| `FovealCSNN.py`, `SCNNDataset.py` | the CSNN and its crop dataset |
| `make_crops.py`, `training.py`, `eval_velocity.py` | CSNN crops, 5-fold training, held-out velocity evaluation |
| `Automated_Evaluator.py` | runs all trackers on all sequences |
| `aggregate_results.py` | tables, paired tests and figures |
| `make_visuals.py`, `viz_style.py` | overlay videos, stills, error-over-time and overview figures |
| `extract_subset.py` | optional: shrink the 1.6 GB HDF5 to the labelled spans |
| `verify_orientation.py`, `check_orientation.py` | test which transform puts the events in the frame of the dataset's boxes → `orientation/` |
| `verify_alignment.py` | build the labels in `CSVs_fixed/` and check them against hand-placed corrections |
| `verify_kernel.py` | compiled EventCCL kernel vs the Python loop: exact equality and speed → `verification/` |
| `test_frame_slices.py` | frame-slicing edge cases (asserts) |
| `CSVs_fixed/` | ground-truth labels used by the benchmark |
| `Benchmark_Results_v2/` | per-sequence metrics (`*_meta.json`), precision/success plots, and `summary/` |
| `models/` | CSNN fold split and held-out velocity evaluation (weights not included) |
| `visuals/` | figures and GIF previews |
| `orientation/`, `verification/` | test results (see [Tests and verification](#tests-and-verification)) |

## Running it

Requires Python 3.9+ and the INI DVS tracking dataset file
`INI_TrackingDataset_30fps_20160610.hdf5` (not included) in the repository folder, or pointed to
by `DVS_HDF5`.

```bash
pip install -r requirements.txt

# optional: one small .h5 per sequence, covering only the labelled spans
python extract_subset.py --split subset_dir
export DVS_HDF5=subset_dir

python verify_orientation.py           # which transform matches the boxes -> orientation/
python verify_alignment.py             # labels for every frame -> CSVs_fixed/ (already included)
python test_frame_slices.py            # frame-slicing checks
python make_crops.py                   # CSNN crops in the tracker frame -> snnData_fixed/
python training.py --all               # 5-fold, sequence-level CSNN training -> models/
python eval_velocity.py                # held-out velocity accuracy -> models/velocity_eval.*
python Automated_Evaluator.py --plots  # all 9 trackers on 49 sequences -> Benchmark_Results_v2/
                                       #   --jobs N for parallel runs, --only Group/seq for one sequence
python aggregate_results.py            # tables, tests, figures -> Benchmark_Results_v2/summary/
python make_visuals.py --stage run     # then: videos | stills | errors | overview
```

`make_visuals.py` with no `--stage` also runs the `oldnew` stage, which needs earlier results that
are not part of this repository, so that last stage stops with a message.

**Labels.** `CSVs_fixed/` holds the ground truth for every frame of the 49 sequences: the
dataset's own HDF5 boxes. They line up with the raw events flipped vertically
(y' = 179 − y), so the events are flipped (`config.EVENTS_TRANSFORM = "flip_y"`) before tracking.
The labels are included, so the benchmark runs without re-running `verify_alignment.py`.

**Runtime.** On an Apple M2 (one process, one torch thread) the full benchmark takes about
20 minutes and CSNN training about an hour on the CPU.

## Tests and verification

Every test compares exact values unless it says otherwise. Results are saved as JSON next to the
scripts, so they can be checked without re-running anything.

| test | what it checks | result |
|---|---|---|
| `verify_orientation.py` | Which transform of the events (none, vertical flip, horizontal flip, 180° rotation) puts event activity inside the dataset's boxes. Two scores that labels near the frame centre cannot fool, on 8,997 frames of 49 sequences, with paired Wilcoxon tests. | Vertical flip wins pooled over all frames (p ≤ 1.5 × 10⁻⁸ against each rival). Significantly best in 26 sequences; 21 inconclusive (events fill the frame); 2 lean slightly elsewhere and were checked by eye (`orientation/*.png`). |
| `verify_alignment.py` | Builds the labels and compares the boxes with 830 hand-placed corrections in 21 sequences. | Median distance 11.6 px over the 21 sequences; 14 are within 15 px. The five furthest (48–128 px) are corrections that follow a different object. |
| `test_frame_slices.py` | Events are fed in windows that tile the stream: the first window is exactly one frame long, there are no holes or overlaps, and no tracker call spans more than 2 frames, including across gaps between labelled clips. | All assertions pass on synthetic and real data. |
| `verify_kernel.py clusters` | The numba EventCCL kernel against the plain Python loop, batch by batch on all 49 full sequences, for 2 tie-break rules × 2 sensor sizes: every cluster's order, ID, centroid, count and spread, then the final surface map. | **Passed**: 121,624 batches and 6,653,658 clusters compared, zero differences. |
| `verify_kernel.py trackers` | All 9 trackers run twice, kernel on and off, in separate processes. | Every per-frame output bit-identical on 3 sequences. |
| `verify_kernel.py reset` | The label-reset path, forced to run often (limit lowered from 100,000 to 500). | Identical after 126 resets at full resolution and 10 when pooled. |
| `verify_kernel.py throughput` | Speed of EventCCL alone, median of 3 runs. | Kernel 29–106× faster than the Python loop (3.6–11.6 M events/s). |

```bash
python verify_orientation.py
python verify_alignment.py
python test_frame_slices.py
python verify_kernel.py reset
python verify_kernel.py trackers --model models/foveal_csnn_fold0.pth --seqs Godec/cliff-dive1 Kwon/trans Cehovin/torus
python verify_kernel.py clusters --jobs 4
python verify_kernel.py throughput --seqs Kwon_VTD/skating2 Cehovin/hand Godec/volleyball
```

`test_frame_slices.py` runs its synthetic checks without the dataset and skips the real-data
checks if the file is missing. The others read the dataset file, so they need it locally like the
benchmark does.
