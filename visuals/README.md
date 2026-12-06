# Visuals

Made by `make_visuals.py` from the same pipeline as the benchmark in
`Benchmark_Results_v2/`:
- vertically flipped events (`flip_y`);
- the dataset's own HDF5 boxes as ground truth (`CSVs_fixed/`);
- every tracker starting at the first scored frame's ground-truth centre;
- for C, D, E, F2 and G, the CSNN fold model that never trained on that sequence;
- the same 33 ms frame slicing.

The 8 showcase sequences were re-run, and the per-frame centre error of every tracker matched the
benchmark's saved values exactly (`data/benchmark_match.json`). So these pictures show the
benchmark's own runs, not new ones.

**Showcase sequences:**
- PROST/board: trackers do well
- Kwon_VTD/skating2
- Godec/cliff-dive1
- Cehovin/hand
- BoBot/Vid_I_person_crossing
- Other/woman
- Other/dudek-face
- Godec/mountain-bike: G beats A by the most, 58.8 px lower mean error

## Colours (the same everywhere)

| colour | series |
|---|---|
| green | ground truth (dataset box) |
| blue | A (solid), A2 (dashed) |
| orange | B |
| violet | C (solid), D (dashed), E (dotted) |
| yellow | F (solid), F2 (dashed) |
| red, thicker | G |
| grey | stay at start (solid), frame centre (dashed) |

There are 11 series, more than can be told apart by colour alone. So each tracker family has one
colour and variants differ by line style; still frames also label each box directly. The colours
passed a colour-blind-safety check for neighbouring series.

**Baselines.** "Stay at start" keeps the first ground-truth centre for the whole sequence. "Frame
centre" is always (119.5, 89.5). Both use the first ground-truth box size. Neither looks at the
events.

**Error.** Centre error is the distance in pixels between a tracker's box centre and the
ground-truth box centre. Each sequence's "mean error" is the average over its scored frames.

## Files

### `videos/`: tracker overlay videos (one per showcase sequence)
- `overlay_<sequence>.mp4` (not committed): the whole sequence at 30 fps (H.264), 1920×1168.
  - 3×4 grid of panels: ground truth, A, A2, B, C, D, E, F, F2, G, stay at start, frame centre.
  - Each panel shows the flipped events of that frame, the ground-truth box in green, and that
    tracker's box on top.
  - Top right of each panel: the current centre error in px ("-" = frame not scored, box
    missing).
  - Bottom bar: sequence name, tracker call number, dataset frame, and the colour legend.
- `overlay_<sequence>_first10s.gif`: the first 10 s at 10 fps and half size. Only the GIFs are in
  the repository; the full-length MP4s (up to 145 MB each) are regenerated with
  `python make_visuals.py --stage videos`.

### `stills/`: still frames
- `stills_<sequence>.png`, 300 dpi, readable at full page width.
  - 2×2 panels: the scored frames at 25 %, 50 % and 75 % through the sequence, plus G's worst frame.
  - Every tracker's box and both baselines drawn in one panel per frame.
  - Each box is labelled; trackers with an identical box share one label (e.g. "A/D/E").
  - Events are shown in grey on white, so the figures print well.

### `error_over_time/`: error against frame number
- `error_<sequence>.png`: per-frame centre error of A, F, G and stay at start, with 20 and 50 px
  reference lines. Shows when a tracker jumps away from the target. G's sharp spikes are switches
  to another track and back.

### `overview/`: all 49 sequences
- `heatmap_mean_cle_by_movement.png`: mean error per sequence × tracker, including the two
  baselines. Sequences are sorted by **target movement**, the mean distance of the target from
  its start position (in brackets). This is the same number as the stay-at-start error.
- `scatter_movement_vs_error_minus_stay.png`: one small panel per tracker.
  - x = target movement; y = the tracker's mean error minus the stay-at-start error. Below 0 means
    the tracker beats standing still.
  - Because x is also the stay-at-start error, part of the downward trend is built in: y contains
    −x. The useful reading is where points cross 0. Trackers beat standing still almost only on
    sequences where the target moves more than about 35 px from its start (7–12 of 49 sequences,
    depending on the tracker).
- `boxplot_mean_cle_with_baselines.png`: distribution of per-sequence mean error for each
  tracker and both baselines (box = quartiles, line = median, ◇ = mean).
- `per_sequence_mean_cle_with_baselines.csv`: the numbers behind these three figures.

### `data/`
- `<sequence>.npz` (not committed; written by `--stage run`): every tracker call's output (cx, cy, w, h) for the 9 trackers and 2 baselines,
  plus the ground truth, dataset frame numbers, the event index range fed to each call and the
  model used.
- `benchmark_match.json`: the exact-match check against the benchmark.

Re-create everything with `python make_visuals.py`, or one part with
`--stage run|videos|stills|errors|overview`. (The `oldnew` stage needs the original
dissertation results, which are not in this repository.)
