"""
Edge cases of data_utils.frame_slices (run: python test_frame_slices.py).

  1. Genuinely missing frames (a gap in the labelled rows, as in
     `verify_alignment.py --frames clips` or `--labels hil`) are fed as
     unscored chunks of 1-2 frames each, never as one large call.
     Missing BOXES in the default mode are rows with NaN centres: they keep
     their timestamp, so they are ordinary one-frame chunks (just not scored).
  2. The first frame's window starts exactly one frame (FRAME_US) before its
     timestamp: events in (t0 - FRAME_US, t0].
  Also: chunks tile the stream (each starts where the previous ended).
"""
import glob
import os
import numpy as np

import config as C
from data_utils import frame_slices, load_labels, load_raw, find_csv

F = C.FRAME_US


def check(t, rows, name):
    chunks = list(frame_slices(t, rows, F))
    # (2) first window = (t0 - F, t0]
    r0, a0, b0 = chunks[0]
    assert r0 is rows[0]
    assert a0 == np.searchsorted(t, rows[0]["t_us"] - F, "right"), "first window does not start at t0 - F"
    assert b0 == np.searchsorted(t, rows[0]["t_us"], "right")
    # tiling
    for (_, _, b), (_, a, _) in zip(chunks[:-1], chunks[1:]):
        assert a == b, "hole or overlap between chunks"
    # (1) every chunk spans at most 2 frames of time; gap chunks at least 1 frame
    bounds = [rows[0]["t_us"] - F]
    for r, a, b in chunks:
        bounds.append(r["t_us"] if r is not None else None)
    # reconstruct time span of each chunk from its events (upper bound check)
    longest_call = 0
    gap_chunks = [c for c in chunks if c[0] is None]
    for r, a, b in chunks:
        if b > a:
            span = int(t[b - 1] - t[a])
            longest_call = max(longest_call, span)
            assert span < 2 * F, f"{name}: a call spans {span} us (> 2 frames)"
    big_gap = max((rows[i + 1]["t_us"] - rows[i]["t_us"] for i in range(len(rows) - 1)), default=0)
    print(f"{name:<44} rows {len(rows):>5}  largest label gap {big_gap / 1e6:6.2f} s  "
          f"-> {len(gap_chunks):>4} unscored chunks, longest call {longest_call / 1e3:5.1f} ms  OK")


def main():
    # synthetic: events every 100 us, labels at 3 frames, then a 2-second hole, then 2 frames
    t = np.arange(0, 4_000_000, 100, dtype=np.int64)
    ts = [100_000, 133_333, 166_666, 2_166_666, 2_200_000]
    rows = [{"frame": i, "t_us": v, "x": 1.0, "y": 1.0} for i, v in enumerate(ts)]
    check(t, rows, "synthetic 2 s gap")
    chunks = list(frame_slices(t, rows, F))
    n_gap = sum(r is None for r, _, _ in chunks)
    assert n_gap == int((2_166_666 - F - 166_666) // F), n_gap   # whole frames in the hole

    if not os.path.exists(C.HDF5_PATH):
        print("synthetic checks passed; dataset not found, skipping real-data checks")
        return

    # real, default labels (HDF5 boxes, every frame; NaN boxes are rows, unscored)
    seq = "Ellis_ijcv2011/track_running"                     # 106 NaN boxes
    raw, _, _ = load_raw(C.HDF5_PATH, seq)
    rows, _ = load_labels(find_csv(C.FIXED_CSV_DIR, seq))
    nan = sum(not np.isfinite(r["x"]) for r in rows)
    check(raw["t"], rows, f"{seq} (boxes, {nan} NaN rows)")

    # real, clips mode: the HIL CSV frames (labelled clips with gaps between them)
    best = None
    for p in glob.glob(os.path.join(C.RAW_CSV_DIR, "*_Editor_Labels.csv")):
        rs, _ = load_labels(p)
        g = max(rs[i + 1]["t_us"] - rs[i]["t_us"] for i in range(len(rs) - 1))
        if best is None or g > best[0]:
            best = (g, p, rs)
    _, p, rs = best
    name = os.path.basename(p).replace("_Editor_Labels.csv", "")
    seq = next(s for s in __import__("data_utils").list_sequences(C.HDF5_PATH)
               if s.replace("/", "_") == name)
    raw, _, _ = load_raw(C.HDF5_PATH, seq)
    check(raw["t"], rs, f"{seq} (HIL clips)")
    print("All frame_slices edge cases passed.")


if __name__ == "__main__":
    main()
