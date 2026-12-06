"""
Regenerate the 64x64 CSNN training crops from the HDF5 file, in the SAME
coordinate frame the trackers use (events transformed per alignment report,
labels from CSVs_fixed). Replaces the crops exported by VideoEditorHIL, which
were cut from untransformed events.

Output layout (what SCNNDataset expects):
  <CROPS_DIR>/<safe_name>/clip_1/frame_0123.npy
Each file: structured array (x, y local to the crop; t in us relative to the
frame start; p polarity).

Usage:
  python make_crops.py              # crops centred on the label
  python make_crops.py --jitter 8   # random +-8 px offset, closer to test time,
                                    # where the crop is centred on the tracker
"""
import argparse
import os
import numpy as np

import config as C
from data_utils import (list_sequences, load_raw, transform_events, load_labels,
                        find_csv, load_alignment, safe_name)

CROP = 64
HALF = CROP // 2
CROP_DTYPE = np.dtype([('x', np.uint16), ('y', np.uint16), ('t', np.int64), ('p', bool)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jitter", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(C.SEED)
    alignment = load_alignment()
    if not alignment:
        raise SystemExit("Run verify_alignment.py first (no alignment report found).")

    total = 0
    for seq in list_sequences(C.HDF5_PATH):
        csv_path = find_csv(C.FIXED_CSV_DIR, seq)
        if csv_path is None:
            continue
        raw, _, _ = load_raw(C.HDF5_PATH, seq)
        tf = alignment.get(safe_name(seq), {}).get("events_transform", C.EVENTS_TRANSFORM)
        ev = transform_events(raw, tf, (int(raw["x"].max()), int(raw["y"].max())))
        rows, _ = load_labels(csv_path)
        out_dir = os.path.join(C.CROPS_DIR, safe_name(seq), "clip_1")
        os.makedirs(out_dir, exist_ok=True)
        n = 0
        for r in rows:
            if not (np.isfinite(r["x"]) and np.isfinite(r["y"])):
                continue
            a = np.searchsorted(ev["t"], r["t_us"] - C.FRAME_US, "left")
            b = np.searchsorted(ev["t"], r["t_us"], "right")
            cx, cy = int(round(r["x"])), int(round(r["y"]))
            if args.jitter:
                cx += int(rng.integers(-args.jitter, args.jitter + 1))
                cy += int(rng.integers(-args.jitter, args.jitter + 1))
            e = ev[a:b]
            m = (e["x"] >= cx - HALF) & (e["x"] < cx + HALF) & (e["y"] >= cy - HALF) & (e["y"] < cy + HALF)
            e = e[m]
            crop = np.empty(len(e), dtype=CROP_DTYPE)
            crop["x"] = e["x"] - (cx - HALF)
            crop["y"] = e["y"] - (cy - HALF)
            crop["t"] = e["t"] - (r["t_us"] - C.FRAME_US)
            crop["p"] = e["p"] > 0
            np.save(os.path.join(out_dir, f"frame_{r['frame']:04d}.npy"), crop)
            n += 1
        total += n
        print(f"{seq}: {n} crops ({tf})")
    print(f"\n{total} crops written to {C.CROPS_DIR}/")


if __name__ == "__main__":
    main()
