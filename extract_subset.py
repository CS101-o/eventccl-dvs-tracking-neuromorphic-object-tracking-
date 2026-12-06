"""
Make a much smaller copy of the TrackingDataset HDF5 that holds only what the
benchmark needs: the labelled sequences, and only the events between the
first and last labelled frame (gaps between clips are kept so trackers run
exactly as on the full file). Coordinates are stored as uint8 (the sensor is
240x180) and every dataset is gzip-compressed.

Usage:
  python extract_subset.py                      # -> dvs_subset.h5 (one file)
  python extract_subset.py --split subset_dir   # -> one small .h5 per sequence
  python extract_subset.py --show-old-pairing   # print which CSV the OLD
                                                #    evaluator gave each video
The pipeline reads either form: set DVS_HDF5=dvs_subset.h5 or DVS_HDF5=subset_dir.
"""
import argparse
import glob
import os
import numpy as np
import h5py

import config as C
from data_utils import find_csv, load_labels, safe_name

PAD_US = 2 * C.FRAME_US


def all_videos(h5):
    found = []
    h5.visititems(lambda n, o: found.append(n) if isinstance(o, h5py.Group) and "x_pos" in o.keys() else None)
    return sorted(found)


def show_old_pairing(h5_path, csv_dir):
    """Replicates the dissertation evaluator's `v_name in csv_path` matching."""
    csvs = glob.glob(os.path.join(csv_dir, "*.csv"))
    with h5py.File(h5_path, "r") as h5:
        vids = all_videos(h5)
    paired, wrong = 0, []
    for v in vids:
        v_name = v.split("/")[-1]
        hit = next((c for c in csvs if v_name in c), None)
        if hit is None:
            continue
        paired += 1
        own = f"{safe_name(v)}_Editor_Labels.csv"
        if os.path.basename(hit) != own:
            wrong.append((v, os.path.basename(hit)))
    print(f"Old evaluator would pair {paired} videos with {len(csvs)} CSVs "
          f"(glob order on THIS machine; it can differ between machines).")
    for v, c in wrong:
        print(f"  WRONG: {v:<35} scored with {c}")
    if not wrong:
        print("  No cross-pairing with this glob order.")


def write_seq(dst_group, src_group, t_lo, t_hi):
    t = np.asarray(src_group["timestamps"])
    a, b = np.searchsorted(t, t_lo, "left"), np.searchsorted(t, t_hi, "right")
    kw = dict(compression="gzip", compression_opts=6, shuffle=True)
    dst_group.create_dataset("x_pos", data=np.asarray(src_group["x_pos"][a:b]).astype(np.uint8), **kw)
    dst_group.create_dataset("y_pos", data=np.asarray(src_group["y_pos"][a:b]).astype(np.uint8), **kw)
    dst_group.create_dataset("timestamps", data=t[a:b].astype(np.int64), **kw)
    dst_group.create_dataset("pol", data=np.asarray(src_group["pol"][a:b]).astype(bool), **kw)
    dst_group.create_dataset("bounding_box", data=np.asarray(src_group["bounding_box"]), **kw)
    for k, v in src_group.attrs.items():
        dst_group.attrs[k] = v
    return b - a, len(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=C.HDF5_PATH)
    ap.add_argument("--csv-dir", default=C.RAW_CSV_DIR)
    ap.add_argument("--out", default="dvs_subset.h5")
    ap.add_argument("--split", metavar="DIR", help="write one .h5 per sequence into DIR")
    ap.add_argument("--show-old-pairing", action="store_true")
    args = ap.parse_args()

    if args.show_old_pairing:
        show_old_pairing(args.src, args.csv_dir)
        return

    kept_total = all_total = 0
    with h5py.File(args.src, "r") as src:
        vids = [v for v in all_videos(src) if find_csv(args.csv_dir, v)]
        if args.split:
            os.makedirs(args.split, exist_ok=True)
        out = None if args.split else h5py.File(args.out, "w")
        for v in vids:
            rows, _ = load_labels(find_csv(args.csv_dir, v))
            t_lo, t_hi = rows[0]["t_us"] - PAD_US, rows[-1]["t_us"]
            if args.split:
                with h5py.File(os.path.join(args.split, f"{safe_name(v)}.h5"), "w") as f:
                    f.attrs["video_path"] = v
                    k, n = write_seq(f.create_group(v), src[v], t_lo, t_hi)
            else:
                k, n = write_seq(out.require_group(v), src[v], t_lo, t_hi)
            kept_total += k; all_total += n
            print(f"{v:<40} kept {k:>10,} of {n:>10,} events")
        if out is not None:
            out.close()

    target = args.split or args.out
    size = (sum(os.path.getsize(p) for p in glob.glob(os.path.join(target, "*.h5")))
            if args.split else os.path.getsize(target))
    print(f"\n{len(vids)} sequences, {kept_total:,} of {all_total:,} events kept "
          f"({100 * kept_total / max(all_total, 1):.0f}%). Output: {target} ({size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
