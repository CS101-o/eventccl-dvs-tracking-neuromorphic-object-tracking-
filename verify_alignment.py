"""
Put every label row into one coordinate frame, then report how well labels
and events agree.

Default (fixed) mode
--------------------
* Events are transformed with config.EVENTS_TRANSFORM ("flip_y"), which
  brings them into the frame of the HDF5 ground-truth boxes.
* Manual_Interfere rows were clicked on the RAW event image in VideoEditorHIL,
  so they are converted from config.OVERRIDE_FRAME ("none") into that frame.
  Standard_GT / Both_Valid rows are box centres and stay as they are.
* (0,0) rows and duplicate frame rows are dropped (see data_utils.load_labels).

Diagnostics printed per sequence
  box->override  median distance (px) between each override and the box centre
                 interpolated from Standard_GT rows within 3 frames, after the
                 conversion. Small = frames agree. Large = a real correction
                 (wrong target / bad box) or a frame problem: look at it.
  density        share of the frame's events within RADIUS px of the label,
                 for the chosen transform (higher = label sits on activity).

--per-sequence   old behaviour: choose the transform per sequence from the
                 event-density test (weak; labels near the frame centre make
                 every transform look similar). Diagnostic use only.

Output: CSVs_fixed/<seq>_Editor_Labels.csv and CSVs_fixed/alignment_report.json
"""
import argparse
import json
import os
import numpy as np

import config as C
from data_utils import (list_sequences, load_raw, transform_events, transform_point,
                        load_labels, write_labels, find_csv, safe_name, TRANSFORMS)

RADIUS = 20.0
MAX_ROWS = 300
MIN_MARGIN = 1.5
FAMILY = {"none": "none", "rot180": "rot", "rot180_max": "rot", "flip_x": "fx", "flip_y": "fy"}
OVERRIDE_SOURCES = ("Manual_Interfere",)


def density(raw, rows, tf, max_xy, rng):
    t = raw["t"]
    rs = [r for r in rows if np.isfinite(r["x"])]
    if len(rs) > MAX_ROWS:
        rs = [rs[i] for i in sorted(rng.choice(len(rs), MAX_ROWS, replace=False))]
    vals = []
    for r in rs:
        a = np.searchsorted(t, r["t_us"] - C.FRAME_US, "left")
        b = np.searchsorted(t, r["t_us"], "right")
        if b - a < 20:
            continue
        e = transform_events(raw[a:b], tf, max_xy)
        vals.append(np.mean(np.hypot(e["x"] - r["x"], e["y"] - r["y"]) <= RADIUS))
    return float(np.mean(vals)) if vals else float("nan")


def box_to_override(rows):
    std = sorted([r for r in rows if r["source"] not in OVERRIDE_SOURCES and np.isfinite(r["x"])],
                 key=lambda r: r["frame"])
    ov = [r for r in rows if r["source"] in OVERRIDE_SOURCES and np.isfinite(r["x"])]
    if len(std) < 2 or not ov:
        return None, 0
    sf = np.array([r["frame"] for r in std])
    near = [r for r in ov if np.min(np.abs(sf - r["frame"])) <= 3]
    if not near:
        return None, 0
    sx = np.interp([r["frame"] for r in near], sf, [r["x"] for r in std])
    sy = np.interp([r["frame"] for r in near], sf, [r["y"] for r in std])
    d = np.hypot(sx - [r["x"] for r in near], sy - [r["y"] for r in near])
    return float(np.median(d)), len(near)


def box_rows(boxes, has_ts, t0, frames):
    """Label rows taken straight from the HDF5 boxes (already in the box frame).
    Timestamps follow VideoEditorHIL: the box timestamp if present, else t0 + 33,333 us * (i + 1)."""
    out = []
    for i in frames:
        if i >= len(boxes):
            continue
        bb = boxes[i]
        pts = np.asarray(bb[1:9] if has_ts else bb[:8], float).reshape(4, 2)
        t_end = int(bb[0]) if has_ts else t0 + C.FRAME_US * (i + 1)
        ok = np.all(np.isfinite(pts)) and not np.all(pts == 0)
        out.append({"frame": int(i), "t_us": t_end,
                    "x": float(pts[:, 0].mean()) if ok else np.nan,
                    "y": float(pts[:, 1].mean()) if ok else np.nan,
                    "source": "HDF5_box"})
    return out


def per_sequence_choice(raw, rows, max_xy, rng):
    """Old statistical choice (diagnostic only)."""
    by = {}
    for r in rows:
        if np.isfinite(r["x"]):
            by.setdefault(r["source"], []).append(r)
    ref = next((g for g in ("Standard_GT", "Both_Valid") if g in by), max(by, key=lambda g: len(by[g])))
    scores = {tf: density(raw, by[ref], tf, max_xy, rng) for tf in TRANSFORMS}
    best = max(scores, key=scores.get)
    rivals = [s for tf, s in scores.items() if FAMILY[tf] != FAMILY[best]]
    margin = scores[best] / max(max(rivals), 1e-9)
    return best, scores, margin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--labels", choices=["boxes", "hil"], default="boxes",
                    help="boxes (default): the dataset's own HDF5 boxes for every scored frame; "
                         "hil: your VideoEditorHIL CSV rows, with overrides converted")
    ap.add_argument("--frames", choices=["all", "clips"], default="all",
                    help="all (default): every frame of the 49 sequences; clips: only the frames in your CSVs")
    ap.add_argument("--per-sequence", action="store_true",
                    help="choose the transform per sequence by event density (diagnostic)")
    args = ap.parse_args()
    os.makedirs(C.FIXED_CSV_DIR, exist_ok=True)
    rng = np.random.default_rng(0)

    report, flags_all, pooled = {}, [], []
    print(f"Events transform: {'per sequence' if args.per_sequence else C.EVENTS_TRANSFORM}; "
          f"overrides converted from '{C.OVERRIDE_FRAME}'; labels written: {args.labels}, frames: "
          f"{args.frames if args.labels == 'boxes' else 'clips'}\n")
    print(f"{'sequence':<38} {'rows':>5} {'overr.':>6} {'box->override px':>17} {'density':>8}  notes")
    for seq in list_sequences(C.HDF5_PATH):
        csv_path = find_csv(C.RAW_CSV_DIR, seq)
        if csv_path is None:
            continue
        raw, boxes, has_ts = load_raw(C.HDF5_PATH, seq)
        max_xy = (int(raw["x"].max()), int(raw["y"].max()))
        rows, zero_rows = load_labels(csv_path)
        dup_rows = load_labels.last_duplicates

        extra = {}
        if args.per_sequence:
            ev_tf, scores, margin = per_sequence_choice(raw, rows, max_xy, rng)
            extra = {"density_scores": scores, "margin": round(margin, 2)}
        else:
            ev_tf = C.EVENTS_TRANSFORM

        converted = 0
        for r in rows:
            if r["source"] in OVERRIDE_SOURCES and np.isfinite(r["x"]):
                ex, ey = transform_point(r["x"], r["y"], C.OVERRIDE_FRAME, max_xy)   # click -> raw event px
                r["x"], r["y"] = transform_point(ex, ey, ev_tf, max_xy)              # raw -> events frame
                converted += 1

        b2o, n_b2o = box_to_override(rows)

        if args.labels == "boxes":
            frames = [r["frame"] for r in rows] if args.frames == "clips" else range(len(boxes))
            rows = box_rows(boxes, has_ts, int(raw["t"][0]), frames)

        dens = density(raw, rows, ev_tf, max_xy, rng)
        if b2o is not None:
            pooled.append((b2o, n_b2o))

        notes = []
        if zero_rows:
            notes.append(f"{zero_rows} (0,0) dropped")
        if dup_rows:
            notes.append(f"{dup_rows} duplicates dropped")
        if b2o is not None and b2o > 30:
            notes.append("overrides far from boxes: check")
        if notes:
            flags_all.append((seq, notes))
        n_valid = sum(np.isfinite(r["x"]) for r in rows)
        print(f"{seq:<38} {n_valid:>5} {converted:>6} "
              f"{(f'{b2o:.1f} (n={n_b2o})' if b2o is not None else '-'):>17} {dens:>8.2f}  {', '.join(notes)}")

        report[safe_name(seq)] = {"video_path": seq, "events_transform": ev_tf,
                                  "labels": args.labels, "frames": args.frames if args.labels == "boxes" else "clips",
                                  "override_frame": C.OVERRIDE_FRAME, "rows_converted": converted,
                                  "box_to_override_median_px": b2o, "box_to_override_n": n_b2o,
                                  "density_at_label": dens, "zero_label_rows": zero_rows,
                                  "duplicate_rows_removed": dup_rows, "max_xy": max_xy, **extra}
        if not args.dry_run:
            write_labels(os.path.join(C.FIXED_CSV_DIR, os.path.basename(csv_path)), rows)

    out = C.ALIGNMENT_JSON if not args.dry_run else os.path.join(C.FIXED_CSV_DIR, "alignment_dryrun.json")
    with open(out, "w") as f:
        json.dump({"mode": "per-sequence" if args.per_sequence else "fixed",
                   "labels": args.labels, "frames": args.frames,
                   "events_transform": None if args.per_sequence else C.EVENTS_TRANSFORM,
                   "radius_px": RADIUS, "sequences": report}, f, indent=2)

    print(f"\n{len(report)} sequences written to {C.FIXED_CSV_DIR}/")
    if pooled:
        w = np.array([n for _, n in pooled]); v = np.array([b for b, _ in pooled])
        print(f"Box->override agreement: median of sequence medians {np.median(v):.1f} px "
              f"over {w.sum()} override frames in {len(pooled)} sequences.")
    if flags_all:
        print("\nNotes:")
        for seq, fl in flags_all:
            print(f"  {seq}: {', '.join(fl)}")


if __name__ == "__main__":
    main()
