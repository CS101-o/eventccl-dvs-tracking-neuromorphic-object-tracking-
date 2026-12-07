"""
Visual check of the event orientation for one sequence.

Draws a few labelled frames three ways (raw, vertical flip, 180-degree rotation)
with the ORIGINAL HDF5 box drawn on each. The correct orientation is the one
where the box sits on the moving object.

Usage:
  python3 check_orientation.py Ross/dog1
  python3 check_orientation.py PROST/board --frames 5
Writes orientation_<sequence>.png
"""
import argparse
import os
import numpy as np
import cv2

import config as C
from data_utils import load_raw, transform_events, safe_name

PANELS = [("raw (no change)", "none"), ("vertical flip", "flip_y"), ("180 rotation (old code)", "rot180")]


def draw(ev, box, title):
    img = np.zeros((C.SENSOR_H, C.SENSOR_W, 3), np.uint8)
    img[ev["y"], ev["x"]] = (200, 200, 200)
    if box is not None:
        cv2.polylines(img, [box.astype(np.int32)], True, (0, 255, 0), 1)
    img = cv2.resize(img, (C.SENSOR_W * 2, C.SENSOR_H * 2), interpolation=cv2.INTER_NEAREST)
    cv2.putText(img, title, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    return img


def render(sequence, n_frames=3, out_dir="."):
    raw, boxes, has_ts = load_raw(C.HDF5_PATH, sequence)
    max_xy = (int(raw["x"].max()), int(raw["y"].max()))
    t0 = int(raw["t"][0])
    rows = []
    picks = np.linspace(len(boxes) * 0.2, len(boxes) * 0.8, n_frames).astype(int)
    for i in picks:
        bb = boxes[i]
        pts = (bb[1:9] if has_ts else bb[:8]).reshape(4, 2)
        t_end = int(bb[0]) if has_ts else t0 + C.FRAME_US * (i + 1)
        a = np.searchsorted(raw["t"], t_end - C.FRAME_US); b = np.searchsorted(raw["t"], t_end)
        chunk = raw[a:b]
        rows.append(np.hstack([draw(transform_events(chunk, tf, max_xy),
                                    pts if np.all(np.isfinite(pts)) else None, f"{title}  frame {i}")
                               for title, tf in PANELS]))
    out = os.path.join(out_dir, f"orientation_{safe_name(sequence)}.png")
    cv2.imwrite(out, np.vstack(rows))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sequence", help="HDF5 path, e.g. Ross/dog1")
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()
    out = render(args.sequence, args.frames, args.out_dir)
    print(f"Saved {out}: the green box should sit on the object in exactly one column.")


if __name__ == "__main__":
    main()
