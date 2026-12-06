"""
Shared loading of events, boxes and labels, plus coordinate transforms.

Coordinate frames
-----------------
The original evaluator rotated events by 180 deg using max(x)+1 of each
sequence, while VideoEditorHIL wrote labels with NO rotation (overrides were
clicked on the raw event image). verify_alignment.py measures which transform
lines each label source up with the events, and writes CSVs where every row is
in one frame. All scripts then apply ONE transform per sequence to the events.
"""
import csv
import glob
import json
import os
import numpy as np
import h5py

from config import SENSOR_W, SENSOR_H, ALIGNMENT_JSON

EVENT_DTYPE = np.dtype([('x', np.int32), ('y', np.int32), ('t', np.int64), ('p', np.int8)])
TRANSFORMS = ("none", "rot180", "flip_x", "flip_y", "rot180_max")


def safe_name(video_path):
    return video_path.replace("/", "_")


def _seq_file(h5_path, video_path):
    """HDF5_PATH may be one file, or a folder of per-sequence files (extract_subset.py --split)."""
    if os.path.isdir(h5_path):
        return os.path.join(h5_path, f"{safe_name(video_path)}.h5")
    return h5_path


def list_sequences(h5_path):
    found = []
    files = sorted(glob.glob(os.path.join(h5_path, "*.h5"))) if os.path.isdir(h5_path) else [h5_path]
    for path in files:
        with h5py.File(path, "r") as h5:
            h5.visititems(lambda n, o: found.append(n)
                          if isinstance(o, h5py.Group) and "x_pos" in o.keys() else None)
    return sorted(found)


def load_raw(h5_path, video_path):
    """Raw (untransformed) events, boxes and whether boxes carry timestamps."""
    with h5py.File(_seq_file(h5_path, video_path), "r") as h5:
        g = h5[video_path]
        x = np.asarray(g["x_pos"]); y = np.asarray(g["y_pos"])
        t = np.asarray(g["timestamps"]); p = np.asarray(g["pol"])
        boxes = np.asarray(g["bounding_box"])
    ev = np.empty(len(x), dtype=EVENT_DTYPE)
    ev["x"], ev["y"], ev["t"], ev["p"] = x, y, t, p
    has_ts = boxes.ndim == 2 and boxes.shape[1] >= 9 and boxes[0, 0] > 1000
    if ev["x"].max() >= SENSOR_W or ev["y"].max() >= SENSOR_H:
        raise ValueError(f"{video_path}: events exceed {SENSOR_W}x{SENSOR_H}; "
                         f"check SENSOR_W/SENSOR_H in config.py")
    return ev, boxes, has_ts


def transform_events(ev, name, max_xy=None):
    out = ev.copy()
    if name == "none":
        return out
    if name in ("rot180", "flip_x"):
        out["x"] = (SENSOR_W - 1) - ev["x"]
    if name in ("rot180", "flip_y"):
        out["y"] = (SENSOR_H - 1) - ev["y"]
    if name == "rot180_max":                    # the old, per-sequence behaviour
        mx, my = max_xy
        out["x"] = mx - ev["x"]; out["y"] = my - ev["y"]
    return out


def transform_point(x, y, name, max_xy=None):
    """Same mapping applied to a point. Every transform here is its own inverse."""
    if name == "none":
        return x, y
    if name == "rot180":
        return (SENSOR_W - 1) - x, (SENSOR_H - 1) - y
    if name == "flip_x":
        return (SENSOR_W - 1) - x, y
    if name == "flip_y":
        return x, (SENSOR_H - 1) - y
    if name == "rot180_max":
        return max_xy[0] - x, max_xy[1] - y
    raise ValueError(name)


def box_size(boxes, frame_idx, has_ts):
    """Width/height of the HDF5 ground-truth box (unaffected by rotations)."""
    if frame_idx >= len(boxes):
        return np.nan, np.nan
    bb = boxes[frame_idx]
    pts = (bb[1:9] if has_ts else bb[:8]).reshape(4, 2).astype(float)
    if not np.all(np.isfinite(pts)):
        return np.nan, np.nan
    return (max(pts[:, 0].max() - pts[:, 0].min(), 1.0),
            max(pts[:, 1].max() - pts[:, 1].min(), 1.0))


def _num(v):
    try:
        f = float(v)
        return f if np.isfinite(f) else np.nan
    except (TypeError, ValueError):
        return np.nan


def load_labels(csv_path):
    """
    Rows: dicts with frame, t_us, x, y, source. Missing/invalid centres -> NaN.
    (0, 0) centres are treated as invalid: VideoEditorHIL writes (0, 0) when it
    cannot read a box, and those rows must never be scored.
    """
    rows, zero_rows, seen, dup_rows = [], 0, set(), 0
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            frame = int(float(r["Frame"]))
            # FIX: overlapping clips were exported twice by VideoEditorHIL (443 rows in
            # 4 sequences). The old evaluator scored each repeat with an EMPTY event
            # batch. Keep the first copy only (the repeats carry identical labels).
            if frame in seen:
                dup_rows += 1
                continue
            seen.add(frame)
            x, y = _num(r.get("Correct_X")), _num(r.get("Correct_Y"))
            if x == 0 and y == 0:
                zero_rows += 1
                x = y = np.nan
            rows.append({"frame": frame,
                         "t_us": int(float(r["Timestamp_us"])),
                         "x": x, "y": y,
                         "source": r.get("Source", "Standard_GT") or "Standard_GT"})
    rows.sort(key=lambda r: r["frame"])
    load_labels.last_duplicates = dup_rows
    return rows, zero_rows


def write_labels(csv_path, rows):
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Frame", "Timestamp_us", "Correct_X", "Correct_Y", "Source"])
        for r in rows:
            w.writerow([r["frame"], r["t_us"],
                        "" if np.isnan(r["x"]) else round(float(r["x"]), 2),
                        "" if np.isnan(r["y"]) else round(float(r["y"]), 2),
                        r["source"]])


def find_csv(csv_dir, video_path):
    """
    EXACT match on the HIL file name '<safe_name>_Editor_Labels.csv'.
    FIX: the old evaluator matched `video_name in csv_path`, so e.g. 'cup'
    could pick up 'b_cup'.
    """
    p = os.path.join(csv_dir, f"{safe_name(video_path)}_Editor_Labels.csv")
    return p if os.path.exists(p) else None


def load_alignment(path=ALIGNMENT_JSON):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f).get("sequences", {})


def frame_slices(t, rows, frame_us):
    """
    Event index ranges [start, end) to feed the trackers, in time order.
    Yields (row_or_None, start, end); chunks are half-open in time, (lo, hi].

    A labelled frame gets the events since the previous chunk ended, so
    consecutive frames tile the stream with no holes. The dataset's boxes come
    every ~33.5 ms, slightly more than FRAME_US (33.333 ms).
    FIX: the previous version scored exactly (t_us - FRAME_US, t_us] and fed
    the ~0.2 ms sliver between two consecutive frames as a separate unscored
    call: about one extra near-empty call per frame, which shrank the dynamic
    boxes, advanced E's Kalman filter twice per frame, decayed B's velocity and
    counted as a missed frame for every Tracker G track.
    A real gap between labelled frames (missing labels, clip boundaries) of k
    whole frames is fed as k unscored chunks of equal length (1 to 2 frames
    each), so trackers never receive seconds of events in one call. A gap
    shorter than one frame is merged into the next labelled frame.
    The first frame gets (t_us - FRAME_US, t_us].
    """
    if not rows:
        return

    def idx(x):
        return int(np.searchsorted(t, x, side="right"))

    prev_t = rows[0]["t_us"] - frame_us
    for r in rows:
        start_t = r["t_us"] - frame_us
        k = int((start_t - prev_t) // frame_us)
        if k >= 1:                                       # whole unlabelled frames
            edges = prev_t + (start_t - prev_t) * np.arange(k + 1) / k
            for lo, hi in zip(edges[:-1], edges[1:]):
                yield None, idx(lo), idx(hi)
            prev_t = start_t
        a, b = idx(prev_t), idx(r["t_us"])
        yield r, a, max(a, b)
        prev_t = max(prev_t, r["t_us"])
