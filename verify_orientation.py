"""
Step 1: establish the coordinate frame of the HDF5 ground-truth boxes from the
HDF5 alone (no CSVs, no human clicks).

For every sequence that has a HIL CSV (only to pick the 49 benchmark
sequences; the CSV contents are not read), sample frames with a valid box,
take the events in the 33 ms before the box timestamp, transform the EVENTS
with each candidate (none, flip_y, flip_x, rot180) and measure how well the
box covers event activity. Two scores, both robust to centre bias:

  shuffle  share of events inside the frame's box MINUS the mean share inside
           the same-size box moved to K other frames' box centres (same
           sequence). Labels that sit near the centre do not favour any
           transform here, because the control boxes share that bias.
  ring     log( event density inside the box / density in the ring around it
           (box grown 2x, clipped to the sensor, minus the box) ). Positive =
           the box sits on a local blob of activity.

A transform "wins" a sequence when it has the highest mean score on BOTH
measures. Per-frame win rates are reported too. Each sequence is also
classified by paired one-sided Wilcoxon tests over its frames (alpha 0.01):
  flip_y_significant  flip_y beats every rival on both scores
  against_flip_y      some rival beats flip_y on BOTH scores (stop and review)
  inconclusive        anything else (usually: events fill the whole frame, so
                      no placement of the box stands out)

Usage:
  python verify_orientation.py                  # all 49 sequences
  python verify_orientation.py --frames 300     # more frames per sequence
  python verify_orientation.py --no-figures
Writes orientation/orientation_report.json, orientation/orientation_table.csv
and orientation/orientation_<seq>.png for the 4 sequences whose boxes sit
furthest from the frame centre (where the transforms disagree the most).
"""
import argparse
import csv
import json
import os
import numpy as np

import config as C
from data_utils import list_sequences, load_raw, transform_events, find_csv, safe_name

CANDIDATES = ("none", "flip_y", "flip_x", "rot180")
MIN_EVENTS = 50
K_SHUFFLE = 8
OUT_DIR = "orientation"


def box_table(boxes, has_ts, t0):
    """(i, t_end, xmin, xmax, ymin, ymax) for every finite, non-zero box."""
    out = []
    for i, bb in enumerate(boxes):
        pts = np.asarray(bb[1:9] if has_ts else bb[:8], float).reshape(4, 2)
        if not np.all(np.isfinite(pts)) or np.all(pts == 0):
            continue
        t_end = int(bb[0]) if has_ts else t0 + C.FRAME_US * (i + 1)
        out.append((i, t_end, pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max()))
    return np.array(out, float)


def inside(e, x0, x1, y0, y1):
    return (e["x"] >= x0) & (e["x"] <= x1) & (e["y"] >= y0) & (e["y"] <= y1)


def score_frame(e, box, ctrl_centres):
    x0, x1, y0, y1 = box
    bw, bh = x1 - x0, y1 - y0
    share_in = inside(e, x0, x1, y0, y1).mean()
    ctrl = [inside(e, cx - bw / 2, cx + bw / 2, cy - bh / 2, cy + bh / 2).mean() for cx, cy in ctrl_centres]
    shuffle = share_in - float(np.mean(ctrl))

    # ring: box grown 2x about its centre, clipped to the sensor
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    rx0, rx1 = max(cx - bw, 0), min(cx + bw, C.SENSOR_W - 1)
    ry0, ry1 = max(cy - bh, 0), min(cy + bh, C.SENSOR_H - 1)
    cx0, cx1, cy0, cy1 = max(x0, 0), min(x1, C.SENSOR_W - 1), max(y0, 0), min(y1, C.SENSOR_H - 1)
    a_in = max(cx1 - cx0 + 1, 1) * max(cy1 - cy0 + 1, 1)
    a_out = max((rx1 - rx0 + 1) * (ry1 - ry0 + 1) - a_in, 1)
    n_in = inside(e, cx0, cx1, cy0, cy1).sum()
    n_out = inside(e, rx0, rx1, ry0, ry1).sum() - n_in
    ring = np.log((n_in / a_in + 1e-3) / (n_out / a_out + 1e-3))
    return shuffle, float(ring)


def analyse(seq, n_frames, rng):
    raw, boxes, has_ts = load_raw(C.HDF5_PATH, seq)
    tab = box_table(boxes, has_ts, int(raw["t"][0]))
    if len(tab) < 3:
        return None
    centres = np.c_[(tab[:, 2] + tab[:, 3]) / 2, (tab[:, 4] + tab[:, 5]) / 2]
    pick = np.unique(np.linspace(0, len(tab) - 1, min(n_frames, len(tab))).astype(int))
    t = raw["t"]
    sh = {tf: [] for tf in CANDIDATES}
    rg = {tf: [] for tf in CANDIDATES}
    for k in pick:
        a = np.searchsorted(t, tab[k, 1] - C.FRAME_US, "left")
        b = np.searchsorted(t, tab[k, 1], "right")
        if b - a < MIN_EVENTS:
            continue
        others = np.delete(np.arange(len(tab)), k)
        ctrl = centres[rng.choice(others, min(K_SHUFFLE, len(others)), replace=False)]
        chunk = raw[a:b]
        for tf in CANDIDATES:
            s, r = score_frame(transform_events(chunk, tf), tab[k, 2:6], ctrl)
            sh[tf].append(s); rg[tf].append(r)
    n = len(sh["none"])
    if n == 0:
        return None
    S = np.array([sh[tf] for tf in CANDIDATES])          # (4, n)
    R = np.array([rg[tf] for tf in CANDIDATES])
    mean_s, mean_r = S.mean(1), R.mean(1)
    win_s, win_r = CANDIDATES[int(np.argmax(mean_s))], CANDIDATES[int(np.argmax(mean_r))]
    frame_win_s = np.bincount(np.argmax(S, 0), minlength=4) / n
    frame_win_r = np.bincount(np.argmax(R, 0), minlength=4) / n
    off_centre = np.median(np.abs(centres - [(C.SENSOR_W - 1) / 2, (C.SENSOR_H - 1) / 2]), 0)
    return ({
        "video_path": seq, "frames_scored": int(n), "valid_boxes": int(len(tab)),
        "box_median_offset_from_centre_px": {"x": round(float(off_centre[0]), 1),
                                             "y": round(float(off_centre[1]), 1)},
        "shuffle_mean": {tf: round(float(v), 4) for tf, v in zip(CANDIDATES, mean_s)},
        "ring_mean": {tf: round(float(v), 4) for tf, v in zip(CANDIDATES, mean_r)},
        "shuffle_frame_win_pct": {tf: round(100 * float(v), 1) for tf, v in zip(CANDIDATES, frame_win_s)},
        "ring_frame_win_pct": {tf: round(100 * float(v), 1) for tf, v in zip(CANDIDATES, frame_win_r)},
        "winner_shuffle": win_s, "winner_ring": win_r,
        "winner": win_s if win_s == win_r else "disagree",
        "shuffle_margin": round(float(np.sort(mean_s)[-1] - np.sort(mean_s)[-2]), 4),
        "ring_margin": round(float(np.sort(mean_r)[-1] - np.sort(mean_r)[-2]), 4),
        "_S": S, "_R": R,
    }
    | classify(S, R))


ALPHA = 0.01


def _p_greater(a, b):
    """One-sided paired Wilcoxon p that a > b."""
    from scipy.stats import wilcoxon
    d = a - b
    if not np.any(d != 0):
        return 1.0
    return float(wilcoxon(d, alternative="greater").pvalue)


def classify(S, R):
    fy = CANDIDATES.index("flip_y")
    rivals = [i for i in range(len(CANDIDATES)) if i != fy]
    p_fy = {CANDIDATES[i]: (round(_p_greater(S[fy], S[i]), 6), round(_p_greater(R[fy], R[i]), 6)) for i in rivals}
    p_rv = {CANDIDATES[i]: (round(_p_greater(S[i], S[fy]), 6), round(_p_greater(R[i], R[fy]), 6)) for i in rivals}
    if all(max(v) < ALPHA for v in p_fy.values()):
        verdict = "flip_y_significant"
    elif any(max(v) < ALPHA for v in p_rv.values()):
        verdict = "against_flip_y"
    else:
        verdict = "inconclusive"
    return {"p_flip_y_better(shuffle,ring)": p_fy, "p_rival_better(shuffle,ring)": p_rv,
            "verdict": verdict}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=200, help="frames sampled per sequence")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--all-sequences", action="store_true",
                    help="also test the 18 sequences without a HIL CSV")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(C.SEED)

    seqs = [s for s in list_sequences(C.HDF5_PATH)
            if args.all_sequences or find_csv(C.RAW_CSV_DIR, s)]
    res = []
    hdr = f"{'sequence':<36}{'n':>5} " + " ".join(f"{tf:>8}" for tf in CANDIDATES) + "   | ring: " + \
          " ".join(f"{tf:>7}" for tf in CANDIDATES) + "  winner    verdict"
    print("shuffle score = share of events in box minus share in shuffled boxes (higher = better)")
    print(hdr)
    for seq in seqs:
        r = analyse(seq, args.frames, rng)
        if r is None:
            print(f"{seq:<36} skipped (no usable frames)")
            continue
        res.append(r)
        print(f"{seq:<36}{r['frames_scored']:>5} "
              + " ".join(f"{r['shuffle_mean'][tf]:>8.3f}" for tf in CANDIDATES) + "   |       "
              + " ".join(f"{r['ring_mean'][tf]:>7.2f}" for tf in CANDIDATES) + f"  {r['winner']:<9} {r['verdict']}")

    # pooled: every frame of every sequence, and per-sequence wins
    S = np.concatenate([r["_S"] for r in res], 1)
    R = np.concatenate([r["_R"] for r in res], 1)
    wins = {tf: sum(r["winner"] == tf for r in res) for tf in CANDIDATES + ("disagree",)}
    pooled = {
        "sequences": len(res), "frames": int(S.shape[1]),
        "shuffle_mean": {tf: round(float(v), 4) for tf, v in zip(CANDIDATES, S.mean(1))},
        "ring_mean": {tf: round(float(v), 4) for tf, v in zip(CANDIDATES, R.mean(1))},
        "shuffle_frame_win_pct": {tf: round(100 * float(v), 1)
                                  for tf, v in zip(CANDIDATES, np.bincount(np.argmax(S, 0), minlength=4) / S.shape[1])},
        "ring_frame_win_pct": {tf: round(100 * float(v), 1)
                               for tf, v in zip(CANDIDATES, np.bincount(np.argmax(R, 0), minlength=4) / R.shape[1])},
        "sequence_wins": wins,
    }
    # paired sign test of flip_y vs each rival over sequences (shuffle score)
    from scipy.stats import wilcoxon
    fy = np.array([r["shuffle_mean"]["flip_y"] for r in res])
    pooled["flip_y_vs_rival_wilcoxon_p"] = {}
    for tf in CANDIDATES:
        if tf == "flip_y":
            continue
        d = fy - np.array([r["shuffle_mean"][tf] for r in res])
        pooled["flip_y_vs_rival_wilcoxon_p"][tf] = float(wilcoxon(d).pvalue) if np.any(d != 0) else None
    disagree = [r["video_path"] for r in res if r["winner"] != "flip_y"]
    pooled["sequences_not_won_by_flip_y"] = disagree
    pooled["verdicts"] = {v: [r["video_path"] for r in res if r["verdict"] == v]
                          for v in ("flip_y_significant", "inconclusive", "against_flip_y")}

    print("\nPOOLED over", pooled["frames"], "frames in", pooled["sequences"], "sequences")
    print("  shuffle mean     ", pooled["shuffle_mean"])
    print("  ring mean        ", pooled["ring_mean"])
    print("  frame wins (shuf)", pooled["shuffle_frame_win_pct"])
    print("  sequence winners ", wins)
    print("  Wilcoxon flip_y vs", pooled["flip_y_vs_rival_wilcoxon_p"])
    print("  not won by flip_y:", disagree or "none")
    for v, lst in pooled["verdicts"].items():
        print(f"  {v:<19} {len(lst):>2}: {', '.join(lst) if v != 'flip_y_significant' else ''}")
    if pooled["verdicts"]["against_flip_y"]:
        print("  !! Some sequences favour another transform significantly: review before going on.")

    for r in res:
        r.pop("_S"); r.pop("_R")
    with open(os.path.join(OUT_DIR, "orientation_report.json"), "w") as f:
        json.dump({"candidates": CANDIDATES, "frames_per_sequence": args.frames,
                   "k_shuffle": K_SHUFFLE, "pooled": pooled, "sequences": res}, f, indent=2)
    with open(os.path.join(OUT_DIR, "orientation_table.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sequence", "frames", "box_off_x", "box_off_y"]
                   + [f"shuffle_{tf}" for tf in CANDIDATES] + [f"ring_{tf}" for tf in CANDIDATES]
                   + ["winner_shuffle", "winner_ring", "winner"])
        for r in res:
            w.writerow([r["video_path"], r["frames_scored"], r["box_median_offset_from_centre_px"]["x"],
                        r["box_median_offset_from_centre_px"]["y"]]
                       + [r["shuffle_mean"][tf] for tf in CANDIDATES] + [r["ring_mean"][tf] for tf in CANDIDATES]
                       + [r["winner_shuffle"], r["winner_ring"], r["winner"]])

    if not args.no_figures:
        import check_orientation
        # informative sequences (flip_y significant) whose boxes sit furthest from the
        # centre, where the transforms disagree the most; plus every "against" sequence
        sig = [r for r in res if r["verdict"] == "flip_y_significant"]
        far = sorted(sig, key=lambda r: -(r["box_median_offset_from_centre_px"]["x"]
                                          + r["box_median_offset_from_centre_px"]["y"]))[:4]
        far += [r for r in res if r["verdict"] == "against_flip_y"]
        for r in far:
            path = check_orientation.render(r["video_path"], 3, OUT_DIR)
            print("figure:", path)
    print(f"\nReport: {OUT_DIR}/orientation_report.json")


if __name__ == "__main__":
    main()
