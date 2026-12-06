"""
Benchmark all nine trackers on every sequence that has a fixed label CSV.

Usage:
    python Automated_Evaluator.py                      # all sequences, fold models
    python Automated_Evaluator.py --model foveal_csnn_best.pth   # one model for all
    python Automated_Evaluator.py --only Cehovin/gymnastics --plots

Outputs (in config.RESULTS_DIR):
    <seq>_meta.json     per-tracker metrics for the sequence
    <seq>_frames.npz    per-frame CLE and IoU for every tracker (for statistics)
    <seq>.png           precision/success plot (with --plots)
    run_config.json     settings used for this run
    errors.log          sequences that failed, with the traceback
"""
import argparse
import json
import os
import time
import traceback

import numpy as np

import config as C
from data_utils import (list_sequences, load_raw, transform_events, load_labels, find_csv,
                        load_alignment, frame_slices, box_size, safe_name)
from Trackers import (Tracker_A_PureCCL, Tracker_A2_FovealBias, Tracker_B_MVP6,
                      Tracker_C_Hybrid_SNN, Tracker_D_FusionGate, Tracker_E_KalmanSNN,
                      Tracker_F_SpatialPool, Tracker_F2_SNN_SpatialPool)
from Tracker_G_ShapeAwareMOT import Wrapper_G_ShapeAwareMOT

ROSTER = {
    "A_CCL": (Tracker_A_PureCCL, False),
    "A2_Attn": (Tracker_A2_FovealBias, False),
    "B_MVP6": (Tracker_B_MVP6, False),
    "C_SNN_Fixed": (Tracker_C_Hybrid_SNN, True),
    "D_SNN_Scale": (Tracker_D_FusionGate, True),
    "E_SNN_Kalman": (Tracker_E_KalmanSNN, True),
    "F_Pure_Pool": (Tracker_F_SpatialPool, False),
    "F2_SNN_Pool": (Tracker_F2_SNN_SpatialPool, True),
    "G_ShapeAware": (Wrapper_G_ShapeAwareMOT, True),
}


def iou(a, b):
    xl, yt = max(a[0], b[0]), max(a[1], b[1])
    xr, yb = min(a[2], b[2]), min(a[3], b[3])
    if xr <= xl or yb <= yt:
        return 0.0
    inter = (xr - xl) * (yb - yt)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def summarise(cle, ious):
    cle = np.asarray(cle, float)
    ious = np.asarray(ious, float)
    ious_v = ious[np.isfinite(ious)]
    out = {"frames": int(len(cle))}
    for th in C.PRECISION_THRESHOLDS:
        out[f"Precision_at_{th}px_pct"] = round(float(np.mean(cle <= th) * 100), 2) if len(cle) else None
    out["Mean_CLE_px"] = round(float(np.mean(cle)), 2) if len(cle) else None
    out["Median_CLE_px"] = round(float(np.median(cle)), 2) if len(cle) else None
    if len(ious_v):
        # FIX: OTB success counts overlap strictly GREATER than the threshold.
        # The old `>=` made the threshold-0 point 100% and added 4.76 to every AUC.
        succ = [np.mean(ious_v > th) * 100 for th in C.IOU_SWEEP]
        out["AUC_Success"] = round(float(np.mean(succ)), 2)
        out["Mean_IoU_pct"] = round(float(np.mean(ious_v) * 100), 2)
        out["iou_frames"] = int(len(ious_v))
    else:
        out["AUC_Success"] = out["Mean_IoU_pct"] = None
        out["iou_frames"] = 0
    return out


def model_for(seq, args):
    if args.model:
        return args.model
    if not os.path.exists(C.FOLDS_JSON):
        raise FileNotFoundError(f"{C.FOLDS_JSON} not found: run training.py, or pass --model")
    with open(C.FOLDS_JSON) as f:
        folds = json.load(f)
    k = folds["sequence_fold"].get(safe_name(seq))
    if k is None:                       # never used in training: any fold model is unseen
        k = sorted(folds["models"])[0]
    return folds["models"][str(k)]


def run_sequence(seq, args, alignment):
    csv_path = find_csv(C.FIXED_CSV_DIR, seq)
    if csv_path is None:
        return None
    raw, boxes, has_ts = load_raw(C.HDF5_PATH, seq)
    tf = alignment.get(safe_name(seq), {}).get("events_transform", C.EVENTS_TRANSFORM)
    max_xy = (int(raw["x"].max()), int(raw["y"].max()))
    ev = transform_events(raw, tf, max_xy)
    rows, zero_rows = load_labels(csv_path)
    valid_rows = [r for r in rows if np.isfinite(r["x"]) and np.isfinite(r["y"])]
    if not valid_rows:
        return None
    # OPE starts at the first scored frame: drop leading unscored rows (missing
    # boxes), so trackers initialised at that frame's GT never see earlier events.
    leading_unscored = rows.index(valid_rows[0])
    rows = rows[leading_unscored:]

    if C.INIT_MODE == "gt":
        sx, sy = valid_rows[0]["x"], valid_rows[0]["y"]
    else:
        t0 = rows[0]["t_us"] - C.FRAME_US
        first = ev[(ev["t"] >= t0) & (ev["t"] < t0 + C.FRAME_US)]
        sx, sy = (float(first["x"].mean()), float(first["y"].mean())) if len(first) else (valid_rows[0]["x"], valid_rows[0]["y"])

    mpath = model_for(seq, args)
    trackers, stats = {}, {}
    for name, (cls, uses_snn) in ROSTER.items():
        kw = {"model_path": mpath} if uses_snn else {}
        trackers[name] = cls(sx, sy, C.SENSOR_W, C.SENSOR_H, **kw)
        stats[name] = {"cle": [], "iou": [], "time_s": 0.0}

    n_events_fed = 0
    t = ev["t"]
    for row, a, b in frame_slices(t, rows, C.FRAME_US):
        chunk = ev[a:b]
        n_events_fed += len(chunk)
        preds = {}
        for name, trk in trackers.items():
            t0 = time.perf_counter()
            preds[name] = trk.process_events(chunk)
            stats[name]["time_s"] += time.perf_counter() - t0
        if row is None or not (np.isfinite(row["x"]) and np.isfinite(row["y"])):
            continue
        gw, gh = box_size(boxes, row["frame"], has_ts)
        gx, gy = row["x"], row["y"]
        gt_box = [gx - gw / 2, gy - gh / 2, gx + gw / 2, gy + gh / 2] if np.isfinite(gw) else None
        for name, (px, py, pw, ph) in preds.items():
            stats[name]["cle"].append(float(np.hypot(px - gx, py - gy)))
            stats[name]["iou"].append(iou([px - pw / 2, py - ph / 2, px + pw / 2, py + ph / 2], gt_box)
                                      if gt_box is not None else np.nan)

    # no-tracking baselines on the same scored frames: stay at the first GT centre, frame centre
    gxy = np.array([(r["x"], r["y"]) for r in valid_rows])
    baselines = {"Stay_at_start": np.hypot(gxy[:, 0] - gxy[0, 0], gxy[:, 1] - gxy[0, 1]),
                 "Frame_centre": np.hypot(gxy[:, 0] - (C.SENSOR_W - 1) / 2, gxy[:, 1] - (C.SENSOR_H - 1) / 2)}

    meta = {"video_path": seq, "csv_path": csv_path, "events_transform": tf,
            "init_mode": C.INIT_MODE, "model_path": mpath,
            "labelled_frames": len(rows), "scored_frames": len(valid_rows),
            "leading_unscored_rows_skipped": leading_unscored,
            "zero_label_rows_ignored": zero_rows, "events_fed": int(n_events_fed),
            "trackers": {}}
    for name, s in stats.items():
        m = summarise(s["cle"], s["iou"])
        m["events_per_s"] = round(n_events_fed / s["time_s"], 1) if s["time_s"] > 0 else None
        trk = trackers[name]
        if hasattr(trk, "snn_stats"):                       # G: all of its engines
            ov, fr = trk.snn_stats()
        else:
            inner = getattr(trk, "snn_tracker", trk if isinstance(trk, Tracker_C_Hybrid_SNN) else None)
            ov, fr = (inner.snn_override_frames, inner.frames) if inner is not None else (0, 0)
        if fr:
            m["SNN_override_rate_pct"] = round(100 * ov / fr, 2)
        if name == "G_ShapeAware":
            m["G_tracks_created"] = len(trk.mot.engines)
        meta["trackers"][name] = m

    base = os.path.join(C.RESULTS_DIR, safe_name(seq))
    with open(base + "_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    np.savez_compressed(base + "_frames.npz",
                        **{f"{n}_cle": np.array(s["cle"]) for n, s in stats.items()},
                        **{f"{n}_iou": np.array(s["iou"]) for n, s in stats.items()},
                        **{f"{n}_cle": v for n, v in baselines.items()})
    if args.plots:
        plot_sequence(seq, {n: (np.array(s["cle"]), np.array(s["iou"])) for n, s in stats.items()},
                      baselines, base + ".png")
    return meta


def plot_sequence(seq, curves, baselines, out_png):
    """Precision / success plot in the shared visuals/ styles.
    curves: {tracker: (cle array, iou array)}; baselines: {name: cle array} (precision only)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from viz_style import TRACKERS, STYLE, SHORT, colour
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 7.0))
    for th in C.PRECISION_THRESHOLDS:
        a1.axvline(th, color="#999999", lw=0.8, zorder=0)
        a1.text(th, 101, f"{th} px", fontsize=7, color="#777777", va="bottom", ha="center", clip_on=False)
    for name in TRACKERS:
        if name not in curves:
            continue
        cle, iv = curves[name]
        iv = iv[np.isfinite(iv)]
        fam, ls, lw = STYLE[name]
        prec = [np.mean(cle <= th) * 100 for th in C.CLE_SWEEP]
        a1.plot(C.CLE_SWEEP, prec, color=colour(name), ls=ls, lw=lw,
                label=f"{SHORT[name]} ({name})  {np.mean(cle <= 20) * 100:.1f} / {np.mean(cle <= 50) * 100:.1f}")
        if len(iv):
            succ = [np.mean(iv > th) * 100 for th in C.IOU_SWEEP]
            a2.plot(C.IOU_SWEEP, succ, color=colour(name), ls=ls, lw=lw,
                    label=f"{SHORT[name]} ({name})  AUC {np.mean(succ):.1f}")
    for name, cle, col, dash in (("Stay_at_start", baselines.get("Stay_at_start"), "#555555", (6, 3)),
                                 ("Frame_centre", baselines.get("Frame_centre"), "#aaaaaa", (6, 3))):
        if cle is None or not len(cle):
            continue
        prec = [np.mean(cle <= th) * 100 for th in C.CLE_SWEEP]
        a1.plot(C.CLE_SWEEP, prec, color=col, ls=(0, dash), lw=1.6,
                label=f"{name.replace('_', ' ')} (no tracking)  {np.mean(cle <= 20) * 100:.1f} / "
                      f"{np.mean(cle <= 50) * 100:.1f}")
    n = len(next(iter(curves.values()))[0]) if curves else 0
    a1.set_title(f"Precision: {seq} ({n} scored frames)", pad=16)
    a1.set( xlabel="Centre error threshold (px)",
           ylabel="Frames within threshold (%)", xlim=(0, 100), ylim=(0, 100))
    a2.set_title("Success (IoU > threshold)", pad=16)
    a2.set(xlabel="Overlap threshold (IoU)", ylabel="Frames (%)",
           xlim=(0, 1), ylim=(0, 100))
    for a in (a1, a2):
        a.grid(ls=":", alpha=0.5)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    a1.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False,
              title="tracker   P@20 / P@50 (%)", title_fontsize=7)
    a2.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False,
              title="tracker   AUC", title_fontsize=7)
    fig.tight_layout(); fig.savefig(out_png, dpi=200); plt.close(fig)


def replot(results_dir=None):
    """Redraw every <seq>.png from the saved <seq>_frames.npz (no tracking is re-run)."""
    import glob as _glob
    results_dir = results_dir or C.RESULTS_DIR
    from viz_style import TRACKERS
    n = 0
    for npz in sorted(_glob.glob(os.path.join(results_dir, "*_frames.npz"))):
        meta = json.load(open(npz.replace("_frames.npz", "_meta.json")))
        d = np.load(npz)
        curves = {t: (d[f"{t}_cle"], d[f"{t}_iou"]) for t in TRACKERS if f"{t}_cle" in d}
        if "Stay_at_start_cle" in d:
            base = {k: d[f"{k}_cle"] for k in ("Stay_at_start", "Frame_centre")}
        else:                                   # older runs: recompute from the labels used
            rows, _ = load_labels(meta["csv_path"])
            g = np.array([(r["x"], r["y"]) for r in rows if np.isfinite(r["x"]) and np.isfinite(r["y"])])
            base = {"Stay_at_start": np.hypot(g[:, 0] - g[0, 0], g[:, 1] - g[0, 1]),
                    "Frame_centre": np.hypot(g[:, 0] - (C.SENSOR_W - 1) / 2, g[:, 1] - (C.SENSOR_H - 1) / 2)}
            assert len(base["Stay_at_start"]) == len(curves["A_CCL"][0]), npz
        plot_sequence(meta["video_path"], curves, base, npz.replace("_frames.npz", ".png"))
        n += 1
    print(f"Redrew {n} plots in {results_dir}/")


def _worker(job):
    """Run one sequence in a worker process; returns (seq, summary line or None, error or None)."""
    seq, args, alignment = job
    import torch
    torch.set_num_threads(1)
    try:
        meta = run_sequence(seq, args, alignment)
        if meta is None:
            return seq, None, None
        g, a = meta["trackers"]["G_ShapeAware"], meta["trackers"]["A_CCL"]
        return seq, (f"{seq}: frames={meta['scored_frames']}  A P@50={a['Precision_at_50px_pct']}  "
                     f"G P@50={g['Precision_at_50px_pct']}"), None
    except Exception:
        return seq, None, traceback.format_exc()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="one CSNN .pth for every sequence (default: fold models)")
    ap.add_argument("--only", nargs="*", help="sequence paths to run (default: all with labels)")
    ap.add_argument("--plots", action="store_true", help="save per-sequence plots")
    ap.add_argument("--jobs", type=int, default=1, help="sequences run in parallel (one process each)")
    ap.add_argument("--replot", action="store_true", help="only redraw the per-sequence plots from saved results")
    args = ap.parse_args()
    if args.replot:
        replot()
        return

    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    alignment = load_alignment()
    if not alignment:
        raise SystemExit("No alignment report found: run verify_alignment.py first "
                         "(it also writes the corrected label CSVs).")
    with open(os.path.join(C.RESULTS_DIR, "run_config.json"), "w") as f:
        json.dump({k: getattr(C, k) for k in dir(C) if k.isupper()}, f, indent=2, default=str)

    seqs = args.only or list_sequences(C.HDF5_PATH)
    seqs = [q for q in seqs if find_csv(C.FIXED_CSV_DIR, q)]
    done, failed = 0, 0
    jobs = [(q, args, alignment) for q in seqs]
    if args.jobs > 1:
        import multiprocessing as mp
        pool = mp.get_context("spawn").Pool(args.jobs)
        results = pool.imap_unordered(_worker, jobs)
    else:
        results = map(_worker, jobs)
    for seq, line, err in results:
        if err:
            failed += 1
            with open(os.path.join(C.RESULTS_DIR, "errors.log"), "a") as f:
                f.write(f"\n=== {seq} ===\n{err}")
            print(f"ERROR {seq} (see errors.log)", flush=True)
        elif line:
            done += 1
            print(f"[{done}/{len(seqs)}] {line}", flush=True)
    if args.jobs > 1:
        pool.close(); pool.join()
    print(f"\nDone: {done} sequences, {failed} failed. Results in {C.RESULTS_DIR}/")


if __name__ == "__main__":
    main()
