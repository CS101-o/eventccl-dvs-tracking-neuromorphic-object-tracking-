"""
Figures and videos for the dissertation, from the SAME pipeline as the
benchmark: flip_y events, HDF5-box labels (CSVs_fixed), GT-centre start, the
fold model that never trained on the sequence, the same frame slicing.

Stage "run" re-runs the trackers on the 8 showcase sequences, records every
output (cx, cy, w, h), and checks that the CLE it implies is bit-identical to
the benchmark's per-frame CLE (Benchmark_Results_v2/<seq>_frames.npz).

Usage:
  python make_visuals.py                 # everything
  python make_visuals.py --stage run     # or videos | stills | errors | overview | oldnew
Output: visuals/ (see visuals/README.md)
"""
import argparse
import glob
import json
import os
import types

import numpy as np

import config as C
from data_utils import (load_raw, transform_events, load_labels, find_csv, frame_slices,
                        box_size, safe_name)

OUT = "visuals"
DATA = os.path.join(OUT, "data")
OLD_DIR = os.environ.get("DVS_OLD_RESULTS",
                         os.path.expanduser("~/Downloads/Tracker_G_ShapeAwareMOT/Benchmark_Results"))

SHOWCASE = ["PROST/board", "Kwon_VTD/skating2", "Godec/cliff-dive1", "Cehovin/hand",
            "BoBot/Vid_I_person_crossing", "Other/woman", "Other/dudek-face",
            "Godec/mountain-bike"]          # last: largest A - G mean CLE in the benchmark
CROSS_PAIRED = ["Kwon/gym", "Kwon_VTD/skating1"]
DUPLICATE_ROWS = ["Other/dudek-face", "Other/woman", "Thang/person", "Godec/motocross1"]

from viz_style import (TRACKERS, BASELINES, SERIES, SHORT, LIGHT, DARK, STYLE,  # noqa: F401
                        colour, bgr, label)


# =====================================================================
# Stage: run trackers and record outputs
# =====================================================================
def run_sequence(seq):
    import torch
    torch.set_num_threads(1)
    from Automated_Evaluator import ROSTER, model_for
    raw, boxes, has_ts = load_raw(C.HDF5_PATH, seq)
    ev = transform_events(raw, C.EVENTS_TRANSFORM)
    rows, _ = load_labels(find_csv(C.FIXED_CSV_DIR, seq))
    valid = [r for r in rows if np.isfinite(r["x"]) and np.isfinite(r["y"])]
    rows = rows[rows.index(valid[0]):]
    sx, sy = valid[0]["x"], valid[0]["y"]
    mpath = model_for(seq, types.SimpleNamespace(model=None))
    trk = {n: cls(sx, sy, C.SENSOR_W, C.SENSOR_H, **({"model_path": mpath} if snn else {}))
           for n, (cls, snn) in ROSTER.items()}
    out, gt, frame, ab = [], [], [], []
    for r, a, b in frame_slices(ev["t"], rows, C.FRAME_US):
        chunk = ev[a:b]
        out.append([trk[n].process_events(chunk) for n in TRACKERS])
        if r is not None and np.isfinite(r["x"]) and np.isfinite(r["y"]):
            gw, gh = box_size(boxes, r["frame"], has_ts)
            gt.append((r["x"], r["y"], gw, gh))
        else:
            gt.append((np.nan,) * 4)
        frame.append(r["frame"] if r is not None else -1)
        ab.append((a, b))
    out = np.array(out, float)                      # (calls, 9, 4)
    gt = np.array(gt, float)
    w0, h0 = gt[np.isfinite(gt[:, 0])][0, 2:]
    base = np.array([[sx, sy, w0, h0], [(C.SENSOR_W - 1) / 2, (C.SENSOR_H - 1) / 2, w0, h0]])
    out = np.concatenate([out, np.broadcast_to(base, (len(out), 2, 4))], 1)   # (calls, 11, 4)

    # check against the benchmark's per-frame CLE (exact)
    scored = np.isfinite(gt[:, 0])
    bench = np.load(os.path.join(C.RESULTS_DIR, safe_name(seq) + "_frames.npz"))
    match = {}
    for i, n in enumerate(TRACKERS):
        cle = np.hypot(out[scored, i, 0] - gt[scored, 0], out[scored, i, 1] - gt[scored, 1])
        match[n] = bool(np.array_equal(cle, bench[f"{n}_cle"]))
    os.makedirs(DATA, exist_ok=True)
    np.savez_compressed(os.path.join(DATA, safe_name(seq) + ".npz"), out=out, gt=gt,
                        frame=np.array(frame), ab=np.array(ab), model=mpath)
    return match


def stage_run(args):
    report = {}
    for seq in SHOWCASE:
        m = run_sequence(seq)
        report[seq] = m
        print(f"{seq:<30} matches benchmark CLE exactly: {all(m.values())}"
              + ("" if all(m.values()) else f"  {m}"), flush=True)
    with open(os.path.join(DATA, "benchmark_match.json"), "w") as f:
        json.dump(report, f, indent=2)
    if not all(all(m.values()) for m in report.values()):
        raise SystemExit("Re-run differs from the benchmark: stopping.")


def load_run(seq):
    d = np.load(os.path.join(DATA, safe_name(seq) + ".npz"))
    return d["out"], d["gt"], d["frame"], d["ab"]


def cle_series(out, gt):
    return np.hypot(out[:, :, 0] - gt[:, None, 0], out[:, :, 1] - gt[:, None, 1])   # (calls, 11)


# =====================================================================
# Stage: overlay videos (MP4 + 10 s GIF)
# =====================================================================
PANEL_W, PANEL_H, SCALE = C.SENSOR_W * 2, C.SENSOR_H * 2, 2
LEGEND_H = 88          # grid 1080 + 88 = 1168, a multiple of 16 (no encoder resize)


def draw_events(chunk):
    img = np.zeros((C.SENSOR_H, C.SENSOR_W, 3), np.uint8)
    pos = chunk["p"] > 0
    img[chunk["y"][~pos], chunk["x"][~pos]] = (95, 95, 95)
    img[chunk["y"][pos], chunk["x"][pos]] = (170, 170, 170)
    return np.ascontiguousarray(np.repeat(np.repeat(img, SCALE, 0), SCALE, 1))


def draw_box(img, cx, cy, w, h, col, thick, dashed=False):
    import cv2
    if not np.isfinite(cx):
        return
    x0, y0 = int(round((cx - w / 2) * SCALE)), int(round((cy - h / 2) * SCALE))
    x1, y1 = int(round((cx + w / 2) * SCALE)), int(round((cy + h / 2) * SCALE))
    if not dashed:
        cv2.rectangle(img, (x0, y0), (x1, y1), col, thick, cv2.LINE_AA)
        return
    for (ax, ay), (bx, by) in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)),
                               ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        n = max(int(np.hypot(bx - ax, by - ay) // 10), 1)
        for k in range(0, n, 2):
            p = (int(ax + (bx - ax) * k / n), int(ay + (by - ay) * k / n))
            q = (int(ax + (bx - ax) * min(k + 1, n) / n), int(ay + (by - ay) * min(k + 1, n) / n))
            cv2.line(img, p, q, col, thick, cv2.LINE_AA)


def put(img, text, org, col=(235, 235, 235), scale=0.55, thick=1, right=False):
    import cv2
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x = org[0] - tw if right else org[0]
    cv2.rectangle(img, (x - 3, org[1] - th - 4), (x + tw + 3, org[1] + 4), (0, 0, 0), -1)
    cv2.putText(img, text, (x, org[1]), cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick, cv2.LINE_AA)


def legend_bar(width, seq, i, n, frame_no):
    import cv2
    bar = np.full((LEGEND_H, width, 3), 22, np.uint8)
    put(bar, f"{seq}   call {i + 1}/{n}   dataset frame {frame_no if frame_no >= 0 else '-'}",
        (12, 26), scale=0.65)
    x = 12
    items = [("ground truth", DARK["GT"], False)] + [(SHORT[s], colour(s, True), STYLE[s][1] != "-")
                                                    for s in SERIES]
    for name, col, dashed in items:
        draw_box(bar, (x + 14) / SCALE, 58 / SCALE, 24 / SCALE, 16 / SCALE, bgr(col), 2, dashed)
        cv2.putText(bar, name, (x + 32, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
        (tw, _), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        x += 32 + tw + 26
    put(bar, "number in each corner = centre error to ground truth (px); '-' = frame not scored",
        (width - 12, 26), scale=0.5, right=True)
    return bar


def render_frame(seq, ev, out, gt, cle, ab, frame, i):
    chunk = ev[ab[i, 0]:ab[i, 1]]
    base = draw_events(chunk)
    panels = []
    g = gt[i]
    for k, name in enumerate(["Ground truth"] + SERIES):
        p = base.copy()
        draw_box(p, *g, bgr(DARK["GT"]), 2)
        if k == 0:
            put(p, "Ground truth", (8, 22), bgr(DARK["GT"]))
        else:
            s = k - 1
            draw_box(p, *out[i, s], bgr(colour(name, True)), 3 if name == "G_ShapeAware" else 2,
                     dashed=STYLE[name][1] != "-")
            put(p, label(name), (8, 22), bgr(colour(name, True)))
            e = cle[i, s]
            put(p, f"{e:.1f} px" if np.isfinite(e) else "-", (PANEL_W - 8, 22), right=True)
        p[:, -1] = 40; p[-1, :] = 40
        panels.append(p)
    grid = np.vstack([np.hstack(panels[r * 4:(r + 1) * 4]) for r in range(3)])
    return np.vstack([grid, legend_bar(grid.shape[1], seq, i, len(out), frame[i])])


def stage_videos(args):
    import cv2
    import imageio.v2 as imageio
    vdir = os.path.join(OUT, "videos"); os.makedirs(vdir, exist_ok=True)
    for seq in SHOWCASE:
        out, gt, frame, ab = load_run(seq)
        raw, _, _ = load_raw(C.HDF5_PATH, seq)
        ev = transform_events(raw, C.EVENTS_TRANSFORM)
        cle = cle_series(out, gt)
        base = os.path.join(vdir, f"overlay_{safe_name(seq)}")
        w = imageio.get_writer(base + ".mp4", fps=30, codec="libx264", quality=7,
                               pixelformat="yuv420p", macro_block_size=16)
        gif = []
        for i in range(len(out)):
            img = render_frame(seq, ev, out, gt, cle, ab, frame, i)
            w.append_data(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if i < 300 and i % 3 == 0:                 # first 10 s at 10 fps, half size
                small = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
                gif.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        w.close()
        imageio.mimsave(base + "_first10s.gif", gif, duration=100, loop=0)
        print(f"{seq}: {len(out)} frames -> {base}.mp4 (+ GIF {len(gif)} frames)", flush=True)


# =====================================================================
# Stage: still frames (print, light background)
# =====================================================================
def stage_stills(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    sdir = os.path.join(OUT, "stills"); os.makedirs(sdir, exist_ok=True)
    gi = SERIES.index("G_ShapeAware")
    for seq in SHOWCASE:
        out, gt, frame, ab = load_run(seq)
        raw, _, _ = load_raw(C.HDF5_PATH, seq)
        ev = transform_events(raw, C.EVENTS_TRANSFORM)
        cle = cle_series(out, gt)
        scored = np.flatnonzero(np.isfinite(gt[:, 0]))
        picks = [("25 %", scored[int(len(scored) * .25)]), ("50 %", scored[int(len(scored) * .5)]),
                 ("75 %", scored[int(len(scored) * .75)]),
                 ("worst frame for G", scored[int(np.nanargmax(cle[scored, gi]))])]
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.9))
        fig.subplots_adjust(left=0.02, right=0.98, top=0.915, bottom=0.115, wspace=0.05, hspace=0.17)
        for ax, (tag, i) in zip(axes.flat, picks):
            chunk = ev[ab[i, 0]:ab[i, 1]]
            img = np.ones((C.SENSOR_H, C.SENSOR_W))
            img[chunk["y"], chunk["x"]] = np.where(chunk["p"] > 0, 0.55, 0.72)
            ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            gx, gy, gw, gh = gt[i]
            ax.add_patch(plt.Rectangle((gx - gw / 2, gy - gh / 2), gw, gh, fill=False,
                                       ec=LIGHT["GT"], lw=2.4))
            groups = {}
            for s, name in enumerate(SERIES):          # trackers with identical boxes share a label
                key = tuple(np.round(out[i, s], 1))
                groups.setdefault(key, []).append(name)
            placed = []                                # label anchors already used (data px)
            for key, names in groups.items():
                for name in names:
                    cx, cy, w, h = out[i, SERIES.index(name)]
                    fam, ls, lw = STYLE[name]
                    ax.add_patch(plt.Rectangle((cx - w / 2, cy - h / 2), w, h, fill=False,
                                               ec=colour(name), ls=ls, lw=lw * 0.8))
                cx, cy, w, h = key
                tx, ty = np.clip(cx - w / 2, 0, C.SENSOR_W - 24), np.clip(cy - h / 2, 9, C.SENSOR_H) - 1.5
                tw = 5.5 * len("/".join(SHORT[n] for n in names)) + 4
                moved = True
                while moved:                           # push down until clear of earlier labels
                    moved = False
                    for px_, py_, pw_ in placed:
                        if abs(ty - py_) < 9 and tx < px_ + pw_ and px_ < tx + tw:
                            ty = py_ + 9; moved = True
                placed.append((tx, ty, tw))
                ax.text(tx, ty,
                        "/".join(SHORT[n] for n in names), fontsize=6.5, color="#191919",
                        va="bottom", ha="left",
                        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec=colour(names[0]), lw=0.6, alpha=0.85))
            ax.set_xlim(0, C.SENSOR_W - 1); ax.set_ylim(C.SENSOR_H - 1, 0)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{tag}: dataset frame {frame[i]}  (G error {cle[i, gi]:.0f} px, "
                         f"A {cle[i, 0]:.0f} px)", fontsize=8)
        handles = [Line2D([], [], color=LIGHT["GT"], lw=2.4, label="Ground truth")] + \
                  [Line2D([], [], color=colour(n), ls=STYLE[n][1], lw=STYLE[n][2], label=label(n)) for n in SERIES]
        fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=7.5, frameon=False)
        fig.suptitle(f"{seq}: all trackers' boxes (flipped events, dataset boxes)", fontsize=10)
        p = os.path.join(sdir, f"stills_{safe_name(seq)}.png")
        fig.savefig(p, dpi=300); plt.close(fig)
        print("saved", p)


# =====================================================================
# Stage: error over time
# =====================================================================
def stage_errors(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    edir = os.path.join(OUT, "error_over_time"); os.makedirs(edir, exist_ok=True)
    show = ["A_CCL", "F_Pure_Pool", "G_ShapeAware", "Stay_at_start"]
    for seq in SHOWCASE:
        out, gt, frame, ab = load_run(seq)
        cle = cle_series(out, gt)
        x = frame.astype(float)
        fig, ax = plt.subplots(figsize=(7.2, 3.5))
        for name in show:
            s = SERIES.index(name)
            ax.plot(x, cle[:, s], color=colour(name), ls=STYLE[name][1], lw=STYLE[name][2] * 0.8,
                    label=f"{label(name)}: mean {np.nanmean(cle[:, s]):.1f} px")
        for ref in (20, 50):
            ax.axhline(ref, color="#bbbbbb", lw=0.8, ls=":", zorder=0)
            ax.text(1.005, ref, f"{ref} px", transform=ax.get_yaxis_transform(), fontsize=7,
                    color="#888888", va="center")
        ax.set(xlabel="Dataset frame", ylabel="Centre error (px)", title=seq, ylim=(0, None))
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.28))
        fig.tight_layout()
        p = os.path.join(edir, f"error_{safe_name(seq)}.png")
        fig.savefig(p, dpi=300); plt.close(fig)
        print("saved", p)


# =====================================================================
# Stage: overview across all 49 sequences
# =====================================================================
def per_sequence_table():
    import pandas as pd
    df = pd.read_csv(os.path.join(C.RESULTS_DIR, "summary", "per_sequence.csv"))
    piv = df.pivot(index="sequence", columns="tracker", values="Mean_CLE_px")[TRACKERS]
    stay, centre = {}, {}
    for seq in piv.index:
        rows, _ = load_labels(find_csv(C.FIXED_CSV_DIR, seq))
        v = [r for r in rows if np.isfinite(r["x"]) and np.isfinite(r["y"])]
        x = np.array([r["x"] for r in v]); y = np.array([r["y"] for r in v])
        stay[seq] = float(np.mean(np.hypot(x - x[0], y - y[0])))
        centre[seq] = float(np.mean(np.hypot(x - (C.SENSOR_W - 1) / 2, y - (C.SENSOR_H - 1) / 2)))
    piv["Stay_at_start"] = pd.Series(stay)
    piv["Frame_centre"] = pd.Series(centre)
    piv["movement"] = piv["Stay_at_start"]          # mean distance of the target from its start
    return piv


def spread_labels(ax, pts, names, dx=8, min_gap=11, fontsize=6.5):
    """Annotate points with labels to their right, pushed apart vertically (in points)
    so no two overlap; thin leader lines show which point each label belongs to."""
    if not pts:
        return
    fig = ax.figure
    to_pt = 72.0 / fig.dpi
    disp = ax.transData.transform(np.array(pts, float))
    order = np.argsort(-disp[:, 1])
    ys = disp[order, 1] * to_pt
    placed = []
    for y in ys:                                  # top to bottom, keep min_gap apart
        if placed and placed[-1] - y < min_gap:
            y = placed[-1] - min_gap
        placed.append(y)
    for k, idx in enumerate(order):
        off = placed[k] - disp[idx, 1] * to_pt
        ax.annotate(names[idx], pts[idx], xytext=(dx, off), textcoords="offset points",
                    fontsize=fontsize, va="center",
                    arrowprops=dict(arrowstyle="-", color="#888888", lw=0.6, shrinkA=0, shrinkB=3))


def _clean(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def stage_overview(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    odir = os.path.join(OUT, "overview"); os.makedirs(odir, exist_ok=True)
    piv = per_sequence_table().sort_values("movement")
    piv.round(2).to_csv(os.path.join(odir, "per_sequence_mean_cle_with_baselines.csv"))

    # --- heatmap ---------------------------------------------------------------
    blues = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced",
                                                        "#2370cd", "#1757ac", "#0e3d7e"])
    M = piv[SERIES].values
    fig, ax = plt.subplots(figsize=(8.2, 13.5))
    im = ax.imshow(M, cmap=blues, aspect="auto", vmin=0, vmax=np.nanpercentile(M, 98))
    for r in range(M.shape[0]):
        for c in range(M.shape[1]):
            v = M[r, c]
            ax.text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=6,
                    color="white" if v > 0.55 * np.nanpercentile(M, 98) else "#191919")
    ax.set_xticks(range(len(SERIES)), [SHORT[s] for s in SERIES], fontsize=8)
    ax.set_yticks(range(len(piv)), [f"{s}  ({m:.0f})" for s, m in zip(piv.index, piv["movement"])], fontsize=6.5)
    ax.axvline(len(TRACKERS) - 0.5, color="white", lw=3)
    ax.set_title("Mean centre error (px) per sequence and tracker\n"
                 "sequences sorted by target movement (mean distance from its start, px, in brackets)",
                 fontsize=9)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label("Mean centre error (px)", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(odir, "heatmap_mean_cle_by_movement.png"), dpi=300); plt.close(fig)

    # --- scatter: movement vs error - stay (small multiples) -------------------
    fig, axes = plt.subplots(3, 3, figsize=(8.0, 7.6), sharex=True, sharey=True)
    for ax, name in zip(axes.flat, TRACKERS):
        d = piv[name] - piv["Stay_at_start"]
        ax.axhline(0, color="#666666", lw=1)
        ax.scatter(piv["movement"], d, s=14, color=colour(name), alpha=0.85, lw=0)
        ax.set_title(f"{SHORT[name]}: better than standing still in {int((d < 0).sum())}/{len(d)}", fontsize=8)
        ax.grid(ls=":", alpha=0.5); _clean(ax)
    for ax in axes[-1]:
        ax.set_xlabel("Target movement:\nmean distance from start (px)", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("Tracker error − stay-at-start\nerror (px); < 0 = better", fontsize=8)
    fig.suptitle("Does tracking help? Per-sequence mean error relative to standing still", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(odir, "scatter_movement_vs_error_minus_stay.png"), dpi=300); plt.close(fig)

    # --- box plots ---------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    data = [piv[s].dropna().values for s in SERIES]
    bp = ax.boxplot(data, patch_artist=True, showmeans=True, widths=0.6,
                    meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="#191919", markersize=4),
                    medianprops=dict(color="#191919", lw=1.2), flierprops=dict(marker="o", markersize=3))
    for patch, name in zip(bp["boxes"], SERIES):
        patch.set(facecolor=colour(name), alpha=0.35 if STYLE[name][1] != "-" else 0.7,
                  edgecolor=colour(name), lw=1.2, ls=STYLE[name][1])
    ax.axvline(len(TRACKERS) + 0.5, color="#bbbbbb", lw=1)
    ax.set_xticks(range(1, len(SERIES) + 1), [SHORT[s] for s in SERIES])
    ax.set(ylabel="Per-sequence mean centre error (px)",
           title="Per-sequence mean error, 49 sequences (box: quartiles, line: median, ◇: mean)")
    ax.text(len(TRACKERS) + 1.5, ax.get_ylim()[1] * 0.97, "no-tracking\nbaselines", ha="center", va="top",
            fontsize=8, color="#666666")
    ax.grid(ls=":", alpha=0.5, axis="y"); _clean(ax)
    from matplotlib.patches import Patch
    fams = [("A, A2 (EventCCL)", "A"), ("B (MVP6)", "B"), ("C, D, E (CSNN)", "SNN"),
            ("F, F2 (pooled)", "F"), ("G (shape-aware MOT)", "G"), ("baselines", "base")]
    ax.legend(handles=[Patch(facecolor=LIGHT[f], alpha=0.7, label=l) for l, f in fams],
              fontsize=7, frameon=False, ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(odir, "boxplot_mean_cle_with_baselines.png"), dpi=300); plt.close(fig)
    print("saved overview figures in", odir)


# =====================================================================
# Stage: old (published) vs new
# =====================================================================
def stage_oldnew(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    odir = os.path.join(OUT, "old_vs_new"); os.makedirs(odir, exist_ok=True)
    old = {}
    for p in glob.glob(os.path.join(OLD_DIR, "OTB_Benchmark_*_meta.json")):
        m = json.load(open(p))
        old[m["video_path"]] = m
    if not old:
        raise SystemExit(f"No OTB_Benchmark_*_meta.json in {OLD_DIR} (set DVS_OLD_RESULTS)")
    piv = per_sequence_table()
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 6.0))
    rows_out = []
    for ax, name in zip(axes, ["A_CCL", "G_ShapeAware"]):
        xs, ys, kinds = [], [], []
        for seq, m in sorted(old.items()):
            o = m["trackers"][name]["Mean_CLE_px"]
            n = float(piv.loc[seq, name]) if seq in piv.index else np.nan
            kind = "cross" if seq in CROSS_PAIRED else "dup" if seq in DUPLICATE_ROWS else "other"
            xs.append(o); ys.append(n); kinds.append(kind)
            rows_out.append({"sequence": seq, "tracker": name, "old_mean_cle": o, "new_mean_cle": n,
                             "old_csv": m["csv_path"], "mark": kind})
        xs, ys, kinds = np.array(xs), np.array(ys), np.array(kinds)
        lim = max(np.nanmax(xs), np.nanmax(ys)) * 1.05
        ax.plot([0, lim], [0, lim], color="#999999", lw=1, ls="--")
        o = kinds == "other"
        ax.scatter(xs[o], ys[o], s=16, color=colour(name), alpha=0.75, lw=0)
        d = kinds == "dup"
        ax.scatter(xs[d], ys[d], s=48, marker="s", facecolor="none", edgecolor="#191919", lw=1.2)
        c = (kinds == "cross") & np.isfinite(ys)
        ax.scatter(xs[c], ys[c], s=70, marker="X", color="#191919")
        seqs = sorted(old)
        lim_ = max(np.nanmax(xs), np.nanmax(ys)) * 1.05
        ax.set(xlim=(0, lim_), ylim=(0, lim_)); ax.set_aspect("equal")
        marked = [k for k in range(len(seqs)) if kinds[k] != "other"]
        key = []
        for num, k in enumerate(marked, 1):
            if np.isfinite(ys[k]):
                ax.annotate(str(num), (xs[k], ys[k]), xytext=(7, -13) if kinds[k] == "cross" else (6, 5),
                            textcoords="offset points", fontsize=7, fontweight="bold")
                key.append(f"{num}  {seqs[k]}  ({xs[k]:.0f} → {ys[k]:.0f} px)")
            else:                                       # old result only (no labels of its own)
                ax.scatter([xs[k]], [0], s=70, marker="X", color="#191919", clip_on=False, zorder=5)
                ax.annotate(str(num), (xs[k], 0), xytext=(6, 5), textcoords="offset points",
                            fontsize=7, fontweight="bold")
                key.append(f"{num}  {seqs[k]}  ({xs[k]:.0f} px; not re-run: no labels of its own,\n"
                           f"    plotted on the x-axis)")
        ax.text(0.0, -0.17, "\n".join(key), transform=ax.transAxes, ha="left", va="top", fontsize=6.5,
                linespacing=1.35)
        ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="Old published mean CLE (px)",
               ylabel="New mean CLE (px)",
               title=f"{label(name)}: old {np.nanmean(xs):.1f} px (n={len(xs)}) → new "
                     f"{np.nanmean(ys):.1f} px (n={int(np.isfinite(ys).sum())})")
        ax.title.set_fontsize(8.5)
        ax.set_aspect("equal"); ax.grid(ls=":", alpha=0.5); _clean(ax)
    handles = [Line2D([], [], color="#999999", ls="--", label="y = x (no change)"),
               Line2D([], [], marker="o", ls="", color="#666666", label="sequence"),
               Line2D([], [], marker="X", ls="", color="#191919", markersize=8,
                      label="cross-paired with another CSV in the old run"),
               Line2D([], [], marker="s", ls="", markerfacecolor="none", markeredgecolor="#191919",
                      markersize=7, label="duplicate label rows in the old CSV")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=7, frameon=False)
    fig.suptitle("Old (dissertation) vs new (fixed) per-sequence mean centre error", fontsize=10)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.30, wspace=0.25)
    fig.savefig(os.path.join(odir, "old_vs_new_mean_cle_A_G.png"), dpi=300); plt.close(fig)
    import pandas as pd
    pd.DataFrame(rows_out).to_csv(os.path.join(odir, "old_vs_new_mean_cle_A_G.csv"), index=False)
    print("saved", odir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["all", "run", "videos", "stills", "errors", "overview", "oldnew"])
    args = ap.parse_args()
    stages = {"run": stage_run, "videos": stage_videos, "stills": stage_stills, "errors": stage_errors,
              "overview": stage_overview, "oldnew": stage_oldnew}
    for name, fn in stages.items():
        if args.stage in ("all", name):
            fn(args)


if __name__ == "__main__":
    main()
