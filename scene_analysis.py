"""
scene_analysis.py - why do different sequences favour different trackers?

Reads Benchmark_Results_v2/*_meta.json and *_frames.npz (per-frame CLE/IoU),
CSVs_fixed labels and the HDF5 events, then:

  1. Baselines per sequence (stay-at-start, frame-centre) on the same scored frames.
  2. Scene attributes per sequence:
       GT-derived (describe the sequence, NOT usable online):
         motion_px      mean distance of the target from its start (= stay-at-start CLE)
         speed_px       median per-frame target displacement
         speed_p90_px   90th-percentile per-frame displacement (abrupt motion)
         offcentre_px   mean distance of the target from the frame centre
         size_px        median sqrt(w*h) of the GT box
         target_frac    median share of a frame's events inside the GT box (1 - clutter)
       Deployable (computable by a tracker at run time, no GT after frame 0):
         log_ev_rate    log10 events per second
         active_frac    median share of the 240x180 pixels active per frame
         init_size_px   sqrt(w*h) of the initial box
         init_frac      share of events inside the initial box over the first 10 frames
  3. Rankings: win/tie/loss with a margin, Friedman test, average ranks,
     Nemenyi critical difference + CD diagram, rank heatmap sorted by motion.
  4. Oracle bounds: best tracker per sequence, best tracker per frame.
  5. Moving vs near-static subsets: every tracker vs stay-at-start, G vs A.
  6. Spearman correlation of each attribute with each tracker's CLE relative to A
     and relative to stay-at-start (Holm-corrected).
  7. Leave-one-sequence-out tracker selection from deployable attributes (kNN):
     a feasibility check for "pick the tracker from cheap event statistics".

Usage:  python scene_analysis.py [--out analysis] [--margin 5] [--moving-px 30]
Outputs: <out>/scene_analysis.md, scene_table.csv, cd_diagram.png,
         rank_heatmap.png, oracle.png, attributes_vs_gain.png
"""
import argparse
import csv
import glob
import json
import math
import os

import warnings

import numpy as np
from scipy import stats

warnings.filterwarnings("ignore", category=stats.ConstantInputWarning)

import config as C
from data_utils import (load_raw, transform_events, load_labels, find_csv,
                        box_size, safe_name)

TRACKERS = ["A_CCL", "A2_Attn", "B_MVP6", "C_SNN_Fixed", "D_SNN_Scale",
            "E_SNN_Kalman", "F_Pure_Pool", "F2_SNN_Pool", "G_ShapeAware"]
SHORT = {t: t.split("_")[0] for t in TRACKERS}
BASE = ["Stay", "Centre"]
GT_ATTRS = ["motion_px", "speed_px", "speed_p90_px", "offcentre_px", "size_px", "target_frac"]
DEPLOY_ATTRS = ["log_ev_rate", "active_frac", "init_size_px", "init_frac"]
# Nemenyi q_0.05 (Demsar 2006), indexed by number of methods k
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949,
       8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268}


def holm(pvals):
    p = np.nan_to_num(np.asarray(pvals, float), nan=1.0)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def metrics(cle):
    cle = np.asarray(cle, float)
    return {"cle": float(cle.mean()), "p20": float(np.mean(cle <= 20) * 100),
            "p50": float(np.mean(cle <= 50) * 100)}


# ----------------------------------------------------------------------------- per sequence
def analyse_sequence(meta_path):
    with open(meta_path) as f:
        meta = json.load(f)
    seq = meta["video_path"]
    npz_path = meta_path.replace("_meta.json", "_frames.npz")
    if not os.path.exists(npz_path):
        print(f"  skip {seq}: no {os.path.basename(npz_path)}")
        return None
    fr = np.load(npz_path)
    csv_path = find_csv(C.FIXED_CSV_DIR, seq)
    rows, _ = load_labels(csv_path)
    valid = [r for r in rows if np.isfinite(r["x"]) and np.isfinite(r["y"])]
    gx = np.array([r["x"] for r in valid]); gy = np.array([r["y"] for r in valid])

    out = {"seq": seq, "frames": len(valid), "frame_cle": {}}
    for t in TRACKERS:
        key = f"{t}_cle"
        if key in fr.files:
            c = fr[key]
            if len(c) != len(valid):
                raise ValueError(f"{seq}: {key} has {len(c)} frames, labels have {len(valid)}")
            out["frame_cle"][t] = c
            out[t] = metrics(c)
            out[t]["auc"] = meta["trackers"][t].get("AUC_Success")

    # baselines on exactly the scored frames
    stay = np.hypot(gx - gx[0], gy - gy[0])
    cx, cy = (C.SENSOR_W - 1) / 2, (C.SENSOR_H - 1) / 2
    centre = np.hypot(gx - cx, gy - cy)
    out["frame_cle"]["Stay"], out["frame_cle"]["Centre"] = stay, centre
    out["Stay"], out["Centre"] = metrics(stay), metrics(centre)

    # GT-derived attributes
    step = np.hypot(np.diff(gx), np.diff(gy)) if len(gx) > 1 else np.array([0.0])
    raw, boxes, has_ts = load_raw(C.HDF5_PATH, seq)
    tf = meta.get("events_transform", C.EVENTS_TRANSFORM)
    ev = transform_events(raw, tf, (int(raw["x"].max()), int(raw["y"].max())))
    order = np.argsort(ev["t"], kind="stable")
    ev = ev[order]
    sizes = np.array([box_size(boxes, r["frame"], has_ts) for r in valid], float)
    side = np.sqrt(np.clip(sizes[:, 0] * sizes[:, 1], 1, None))

    t_all = ev["t"]
    fracs, actives, n_in_window = [], [], 0
    init_in, init_tot = 0, 0
    w0, h0 = sizes[0] if np.all(np.isfinite(sizes[0])) else (np.nanmedian(sizes[:, 0]), np.nanmedian(sizes[:, 1]))
    for i, r in enumerate(valid):
        a = np.searchsorted(t_all, r["t_us"] - C.FRAME_US, side="right")
        b = np.searchsorted(t_all, r["t_us"], side="right")
        e = ev[a:b]
        n_in_window += len(e)
        if len(e) == 0:
            continue
        actives.append(len(np.unique(e["y"].astype(np.int64) * C.SENSOR_W + e["x"])) / (C.SENSOR_W * C.SENSOR_H))
        w, h = sizes[i]
        if np.isfinite(w):
            inside = (np.abs(e["x"] - r["x"]) <= w / 2) & (np.abs(e["y"] - r["y"]) <= h / 2)
            fracs.append(inside.mean())
        if i < 10:
            inside0 = (np.abs(e["x"] - gx[0]) <= w0 / 2) & (np.abs(e["y"] - gy[0]) <= h0 / 2)
            init_in += int(inside0.sum()); init_tot += len(e)
    span_s = max((valid[-1]["t_us"] - valid[0]["t_us"] + C.FRAME_US) / 1e6, 1e-6)

    out["attrs"] = {
        "motion_px": float(stay.mean()),
        "speed_px": float(np.median(step)),
        "speed_p90_px": float(np.percentile(step, 90)),
        "offcentre_px": float(centre.mean()),
        "size_px": float(np.nanmedian(side)),
        "target_frac": float(np.median(fracs)) if fracs else np.nan,
        "log_ev_rate": float(np.log10(max(n_in_window, 1) / span_s)),
        "active_frac": float(np.median(actives)) if actives else np.nan,
        "init_size_px": float(math.sqrt(max(w0 * h0, 1))),
        "init_frac": init_in / init_tot if init_tot else np.nan,
    }
    return out


# ----------------------------------------------------------------------------- plots
def cd_diagram(names, ranks, cd, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = len(names)
    order = np.argsort(ranks)
    names = [names[i] for i in order]; ranks = np.asarray(ranks)[order]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    lo, hi = 1, k
    ax.set_xlim(lo - 0.3, hi + 0.3); ax.set_ylim(0, 1); ax.axis("off")
    ax.hlines(0.8, lo, hi, color="k", lw=1)
    for r in range(lo, hi + 1):
        ax.vlines(r, 0.8, 0.83, color="k", lw=1)
        ax.text(r, 0.86, str(r), ha="center", fontsize=9)
    ax.hlines(0.96, lo, lo + cd, color="k", lw=2)
    ax.text(lo + cd / 2, 0.98, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=9)
    half = (k + 1) // 2
    for i, (n, r) in enumerate(zip(names, ranks)):
        left = i < half
        y = 0.7 - 0.08 * (i if left else k - 1 - i)
        xt = lo - 0.25 if left else hi + 0.25
        ax.plot([r, r, xt], [0.8, y, y], color="0.3", lw=0.8)
        ax.text(xt, y, f"{n} ({r:.2f})", ha="right" if left else "left", va="center", fontsize=9)
    # cliques: maximal runs whose rank spread < CD
    cliques, j = [], 0
    for i in range(k):
        j = max(j, i)
        while j + 1 < k and ranks[j + 1] - ranks[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in cliques):
            cliques.append((i, j))
    for n, (a, b) in enumerate(cliques):
        y = 0.76 - 0.03 * n
        ax.hlines(y, ranks[a] - 0.03, ranks[b] + 0.03, color="#d62728", lw=3)
    fig.text(0.5, 0.02, "Average rank by mean CLE across sequences (1 = best). "
             "Red bars join methods not significantly different (Nemenyi, 0.05).",
             ha="center", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def rank_heatmap(res, cols, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = sorted(res, key=lambda r: r["attrs"]["motion_px"])
    M = np.array([[r[c]["cle"] for c in cols] for r in res])
    R = stats.rankdata(M, axis=1)
    fig, ax = plt.subplots(figsize=(1.0 + 0.7 * len(cols), 0.24 * len(res) + 1.5))
    im = ax.imshow(R, cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([SHORT.get(c, c) for c in cols])
    ax.set_yticks(range(len(res)))
    ax.set_yticklabels([f"{r['seq']}  ({r['attrs']['motion_px']:.0f}px)" for r in res], fontsize=7)
    for i in range(len(res)):
        for j in range(len(cols)):
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=6,
                    color="w" if R[i, j] > len(cols) / 2 else "k")
    ax.set_title("Rank per sequence (1 = lowest mean CLE; numbers = mean CLE px)\n"
                 "rows sorted by how far the target moves from its start", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.03, label="rank")
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def oracle_plot(labels, values, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(labels) + 1))
    y = np.arange(len(labels))
    colors = ["#888888" if l.startswith(("Stay", "Centre")) else
              "#d62728" if "oracle" in l or "selected" in l else "#1f77b4" for l in labels]
    ax.barh(y, values, color=colors)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8); ax.invert_yaxis()
    for yi, v in zip(y, values):
        ax.text(v + 0.5, yi, f"{v:.1f}", va="center", fontsize=8)
    ax.set_xlabel("mean CLE over sequences (px, lower is better)")
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def gain_scatter(res, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    attrs = GT_ATTRS + DEPLOY_ATTRS
    fig, axes = plt.subplots(2, 5, figsize=(16, 6.5))
    gain = np.array([r["G_ShapeAware"]["cle"] - r["A_CCL"]["cle"] for r in res])
    for ax, a in zip(axes.flat, attrs):
        x = np.array([r["attrs"][a] for r in res])
        ok = np.isfinite(x)
        ax.scatter(x[ok], gain[ok], s=14, c=np.where(gain[ok] < 0, "#2ca02c", "#d62728"))
        ax.axhline(0, color="0.5", lw=0.8)
        rho, p = stats.spearmanr(x[ok], gain[ok]) if ok.sum() > 3 else (np.nan, np.nan)
        ax.set_title(f"{a}\nrho={rho:.2f} p={p:.3f}", fontsize=9)
    axes[0, 0].set_ylabel("G CLE - A CLE (px)\n<0: G better")
    axes[1, 0].set_ylabel("G CLE - A CLE (px)\n<0: G better")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--margin", type=float, default=5.0, help="px; smaller CLE gaps count as ties")
    ap.add_argument("--moving-px", type=float, default=30.0,
                    help="sequences with stay-at-start mean CLE above this are 'moving'")
    ap.add_argument("--knn", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    metas = sorted(glob.glob(os.path.join(C.RESULTS_DIR, "*_meta.json")))
    res = []
    for m in metas:
        print("analysing", os.path.basename(m))
        r = analyse_sequence(m)
        if r is not None:
            res.append(r)
    trk = [t for t in TRACKERS if all(t in r for r in res)]
    # D and E reuse C's centre, so they tie on CLE: keep one for rankings
    rank_trk = [t for t in trk if t not in ("D_SNN_Scale", "E_SNN_Kalman")]
    cols = rank_trk + BASE
    N = len(res)
    L = [f"# Scene analysis ({N} sequences)", "",
         f"Margin for a win: {args.margin} px. 'Moving' = stay-at-start mean CLE > {args.moving_px} px.", ""]

    # ---- sanity: baseline numbers should match the per-sequence plots
    for r in res:
        if r["seq"].endswith("skating2"):
            L += [f"Check: {r['seq']} stay-at-start P@20/P@50 = {r['Stay']['p20']:.1f}/{r['Stay']['p50']:.1f} "
                  "(plot legend says 89.0/100.0).", ""]

    # ---- table
    with open(os.path.join(args.out, "scene_table.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seq", "frames"] + GT_ATTRS + DEPLOY_ATTRS + [f"{c}_cle" for c in trk + BASE]
                   + ["best_tracker", "best_cle"])
        for r in res:
            best = min(rank_trk, key=lambda t: r[t]["cle"])
            w.writerow([r["seq"], r["frames"]] + [round(r["attrs"][a], 4) for a in GT_ATTRS + DEPLOY_ATTRS]
                       + [round(r[c]["cle"], 2) for c in trk + BASE] + [best, round(r[best]["cle"], 2)])

    # ---- 1. overall + wins
    M = np.array([[r[c]["cle"] for c in cols] for r in res])
    L += ["## 1. Mean CLE and who wins each sequence", "",
          "| method | mean CLE | median of seq CLE | beats Stay (>margin) | wins outright | wins incl. ties |",
          "|---|---|---|---|---|---|"]
    best_row = M[:, :len(rank_trk)].min(axis=1)
    for j, c in enumerate(cols):
        beats = int(np.sum(M[:, j] < M[:, cols.index("Stay")] - args.margin)) if c != "Stay" else "-"
        outright = int(np.sum([(M[i, j] == best_row[i]) and
                               np.all(np.delete(M[i, :len(rank_trk)], j) > M[i, j] + args.margin)
                               for i in range(N)])) if j < len(rank_trk) else "-"
        ties = int(np.sum(M[:, j] <= best_row + args.margin)) if j < len(rank_trk) else "-"
        L.append(f"| {SHORT.get(c, c)} | {M[:, j].mean():.1f} | {np.median(M[:, j]):.1f} | {beats} | {outright} | {ties} |")
    L.append("")

    # ---- 2. Friedman + Nemenyi
    R = stats.rankdata(M, axis=1)
    avg = R.mean(axis=0)
    fr_stat, fr_p = stats.friedmanchisquare(*[M[:, j] for j in range(len(cols))])
    k = len(cols)
    cd = Q05.get(k, 3.2) * math.sqrt(k * (k + 1) / (6 * N))
    cd_diagram([SHORT.get(c, c) for c in cols], avg, cd, os.path.join(args.out, "cd_diagram.png"))
    rank_heatmap(res, cols, os.path.join(args.out, "rank_heatmap.png"))
    L += ["## 2. Ranks", "", f"Friedman chi2 = {fr_stat:.1f}, p = {fr_p:.2g} (k = {k}, N = {N}); "
          f"Nemenyi CD at 0.05 = {cd:.2f}.", "",
          "| method | average rank |", "|---|---|"]
    L += [f"| {SHORT.get(c, c)} | {avg[j]:.2f} |" for j, c in sorted(enumerate(cols), key=lambda x: avg[x[0]])]
    L += ["", "See cd_diagram.png and rank_heatmap.png.", ""]

    # ---- 3. oracles
    seq_oracle = best_row.mean()
    frame_oracle = np.mean([np.min(np.vstack([r["frame_cle"][t] for t in rank_trk]), axis=0).mean() for r in res])
    seq_oracle_stay = np.minimum(best_row, M[:, cols.index("Stay")]).mean()
    best_single = rank_trk[int(np.argmin(M[:, :len(rank_trk)].mean(axis=0)))]

    # LOO kNN selection on deployable attributes
    X = np.array([[r["attrs"][a] for a in DEPLOY_ATTRS] for r in res], float)
    X = np.where(np.isfinite(X), X, np.nanmedian(X, axis=0))
    picks, picked_cle, single_loo = [], [], []
    T = M[:, :len(rank_trk)]
    for i in range(N):
        tr = np.delete(np.arange(N), i)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        d = np.linalg.norm((X[tr] - mu) / sd - (X[i] - mu) / sd, axis=1)
        nn = tr[np.argsort(d)[:args.knn]]
        j = int(np.argmin(T[nn].mean(axis=0)))
        picks.append(rank_trk[j]); picked_cle.append(T[i, j])
        single_loo.append(T[i, int(np.argmin(T[tr].mean(axis=0)))])
    sel = float(np.mean(picked_cle)); single = float(np.mean(single_loo))
    p_sel = stats.wilcoxon(picked_cle, single_loo).pvalue if np.any(np.array(picked_cle) != np.array(single_loo)) else 1.0

    labels = [SHORT.get(c, c) for c in cols] + ["oracle: best tracker per sequence",
                                                 "oracle: best tracker or Stay per sequence",
                                                 "oracle: best tracker per frame",
                                                 f"selected by {args.knn}-NN on deployable attrs (LOO)"]
    values = list(M.mean(axis=0)) + [seq_oracle, seq_oracle_stay, frame_oracle, sel]
    oracle_plot(labels, values, os.path.join(args.out, "oracle.png"))
    L += ["## 3. How much is left on the table", "",
          f"- Best single tracker: {SHORT[best_single]} at {M[:, cols.index(best_single)].mean():.1f} px.",
          f"- Oracle, best tracker per sequence: {seq_oracle:.1f} px.",
          f"- Oracle, best tracker or stay-at-start per sequence: {seq_oracle_stay:.1f} px.",
          f"- Oracle, best tracker per frame (unreachable lower bound): {frame_oracle:.1f} px.",
          f"- Leave-one-sequence-out {args.knn}-NN selection on deployable attributes: {sel:.1f} px, "
          f"vs best single tracker chosen the same way {single:.1f} px (Wilcoxon p = {p_sel:.3f}).",
          f"- Picks: " + ", ".join(f"{SHORT[p]}x{picks.count(p)}" for p in sorted(set(picks))), "",
          "With 49 sequences this is a feasibility signal, not a result.", ""]

    # ---- 4. moving vs static
    mov = np.array([r["attrs"]["motion_px"] > args.moving_px for r in res])
    L += ["## 4. Moving vs near-static targets", "",
          f"{mov.sum()} moving, {(~mov).sum()} near-static sequences.", "",
          "| method | CLE moving | CLE static | beats Stay on moving | beats Stay on static |", "|---|---|---|---|---|"]
    js = cols.index("Stay")
    for j, c in enumerate(cols):
        bm = int(np.sum(M[mov, j] < M[mov, js] - args.margin)) if c != "Stay" else "-"
        bs = int(np.sum(M[~mov, j] < M[~mov, js] - args.margin)) if c != "Stay" else "-"
        mm = M[mov, j].mean() if mov.any() else np.nan
        ms = M[~mov, j].mean() if (~mov).any() else np.nan
        L.append(f"| {SHORT.get(c, c)} | {mm:.1f} | {ms:.1f} | {bm} | {bs} |")
    ja, jg = cols.index("A_CCL"), cols.index("G_ShapeAware")
    for name, mask in (("moving", mov), ("static", ~mov), ("all", np.ones(N, bool))):
        if mask.sum() >= 6:
            d = M[mask, jg] - M[mask, ja]
            p = stats.wilcoxon(M[mask, jg], M[mask, ja]).pvalue
            L.append(f"\nG vs A on {name} ({mask.sum()}): median diff {np.median(d):+.1f} px, "
                     f"G better on {int(np.sum(d < -args.margin))}, tie {int(np.sum(np.abs(d) <= args.margin))}, "
                     f"worse on {int(np.sum(d > args.margin))}, Wilcoxon p = {p:.3f}")
    L.append("")

    # ---- 5. attribute correlations
    attrs = GT_ATTRS + DEPLOY_ATTRS
    L += ["## 5. Which scene attributes explain the differences (Spearman rho, Holm-adjusted p)", "",
          "Relative to A: rho > 0 means the tracker gets WORSE than A as the attribute grows.", "",
          "| tracker | " + " | ".join(attrs) + " |", "|---|" + "---|" * len(attrs)]
    targets = [(t, "A_CCL") for t in rank_trk if t != "A_CCL"] + [(t, "Stay") for t in rank_trk]
    rows_out, allp = [], []
    for t, ref in targets:
        y = np.array([r[t]["cle"] - r[ref]["cle"] for r in res])
        cells = []
        for a in attrs:
            x = np.array([r["attrs"][a] for r in res]); ok = np.isfinite(x)
            rho, p = stats.spearmanr(x[ok], y[ok])
            cells.append((rho, p)); allp.append(p)
        rows_out.append((t, ref, cells))
    adj = holm(allp); n = 0
    for t, ref, cells in rows_out:
        txt = []
        for rho, _ in cells:
            pa = adj[n]; n += 1
            txt.append("n/a" if not np.isfinite(rho) else f"{rho:+.2f}{'**' if pa < 0.01 else '*' if pa < 0.05 else ''}")
        L.append(f"| {SHORT[t]} vs {SHORT.get(ref, ref)} | " + " | ".join(txt) + " |")
    L += ["", "* Holm p < 0.05, ** < 0.01 across all cells. See attributes_vs_gain.png for G vs A.", ""]
    gain_scatter(res, os.path.join(args.out, "attributes_vs_gain.png"))

    with open(os.path.join(args.out, "scene_analysis.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
