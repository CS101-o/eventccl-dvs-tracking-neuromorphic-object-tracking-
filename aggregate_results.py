"""
Aggregate benchmark results into tables, statistics and figures.

Replaces NormalDistributionGraphs.py (which plotted Gaussian curves from the
mean/SD, not the data) and Table_gen.py (which read Benchmark_Results_old).

Writes to <RESULTS_DIR>/summary/:
  per_sequence.csv          every metric, every tracker, every sequence
  overall.csv / overall.tex mean +- SD, median, P@20, P@50, AUC, IoU, events/s
  paired_tests.csv / .tex   Wilcoxon signed-rank vs A_CCL and vs G (Holm-corrected),
                            win/tie/loss on per-sequence mean CLE (tie: |diff| < 1 px)
  per_sequence_p50.tex      long table of P@50 per sequence (appendix)
  ecdf_cle.png              empirical CDF of per-sequence mean CLE
  box_cle.png, box_p50.png  per-sequence distributions
  pooled_precision.png      precision curve pooled over all scored frames

Usage: python aggregate_results.py
"""
import glob
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import config as C

ORDER = ["A_CCL", "A2_Attn", "B_MVP6", "C_SNN_Fixed", "D_SNN_Scale",
         "E_SNN_Kalman", "F_Pure_Pool", "F2_SNN_Pool", "G_ShapeAware"]


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def load():
    rows, frames = [], {}
    for path in sorted(glob.glob(os.path.join(C.RESULTS_DIR, "*_meta.json"))):
        with open(path) as f:
            m = json.load(f)
        seq = m["video_path"]
        for trk, s in m["trackers"].items():
            rows.append({"sequence": seq, "tracker": trk, "scored_frames": m["scored_frames"], **s})
        npz = path.replace("_meta.json", "_frames.npz")
        if os.path.exists(npz):
            frames[seq] = dict(np.load(npz))
    if not rows:
        raise SystemExit(f"No *_meta.json in {C.RESULTS_DIR}; run Automated_Evaluator.py first.")
    return pd.DataFrame(rows), frames


def paired(df, metric, ref):
    piv = df.pivot(index="sequence", columns="tracker", values=metric)
    out = []
    for trk in ORDER:
        if trk == ref or trk not in piv:
            continue
        d = (piv[trk] - piv[ref]).dropna()
        if len(d) < 5 or np.allclose(d, 0):
            p = np.nan
        else:
            p = wilcoxon(d, zero_method="wilcox").pvalue
        lower_better = "CLE" in metric
        better = (d < -1).sum() if lower_better else (d > 1).sum()
        worse = (d > 1).sum() if lower_better else (d < -1).sum()
        out.append({"tracker": trk, "vs": ref, "metric": metric, "n": len(d),
                    "median_diff": round(float(d.median()), 2), "p_raw": p,
                    "win": int(better), "tie": int(len(d) - better - worse), "loss": int(worse)})
    res = pd.DataFrame(out)
    if len(res):
        mask = res["p_raw"].notna()
        res.loc[mask, "p_holm"] = holm(res.loc[mask, "p_raw"])
    return res


def main():
    out = os.path.join(C.RESULTS_DIR, "summary")
    os.makedirs(out, exist_ok=True)
    df, frames = load()
    df["tracker"] = pd.Categorical(df["tracker"], ORDER, ordered=True)
    df.sort_values(["sequence", "tracker"]).to_csv(os.path.join(out, "per_sequence.csv"), index=False)
    n_seq = df["sequence"].nunique()

    # --- overall table ----------------------------------------------------
    g = df.groupby("tracker", observed=True)
    overall = pd.DataFrame({
        "CLE_mean": g["Mean_CLE_px"].mean(), "CLE_sd": g["Mean_CLE_px"].std(ddof=1),
        "CLE_median": g["Mean_CLE_px"].median(),
        "P20_mean": g["Precision_at_20px_pct"].mean(), "P50_mean": g["Precision_at_50px_pct"].mean(),
        "AUC_mean": g["AUC_Success"].mean(), "IoU_mean": g["Mean_IoU_pct"].mean(),
        "events_per_s_median": g["events_per_s"].median(),
    }).round(2)
    if "SNN_override_rate_pct" in df:
        overall["SNN_override_pct"] = g["SNN_override_rate_pct"].mean().round(2)
    overall.to_csv(os.path.join(out, "overall.csv"))

    def bold_best(col, lower):
        best = overall[col].min() if lower else overall[col].max()
        return [f"\\textbf{{{v:.1f}}}" if np.isclose(v, best) else f"{v:.1f}" for v in overall[col]]
    tex = overall.copy()
    tex["CLE (px)"] = [f"{m:.1f} $\\pm$ {s:.1f}" for m, s in zip(overall["CLE_mean"], overall["CLE_sd"])]
    tex["Median CLE"] = bold_best("CLE_median", True)
    tex["P@20 (\\%)"] = bold_best("P20_mean", False)
    tex["P@50 (\\%)"] = bold_best("P50_mean", False)
    tex["AUC"] = bold_best("AUC_mean", False)
    tex["Events/s"] = [f"{v:,.0f}" for v in overall["events_per_s_median"]]
    tex = tex[["CLE (px)", "Median CLE", "P@20 (\\%)", "P@50 (\\%)", "AUC", "Events/s"]]
    tex.index = [i.replace("_", "\\_") for i in tex.index]
    with open(os.path.join(out, "overall.tex"), "w") as f:
        f.write(tex.to_latex(escape=False, caption=f"Results over {n_seq} sequences "
                             f"(per-sequence means; best in bold).", label="tab:overall"))

    # --- paired tests ------------------------------------------------------
    tests = pd.concat([paired(df, "Mean_CLE_px", "A_CCL"), paired(df, "Mean_CLE_px", "G_ShapeAware"),
                       paired(df, "Precision_at_50px_pct", "A_CCL")], ignore_index=True)
    tests.to_csv(os.path.join(out, "paired_tests.csv"), index=False)
    t2 = tests[tests["metric"] == "Mean_CLE_px"].copy()
    t2["p (Holm)"] = [("$<$0.001" if p < 1e-3 else f"{p:.3f}") if pd.notna(p) else "--" for p in t2["p_holm"]]
    t2["W/T/L"] = [f"{w}/{t}/{l}" for w, t, l in zip(t2["win"], t2["tie"], t2["loss"])]
    t2 = t2[["tracker", "vs", "median_diff", "p (Holm)", "W/T/L"]]
    t2["tracker"] = t2["tracker"].str.replace("_", "\\_"); t2["vs"] = t2["vs"].str.replace("_", "\\_")
    with open(os.path.join(out, "paired_tests.tex"), "w") as f:
        f.write(t2.to_latex(index=False, escape=False, caption="Paired Wilcoxon signed-rank tests on "
                            "per-sequence mean CLE (negative median difference = lower error than the "
                            "reference). W/T/L: sequences better / within 1 px / worse.",
                            label="tab:paired"))

    # --- appendix table ----------------------------------------------------
    p50 = df.pivot(index="sequence", columns="tracker", values="Precision_at_50px_pct")[ORDER]
    p50.columns = [c.split("_")[0] for c in p50.columns]
    p50.index = [i.replace("_", "\\_") for i in p50.index]
    with open(os.path.join(out, "per_sequence_p50.tex"), "w") as f:
        f.write(p50.round(1).to_latex(longtable=True, escape=False,
                caption="Precision at 50 px per sequence (\\%).", label="tab:perseq"))

    # --- figures -----------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    piv = df.pivot(index="sequence", columns="tracker", values="Mean_CLE_px")[ORDER]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for trk in ORDER:
        v = np.sort(piv[trk].dropna().values)
        ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", lw=2.6 if trk.startswith("G") else 1.4, label=trk)
    ax.set(xlabel="Per-sequence mean CLE (px)", ylabel="Share of sequences", title="Empirical CDF (higher-left is better)")
    ax.grid(ls=":", alpha=.6); ax.legend(fontsize=7); fig.tight_layout()
    fig.savefig(os.path.join(out, "ecdf_cle.png"), dpi=200); plt.close(fig)

    for metric, fname, lab in (("Mean_CLE_px", "box_cle.png", "Per-sequence mean CLE (px)"),
                               ("Precision_at_50px_pct", "box_p50.png", "Precision @ 50 px (%)")):
        pv = df.pivot(index="sequence", columns="tracker", values=metric)[ORDER]
        fig, ax = plt.subplots(figsize=(8, 4.2))
        ax.boxplot([pv[c].dropna() for c in ORDER], showmeans=True)
        ax.set_xticks(range(1, len(ORDER) + 1), [c.split("_")[0] for c in ORDER])
        ax.set(ylabel=lab); ax.grid(ls=":", alpha=.6, axis="y"); fig.tight_layout()
        fig.savefig(os.path.join(out, fname), dpi=200); plt.close(fig)

    if frames:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for trk in ORDER:
            cle = np.concatenate([fr[f"{trk}_cle"] for fr in frames.values() if f"{trk}_cle" in fr])
            ax.plot(C.CLE_SWEEP, [np.mean(cle <= t) * 100 for t in C.CLE_SWEEP],
                    lw=2.6 if trk.startswith("G") else 1.4, label=trk)
        ax.axvline(20, color="k", ls=":", lw=1); ax.axvline(50, color="k", ls=":", lw=1)
        ax.set(xlabel="Location error threshold (px)", ylabel="Frames (%)", xlim=(0, 100), ylim=(0, 100),
               title="Precision pooled over all scored frames")
        ax.grid(ls=":", alpha=.6); ax.legend(fontsize=7); fig.tight_layout()
        fig.savefig(os.path.join(out, "pooled_precision.png"), dpi=200); plt.close(fig)

    print(overall.to_string())
    print("\n", tests[tests["metric"] == "Mean_CLE_px"].to_string(index=False))
    print(f"\nSummary written to {out}/")


if __name__ == "__main__":
    main()
