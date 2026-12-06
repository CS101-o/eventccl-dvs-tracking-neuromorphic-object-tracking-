"""
Held-out CSNN velocity accuracy: each fold's model on its OWN test fold only.

Reports per fold and overall: MAE (px) per axis, R^2 per axis, regression
slope (1.0 = no shrinkage), direction accuracy for |v| >= 2 px, and the share
of predictions within 0.5 px of zero. Saves a scatter plot like
SNN_Velocity_Accuracy.png, but on unseen sequences.

Usage: python eval_velocity.py
Writes models/velocity_eval.json and models/velocity_eval.png
"""
import json
import os
import numpy as np
import torch
from torch.utils.data import DataLoader

import config as C
import matplotlib
matplotlib.use("Agg")
from SCNNDataset import FovealVectorDataset
from FovealCSNN import FovealVectorBrain


def metrics(y, p):
    out = {"n": int(len(y))}
    for i, ax in enumerate("xy"):
        e = p[:, i] - y[:, i]
        ss_res, ss_tot = np.sum(e ** 2), np.sum((y[:, i] - y[:, i].mean()) ** 2)
        out[f"MAE_{ax}_px"] = round(float(np.mean(np.abs(e))), 3)
        out[f"MAE_{ax}_px_zero_baseline"] = round(float(np.mean(np.abs(y[:, i]))), 3)   # always predict 0
        out[f"R2_{ax}"] = round(float(1 - ss_res / ss_tot), 3) if ss_tot > 0 else None
        out[f"slope_{ax}"] = round(float(np.polyfit(y[:, i], p[:, i], 1)[0]), 3) if len(y) > 2 else None
    mv = np.linalg.norm(y, axis=1) >= 2
    if mv.any():
        cos = np.sum(y[mv] * p[mv], 1) / (np.linalg.norm(y[mv], axis=1) * np.linalg.norm(p[mv], axis=1) + 1e-9)
        out["direction_acc_pct(|v|>=2px, cos>0)"] = round(float(np.mean(cos > 0) * 100), 2)
        out["direction_acc_pct(|v|>=2px, within 45deg)"] = round(float(np.mean(cos > np.cos(np.pi / 4)) * 100), 2)
    out["near_zero_pred_pct"] = round(float(np.mean(np.linalg.norm(p, axis=1) < 0.5) * 100), 2)
    return out


def main():
    with open(C.FOLDS_JSON) as f:
        data = json.load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    by_fold = {}
    for s, k in data["sequence_fold"].items():
        by_fold.setdefault(k, []).append(s)

    Y, P, res = [], [], {"folds": {}}
    for k_str, path in sorted(data["models"].items()):
        k = int(k_str)
        net = FovealVectorBrain().to(device)
        net.load_state_dict(torch.load(path, map_location=device)); net.eval()
        ds = FovealVectorDataset(C.CROPS_DIR, C.FIXED_CSV_DIR, by_fold.get(k, []),
                                 static_keep=1.0, seed=C.SEED, verbose=False, velocity=C.CSNN_VELOCITY)   # keep ALL test frames
        ys, ps = [], []
        with torch.no_grad():
            for xb, yb, _ in DataLoader(ds, batch_size=64):
                ps.append(net(xb.to(device)).cpu().numpy() * 15.0); ys.append(yb.numpy() * 15.0)
        if not ys:
            continue
        y, p = np.concatenate(ys), np.concatenate(ps)
        res["folds"][k_str] = metrics(y, p)
        Y.append(y); P.append(p)
        print(f"fold {k}: {res['folds'][k_str]}")

    y, p = np.concatenate(Y), np.concatenate(P)
    res["overall"] = metrics(y, p)
    print(f"\nOVERALL (held-out): {res['overall']}")
    with open(os.path.join(C.MODELS_DIR, "velocity_eval.json"), "w") as f:
        json.dump(res, f, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for i, (ax, name) in enumerate(zip(axes, ("x", "y"))):
        ax.scatter(y[:, i], p[:, i], s=8, alpha=.25)
        ax.plot([-15, 15], [-15, 15], "r--", lw=1.5)
        ax.set(title=f"{name}-velocity, held-out sequences (R²={res['overall'][f'R2_{name}']})",
               xlabel="Actual (px/frame)", ylabel="Predicted (px/frame)", xlim=(-16, 16), ylim=(-16, 16))
        ax.grid(ls=":", alpha=.6)
    fig.tight_layout(); fig.savefig(os.path.join(C.MODELS_DIR, "velocity_eval.png"), dpi=200)


if __name__ == "__main__":
    main()
