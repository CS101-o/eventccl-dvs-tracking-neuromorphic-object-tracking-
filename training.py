"""
Train the FovealVectorBrain CSNN with a SEQUENCE-LEVEL k-fold split.

Sequences are shuffled once (seeded) and dealt into N_FOLDS folds. For fold k:
  test       = fold k            (never seen; the benchmark uses this model
                                  only for fold-k sequences)
  validation = fold (k+1) % N    (model selection / best epoch)
  train      = all other folds
This replaces the old frame-level random_split, which put neighbouring frames
of the same clip in both train and validation, and trained on every
benchmark sequence.

Usage:
  python training.py --all              # train all folds
  python training.py --fold 2           # train one fold
  python training.py --all --epochs 3   # quick check
Writes models/foveal_csnn_fold{k}.pth and models/folds.json.
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config as C
from SCNNDataset import FovealVectorDataset
from FovealCSNN import FovealVectorBrain


def pick_device():
    # Not MPS: AdaptiveAvgPool2d(15x15 -> 8x8) is not implemented on Apple MPS.
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_folds():
    seqs = sorted(d for d in os.listdir(C.CROPS_DIR) if os.path.isdir(os.path.join(C.CROPS_DIR, d)))
    if len(seqs) < 3:
        raise SystemExit(f"Need at least 3 sequences in {C.CROPS_DIR}; run make_crops.py first.")
    rng = random.Random(C.SEED)
    rng.shuffle(seqs)
    n = min(C.N_FOLDS, len(seqs))
    return {s: i % n for i, s in enumerate(seqs)}, n


def load_or_create_folds():
    os.makedirs(C.MODELS_DIR, exist_ok=True)
    if os.path.exists(C.FOLDS_JSON):
        with open(C.FOLDS_JSON) as f:
            data = json.load(f)
        return data
    seq_fold, n = make_folds()
    data = {"seed": C.SEED, "n_folds": n, "sequence_fold": seq_fold, "models": {}}
    with open(C.FOLDS_JSON, "w") as f:
        json.dump(data, f, indent=2)
    return data


def train_fold(k, data, epochs, batch_size=32, lr=1e-3, workers=2):
    seed_everything(C.SEED + k)
    n = data["n_folds"]
    val_k = (k + 1) % n
    by_fold = {}
    for s, f in data["sequence_fold"].items():
        by_fold.setdefault(f, []).append(s)
    train_seqs = [s for f, ss in by_fold.items() if f not in (k, val_k) for s in ss]
    val_seqs = by_fold.get(val_k, [])
    print(f"\n=== Fold {k}: train {len(train_seqs)} seqs | val {len(val_seqs)} (fold {val_k}) "
          f"| test {len(by_fold.get(k, []))} (fold {k}) ===")

    train_ds = FovealVectorDataset(C.CROPS_DIR, C.FIXED_CSV_DIR, train_seqs, seed=C.SEED, verbose=False, velocity=C.CSNN_VELOCITY)
    val_ds = FovealVectorDataset(C.CROPS_DIR, C.FIXED_CSV_DIR, val_seqs, seed=C.SEED, verbose=False, velocity=C.CSNN_VELOCITY)
    print(f"samples: train {len(train_ds)} | val {len(val_ds)}")
    g = torch.Generator().manual_seed(C.SEED + k)
    tl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=workers, generator=g)
    vl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=workers)

    device = pick_device()
    model = FovealVectorBrain().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.SmoothL1Loss()
    best, history = float("inf"), []
    path = os.path.join(C.MODELS_DIR, f"foveal_csnn_fold{k}.pth")

    for ep in range(epochs):
        t0 = time.time()
        model.train(); tr = 0.0
        for xb, yb, _ in tl:
            xb, yb = xb.to(device), yb.to(device)
            loss = crit(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
            tr += loss.item()
        tr /= max(len(tl), 1)
        model.eval(); va = 0.0
        with torch.no_grad():
            for xb, yb, _ in vl:
                va += crit(model(xb.to(device)), yb.to(device)).item()
        va /= max(len(vl), 1)
        history.append({"epoch": ep + 1, "train_loss": tr, "val_loss": va})
        mark = ""
        if va < best:
            best = va
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, path)
            mark = "  <- saved"
        print(f"epoch {ep + 1}/{epochs}  train {tr:.4f}  val {va:.4f}  ({time.time() - t0:.0f}s){mark}")

    data["models"][str(k)] = path
    data.setdefault("val_fold", {})[str(k)] = val_k
    data.setdefault("history", {})[str(k)] = history
    with open(C.FOLDS_JSON, "w") as f:
        json.dump(data, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    data = load_or_create_folds()
    folds = range(data["n_folds"]) if args.all else [args.fold]
    if folds == [None]:
        raise SystemExit("Pass --all or --fold K")
    for k in folds:
        train_fold(k, data, args.epochs, workers=args.workers)
    print(f"\nModels and folds saved in {C.MODELS_DIR}/")


if __name__ == "__main__":
    main()
