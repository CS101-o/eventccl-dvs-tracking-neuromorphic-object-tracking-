"""
CSNN velocity dataset (fixed).

Changes from the dissertation version:
  * `sequences` restricts loading to a list of sequence folders, so training,
    validation and test can be split BY SEQUENCE (see training.py).
  * Velocity is only taken between CONSECUTIVE labelled frames (frame i and
    i+1). Before, a gap between two clips produced one large false velocity.
  * Rows with missing labels are skipped instead of producing NaN targets.
  * The 80% drop of near-static frames uses a seeded RNG, so the dataset is
    the same on every run.
  * __getitem__ also returns the sequence name (for per-sequence analysis).
  * velocity="backward" (default): the target for the crop of frame i is
    label[i] - label[i-1]. The crop holds the events in the 33 ms BEFORE frame
    i, i.e. the motion from frame i-1 to i, and Tracker C uses the prediction
    as previous centre + v on exactly those events. The old target,
    label[i+1] - label[i] (motion AFTER the events), is velocity="forward".
"""
import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset

from data_utils import load_labels


class FovealVectorDataset(Dataset):
    def __init__(self, snn_root_dir, csv_root_dir, sequences=None, time_steps=4,
                 spatial_size=64, static_keep=0.2, seed=42, verbose=True,
                 velocity="backward"):
        if velocity not in ("backward", "forward"):
            raise ValueError("velocity must be 'backward' or 'forward'")
        self.time_steps = time_steps
        self.spatial_size = spatial_size
        self.samples = []
        rng = random.Random(seed)

        names = sorted(os.listdir(snn_root_dir)) if sequences is None else sorted(sequences)
        for name in names:
            vdir = os.path.join(snn_root_dir, name)
            csv_path = os.path.join(csv_root_dir, f"{name}_Editor_Labels.csv")
            if not os.path.isdir(vdir) or not os.path.exists(csv_path):
                continue
            rows, _ = load_labels(csv_path)
            lab = {r["frame"]: (r["x"], r["y"]) for r in rows
                   if np.isfinite(r["x"]) and np.isfinite(r["y"])}
            n0 = len(self.samples)
            for clip in sorted(os.listdir(vdir)):
                cdir = os.path.join(vdir, clip)
                if not os.path.isdir(cdir):
                    continue
                frames = {int(f.split("_")[1].split(".")[0]): os.path.join(cdir, f)
                          for f in os.listdir(cdir) if f.endswith(".npy")}
                for i in sorted(frames):
                    j = i - 1 if velocity == "backward" else i + 1   # the other frame of the pair
                    if i not in lab or j not in lab:
                        continue
                    a, b = (j, i) if velocity == "backward" else (i, j)
                    vx, vy = lab[b][0] - lab[a][0], lab[b][1] - lab[a][1]
                    if abs(vx) < 0.5 and abs(vy) < 0.5 and rng.random() >= static_keep:
                        continue
                    self.samples.append({"seq": name, "npy": frames[i], "v": (vx, vy)})
            if verbose:
                print(f"  {name}: {len(self.samples) - n0} samples")
        if verbose:
            print(f"Total samples (after balancing): {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        target = torch.clamp(torch.tensor(s["v"], dtype=torch.float32), -15.0, 15.0) / 15.0
        ev = np.load(s["npy"])
        vox = np.zeros((self.time_steps, 2, self.spatial_size, self.spatial_size), dtype=np.float32)
        if len(ev) > 0:
            t_min = ev["t"].min()
            dur = max(ev["t"].max() - t_min, 1)
            bins = np.floor(((ev["t"] - t_min) / dur) * (self.time_steps - 0.001)).astype(int)
            np.add.at(vox, (bins, ev["p"].astype(int), ev["y"].astype(int), ev["x"].astype(int)), 1)
        return torch.from_numpy(np.clip(vox, 0, 1)), target, s["seq"]
