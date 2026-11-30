"""Data loading for the seen / unseen experiments.

The whole preprocessed dataset is small (~1.1 GB for all 3,260 scans, less for
one split), so each set is kept as tensors on the GPU and batched there. No
DataLoader workers: that keeps CPU RAM low (courses-gpu caps it at 12 GB) and
the GPU busy (IdleBot cancels jobs with low GPU use).

Inputs per sample
  A      RGB                 -> 3 channels
  B, B+  RGB + sensor depth  -> 3 + 1 channels
RGB uses ImageNet mean/std. Depth (metres) is standardised with ONE global
mean/std from the training set, so absolute distance (the depth camera's
advantage) is kept. Labels are standardised per column with training-set stats.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

LABELS = ["cal", "mass", "fat", "carb", "protein"]
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_processed(data_dir):
    d = Path(data_dir)
    index = pd.read_csv(d / "index.csv")
    rgb = np.load(d / "rgb.npy", mmap_mode="r")
    depth = np.load(d / "depth.npy", mmap_mode="r")
    return index, rgb, depth


def rows_for(index, dish_ids):
    pos = dict(zip(index.dish_id, index.row))
    missing = [d for d in dish_ids if d not in pos]
    if missing:
        raise KeyError(f"{len(missing)} split dishes not in processed data, e.g. {missing[:3]}")
    return np.array([pos[d] for d in dish_ids])


class Stats:
    """Normalisation constants, always computed on the training set only."""

    def __init__(self, label_mean, label_std, depth_mean, depth_std):
        self.label_mean = np.asarray(label_mean, dtype=np.float32)
        self.label_std = np.asarray(label_std, dtype=np.float32)
        self.depth_mean = float(depth_mean)
        self.depth_std = float(depth_std)

    @classmethod
    def from_train(cls, index, depth, rows):
        y = index.loc[rows, LABELS].to_numpy(np.float32)
        dm = depth[np.sort(rows)].astype(np.float32) / 10000.0
        return cls(y.mean(0), y.std(0), dm.mean(), dm.std())

    def to_dict(self):
        return {"label_mean": self.label_mean.tolist(), "label_std": self.label_std.tolist(),
                "depth_mean": self.depth_mean, "depth_std": self.depth_std, "labels": LABELS}


class GpuSet:
    """One split held on the device; yields normalised, augmented batches."""

    def __init__(self, index, rgb, depth, rows, stats, use_depth, device):
        order = np.argsort(rows)                       # sorted reads are faster on a memmap
        rows = rows[order]
        self.dish_ids = index.loc[rows, "dish_id"].tolist()
        self.plate_group = index.loc[rows, "plate_group"].to_numpy()
        self.y_raw = index.loc[rows, LABELS].to_numpy(np.float32)
        y = (self.y_raw - stats.label_mean) / stats.label_std
        self.y = torch.from_numpy(y).to(device)
        self.rgb = torch.from_numpy(np.ascontiguousarray(rgb[rows])).to(device)       # N,H,W,3 uint8
        self.use_depth = use_depth
        self.depth = (torch.from_numpy(np.ascontiguousarray(depth[rows]).astype(np.int32))
                      .to(device) if use_depth else None)                                # N,H,W
        self.stats = stats
        self.device = device

    def __len__(self):
        return len(self.dish_ids)

    def _inputs(self, idx, train, crop):
        x = self.rgb[idx].permute(0, 3, 1, 2).float() / 255.0                      # B,3,H,W
        if train:                                                                  # colour jitter, RGB only
            b = x.shape[0]
            bright = 1 + (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.4
            contrast = 1 + (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.4
            mean = x.mean(dim=(1, 2, 3), keepdim=True)
            x = ((x - mean) * contrast + mean) * bright
            x = x.clamp(0, 1)
        x = (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)
        if self.use_depth:
            d = self.depth[idx].float().unsqueeze(1) / 10000.0
            d = (d - self.stats.depth_mean) / self.stats.depth_std
            x = torch.cat([x, d], dim=1)                                           # B,4,H,W
        return _geometry(x, train, crop)

    def batches(self, batch_size, train, crop, generator=None):
        n = len(self)
        order = (torch.randperm(n, generator=generator).to(self.device) if train
                 else torch.arange(n, device=self.device))
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            yield self._inputs(idx, train, crop), self.y[idx], idx


def _geometry(x, train, crop):
    """Same geometric transform for every channel (RGB and depth stay aligned)."""
    _, _, h, w = x.shape
    if not train:
        t, l = (h - crop) // 2, (w - crop) // 2
        return x[:, :, t:t + crop, l:l + crop]
    t = int(torch.randint(0, h - crop + 1, (1,)))
    l = int(torch.randint(0, w - crop + 1, (1,)))
    x = x[:, :, t:t + crop, l:l + crop]
    b = x.shape[0]
    flip_h = torch.rand(b, device=x.device) < 0.5
    flip_v = torch.rand(b, device=x.device) < 0.5
    x = torch.where(flip_h.view(b, 1, 1, 1), x.flip(3), x)
    x = torch.where(flip_v.view(b, 1, 1, 1), x.flip(2), x)
    k = torch.randint(0, 4, (b,), device=x.device)          # overhead view: any 90-degree turn is valid
    out = x.clone()
    for r in (1, 2, 3):
        m = k == r
        if m.any():
            out[m] = torch.rot90(x[m], r, dims=(2, 3))
    return out


def load_split(path, setting):
    """Return dish_id lists (train, val, test) for 'seen' or 'unseen'."""
    sets = json.loads(Path(path).read_text())["sets"]
    return sets[f"train_{setting}"], sets["val"], sets["test"]
