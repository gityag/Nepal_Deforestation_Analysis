"""Patch datasets, spatially blocked splits and per-band normalisation.

Fixes relative to the original notebook:
  * One dataset class reads the 7-band topo patches (6 inputs + label) and
    selects bands, so 4-band and 6-band models are tested on the SAME patches.
  * Input NoData is no longer filled with -100 (the label ignore index);
    it becomes the band mean, i.e. 0 after normalisation. Only the label
    uses IGNORE_INDEX.
  * Per-band mean/std are computed on the training split only.
  * Train/val/test are split by spatial blocks (default 10 km) with an
    optional buffer, and the split is saved to JSON so every experiment
    and every rerun uses identical patches.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

IGNORE_INDEX = -100
BAND_NAMES = ["B4", "B3", "B2", "B8", "elevation", "slope"]  # topo patch order
CLASS_NAMES = ["Non-Forest", "Forest", "Deforested"]


# --------------------------------------------------------------------------
# Reading patches
# --------------------------------------------------------------------------
def read_patch(path: str | os.PathLike, n_inputs: int = 6, size: int = 64):
    """Return (image float32 [C,H,W] with NaN for NoData, label int64 [H,W])."""
    with rasterio.open(path) as ds:
        arr = ds.read(masked=True).astype("float32")
    data = arr.filled(np.nan)
    _, h, w = data.shape
    if h < size or w < size:
        pad = ((0, 0), (0, max(0, size - h)), (0, max(0, size - w)))
        data = np.pad(data, pad, constant_values=np.nan)
        _, h, w = data.shape
    top, left = (h - size) // 2, (w - size) // 2
    data = data[:, top:top + size, left:left + size]
    image = data[:n_inputs]
    lab = data[n_inputs]
    label = np.where(np.isfinite(lab), lab, IGNORE_INDEX).astype("int64")
    return image, label


def patch_centroid(path: str | os.PathLike) -> tuple[float, float, bool]:
    """Centroid (x, y) of a patch and whether its CRS is geographic."""
    with rasterio.open(path) as ds:
        b = ds.bounds
        geographic = bool(ds.crs and ds.crs.is_geographic) or ds.crs is None
    return (b.left + b.right) / 2, (b.bottom + b.top) / 2, geographic


# --------------------------------------------------------------------------
# Spatial splits
# --------------------------------------------------------------------------
def _distances_km(xy_a: np.ndarray, xy_b: np.ndarray, geographic: bool) -> np.ndarray:
    if geographic:
        lon1, lat1 = np.radians(xy_a[:, 0])[:, None], np.radians(xy_a[:, 1])[:, None]
        lon2, lat2 = np.radians(xy_b[:, 0])[None, :], np.radians(xy_b[:, 1])[None, :]
        h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
        return 2 * 6371.0 * np.arcsin(np.sqrt(h))
    d = xy_a[:, None, :] - xy_b[None, :, :]
    return np.sqrt((d ** 2).sum(-1)) / 1000.0


def make_spatial_split(patch_dir: str | os.PathLike, out_json: str | os.PathLike,
                       block_km: float = 10.0, buffer_km: float = 1.0,
                       fractions=(0.70, 0.15, 0.15), seed: int = 42) -> dict:
    """Assign whole spatial blocks to train/val/test and save the split.

    Blocks are square cells of ``block_km``. Train and val patches closer than
    ``buffer_km`` to any test patch are dropped, so no training patch touches a
    test patch (640 m patches would otherwise overlap across a block edge).
    """
    files = sorted(f for f in os.listdir(patch_dir) if f.endswith(".tif"))
    if not files:
        raise FileNotFoundError(f"No .tif patches in {patch_dir}")
    cents = [patch_centroid(Path(patch_dir) / f) for f in files]
    xy = np.array([(c[0], c[1]) for c in cents])
    geographic = cents[0][2]
    cell = block_km / 111.0 if geographic else block_km * 1000.0
    block_ids = [f"{int(np.floor(x / cell))}_{int(np.floor(y / cell))}" for x, y in xy]

    rng = np.random.default_rng(seed)
    blocks = sorted(set(block_ids))
    rng.shuffle(blocks)
    counts = {b: block_ids.count(b) for b in blocks}
    n, cum, assign = len(files), 0, {}
    cut_train, cut_val = fractions[0] * n, (fractions[0] + fractions[1]) * n
    for b in blocks:
        assign[b] = "train" if cum < cut_train else ("val" if cum < cut_val else "test")
        cum += counts[b]

    split = {"train": [], "val": [], "test": []}
    idx = {"train": [], "val": [], "test": []}
    for i, (f, b) in enumerate(zip(files, block_ids)):
        split[assign[b]].append(f)
        idx[assign[b]].append(i)

    dropped = []
    if buffer_km > 0 and idx["test"]:
        test_xy = xy[idx["test"]]
        for part in ("train", "val"):
            if not idx[part]:
                continue
            dmin = _distances_km(xy[idx[part]], test_xy, geographic).min(1)
            keep = dmin >= buffer_km
            dropped += [f for f, k in zip(split[part], keep) if not k]
            split[part] = [f for f, k in zip(split[part], keep) if k]

    meta = {"block_km": block_km, "buffer_km": buffer_km, "seed": seed,
            "n_blocks": len(blocks), "dropped_by_buffer": dropped,
            "counts": {k: len(v) for k, v in split.items()}}
    out = {"meta": meta, **split}
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def load_split(path: str | os.PathLike) -> dict:
    with open(path) as fh:
        return json.load(fh)


# --------------------------------------------------------------------------
# Normalisation and class weights (training split only)
# --------------------------------------------------------------------------
@dataclass
class BandStats:
    mean: np.ndarray
    std: np.ndarray

    def to_json(self, path):
        with open(path, "w") as fh:
            names = BAND_NAMES if len(self.mean) == len(BAND_NAMES) else [f"band{i}" for i in range(len(self.mean))]
            json.dump({"bands": names, "mean": self.mean.tolist(), "std": self.std.tolist()}, fh, indent=1)

    @classmethod
    def from_json(cls, path):
        with open(path) as fh:
            d = json.load(fh)
        return cls(np.array(d["mean"], "float32"), np.array(d["std"], "float32"))


def compute_band_stats(patch_dir, files, n_inputs: int = 6, size: int = 64) -> BandStats:
    s = np.zeros(n_inputs, "float64"); ss = np.zeros(n_inputs, "float64"); n = np.zeros(n_inputs, "float64")
    for f in files:
        img, _ = read_patch(Path(patch_dir) / f, n_inputs, size)
        flat = img.reshape(n_inputs, -1)
        ok = np.isfinite(flat)
        s += np.where(ok, flat, 0).sum(1); ss += np.where(ok, flat ** 2, 0).sum(1); n += ok.sum(1)
    mean = s / np.maximum(n, 1)
    std = np.sqrt(np.maximum(ss / np.maximum(n, 1) - mean ** 2, 1e-12))
    return BandStats(mean.astype("float32"), std.astype("float32"))


def class_counts(patch_dir, files, n_inputs: int = 6, n_classes: int = 3, size: int = 64) -> np.ndarray:
    c = np.zeros(n_classes, "int64")
    for f in files:
        _, lab = read_patch(Path(patch_dir) / f, n_inputs, size)
        v = lab[lab != IGNORE_INDEX]
        c += np.bincount(v, minlength=n_classes)[:n_classes]
    return c


def median_frequency_weights(counts: np.ndarray) -> np.ndarray:
    """Median-frequency balancing (Eigen & Fergus 2015): w_c = median(f) / f_c.

    Less extreme than 1/f with a 1e-6 floor, which the original notebook used.
    """
    freq = counts / max(counts.sum(), 1)
    freq = np.where(freq > 0, freq, np.nan)
    w = np.nanmedian(freq) / freq
    return np.nan_to_num(w, nan=0.0).astype("float32")


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
def _augment(image: np.ndarray, label: np.ndarray, rng: np.random.Generator):
    """Joint random flips and 90-degree rotations (D4 group)."""
    if rng.random() < 0.5:
        image, label = image[:, :, ::-1], label[:, ::-1]
    if rng.random() < 0.5:
        image, label = image[:, ::-1, :], label[::-1, :]
    k = int(rng.integers(0, 4))
    if k:
        image, label = np.rot90(image, k, axes=(1, 2)), np.rot90(label, k, axes=(0, 1))
    return np.ascontiguousarray(image), np.ascontiguousarray(label)


class PatchDataset(Dataset):
    """Reads topo patches and returns normalised inputs for the chosen bands.

    ``bands``: indices into BAND_NAMES, e.g. [0,1,2,3] for the 4-band models.
    """

    def __init__(self, patch_dir, files, stats: BandStats, bands=(0, 1, 2, 3, 4, 5),
                 augment: bool = False, size: int = 64, n_inputs: int = 6, seed: int = 0):
        self.patch_dir, self.files = Path(patch_dir), list(files)
        self.bands = list(bands)
        self.mean = stats.mean[self.bands][:, None, None]
        self.std = stats.std[self.bands][:, None, None]
        self.augment, self.size, self.n_inputs = augment, size, n_inputs
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img, lab = read_patch(self.patch_dir / self.files[i], self.n_inputs, self.size)
        img = img[self.bands]
        img = (img - self.mean) / self.std
        img = np.where(np.isfinite(img), img, 0.0).astype("float32")  # NoData -> band mean
        if self.augment:
            img, lab = _augment(img, lab, self.rng)
        return torch.from_numpy(img), torch.from_numpy(lab)
