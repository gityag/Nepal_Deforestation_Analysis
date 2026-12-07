"""Smoke test on synthetic patches: split, stats, training and metrics run end to end.

    python -m pytest tests/ -q        (or: python tests/test_pipeline.py)
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))


def _make_patches(folder: Path, n=60, size=66, seed=0):
    rng = np.random.default_rng(seed)
    px = 10 / 111_000  # ~10 m in degrees
    for i in range(n):
        lon, lat = rng.uniform(80.5, 88.0), rng.uniform(26.5, 30.0)
        img = rng.normal(1000, 300, (6, size, size)).astype("float32")
        label = rng.choice([0, 1, 2], p=[0.55, 0.43, 0.02], size=(size, size)).astype("float32")
        img[3] += 800 * (label == 1)           # make forest separable via NIR
        img[0, :2, :2] = np.nan                # input NoData
        label[-1, -1] = np.nan                 # label NoData
        data = np.concatenate([img, label[None]], 0)
        with rasterio.open(folder / f"nepal_topo_patch_{i:04d}.tif", "w", driver="GTiff", height=size, width=size,
                           count=7, dtype="float32", crs="EPSG:4326", nodata=np.nan,
                           transform=from_origin(lon, lat, px, px)) as dst:
            dst.write(data)


def test_pipeline_end_to_end():
    from nepal_forest.data import IGNORE_INDEX, BandStats, PatchDataset, load_split, make_spatial_split
    import run_experiments

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp); patches = tmp / "patches"; patches.mkdir()
        _make_patches(patches)

        split = make_spatial_split(patches, tmp / "split.json", block_km=50, buffer_km=1)
        names = split["train"] + split["val"] + split["test"]
        assert len(names) == len(set(names)), "a patch is in two splits"
        assert load_split(tmp / "split.json")["meta"]["counts"] == split["meta"]["counts"]

        out = tmp / "results"
        run_experiments.main(["--patch-dir", str(patches), "--out", str(out), "--seeds", "0",
                              "--epochs", "2", "--patience", "2", "--num-workers", "0", "--block-km", "50"])
        stats = BandStats.from_json(out / "band_stats.json")
        ds = PatchDataset(patches, load_split(out / "split.json")["test"], stats, bands=[0, 1, 2, 3])
        x, y = ds[0]
        assert x.shape == (4, 64, 64) and np.isfinite(x.numpy()).all(), "NoData leaked into inputs"
        assert (y.numpy() == IGNORE_INDEX).sum() <= 1
        import pandas as pd
        runs = pd.read_csv(out / "runs.csv")
        assert set(runs.experiment) == set(run_experiments.EXPERIMENTS)
        assert {"deforested_prevalence", "deforested_ap", "macro_f1"} <= set(runs.columns)
        assert (out / "summary.csv").exists()
        print(json.dumps(split["meta"]["counts"]))


if __name__ == "__main__":
    test_pipeline_end_to_end(); print("ok")
