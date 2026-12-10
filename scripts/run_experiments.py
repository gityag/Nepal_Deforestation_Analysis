"""Phase 0: rerun the four original experiments (plus one ablation) honestly.

Every model is trained and tested on the SAME spatially blocked split of the
topo patches; 4-band models simply use the first four bands. Each experiment
runs with several seeds and the script writes per-run and summary CSVs.

Usage (Colab or local):
    python scripts/run_experiments.py --patch-dir /content/drive/MyDrive/NEPAL_DEFORESTATION/data/sat_patch_topo \
        --out results/phase0 --seeds 0 1 2

Outputs in --out:
    split.json         patch file names per split + block settings
    band_stats.json    per-band mean/std from the training split
    runs.csv           one row per experiment x seed
    summary.csv        mean and SD across seeds
    <exp>_seed<k>.pt   best checkpoint per run
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Kaggle/Colab capture `!python` output through a pipe, which buffers prints until
# several KB pile up; line buffering makes progress appear live in the log.
sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nepal_forest.data import (PatchDataset, BandStats, class_counts, compute_band_stats,  # noqa: E402
                               load_split, make_spatial_split, median_frequency_weights)
from nepal_forest.metrics import segmentation_report  # noqa: E402
from nepal_forest.models import MODELS  # noqa: E402
from nepal_forest.train import make_loader, predict, set_seed, train_model  # noqa: E402

# name: (architecture, input bands, weighted loss, augmentation, batch size)
EXPERIMENTS = {
    "baseline_fcn":      ("fcn",  [0, 1, 2, 3],       False, False, 64),
    "weighted_fcn":      ("fcn",  [0, 1, 2, 3],       True,  False, 64),
    "unet_spectral":     ("unet", [0, 1, 2, 3],       True,  False, 32),  # ablation: U-Net without topography
    "unet_topo":         ("unet", [0, 1, 2, 3, 4, 5], True,  False, 32),
    "unet_topo_aug":     ("unet", [0, 1, 2, 3, 4, 5], True,  True,  32),
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch-dir", required=True)
    ap.add_argument("--out", default="results/phase0")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--experiments", nargs="+", default=list(EXPERIMENTS))
    ap.add_argument("--block-km", type=float, default=10.0)
    ap.add_argument("--buffer-km", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=2)
    args = ap.parse_args(argv)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    split_path, stats_path = out / "split.json", out / "band_stats.json"
    split = load_split(split_path) if split_path.exists() else make_spatial_split(
        args.patch_dir, split_path, block_km=args.block_km, buffer_km=args.buffer_km)
    print("split:", split["meta"]["counts"], "| blocks:", split["meta"]["n_blocks"],
          "| dropped by buffer:", len(split["meta"]["dropped_by_buffer"]))

    if stats_path.exists():
        stats = BandStats.from_json(stats_path)
    else:
        stats = compute_band_stats(args.patch_dir, split["train"]); stats.to_json(stats_path)
    counts = class_counts(args.patch_dir, split["train"])
    weights = median_frequency_weights(counts)
    test_counts = class_counts(args.patch_dir, split["test"])
    print("train class pixels:", counts.tolist(), "| weights:", np.round(weights, 3).tolist())
    print("test class prevalence:", np.round(test_counts / test_counts.sum(), 4).tolist())
    with open(out / "class_info.json", "w") as fh:
        json.dump({"train_counts": counts.tolist(), "test_counts": test_counts.tolist(),
                   "median_frequency_weights": weights.tolist()}, fh, indent=1)

    rows, csv = [], out / "runs.csv"
    if csv.exists():
        rows = pd.read_csv(csv).to_dict("records")
    done = {(r["experiment"], int(r["seed"])) for r in rows}

    for name in args.experiments:
        arch, bands, weighted, augment, bs = EXPERIMENTS[name]
        for seed in args.seeds:
            if (name, seed) in done:
                print(f"skip {name} seed {seed} (in runs.csv)"); continue
            print(f"\n=== {name} | seed {seed} ===")
            set_seed(seed)
            mk = lambda files, aug, s: PatchDataset(args.patch_dir, files, stats, bands, augment=aug, seed=s)  # noqa: E731
            tr = make_loader(mk(split["train"], augment, seed), bs, True, args.num_workers, seed)
            va = make_loader(mk(split["val"], False, seed), bs, False, args.num_workers, seed)
            te = make_loader(mk(split["test"], False, seed), bs, False, args.num_workers, seed)
            model = MODELS[arch](len(bands), 3)
            t0 = time.time()
            logf = open(out / "progress.log", "a")
            def log(msg, _f=logf, _n=name, _s=seed):  # noqa: E306
                line = f"[{time.strftime('%H:%M:%S')}] {_n} s{_s} {msg}"
                print(line); _f.write(line + "\n"); _f.flush()
            model, hist = train_model(model, tr, va, weights if weighted else None, epochs=args.epochs,
                                      patience=args.patience, checkpoint=out / f"{name}_seed{seed}.pt", log=log)
            log(f"done in {(time.time() - t0) / 60:.1f} min"); logf.close()
            y, p = predict(model, te, next(model.parameters()).device)
            rep = segmentation_report(y, p)
            pd.DataFrame(hist).to_csv(out / f"{name}_seed{seed}_history.csv", index=False)
            row = {"experiment": name, "seed": seed, "arch": arch, "n_bands": len(bands),
                   "weighted": weighted, "augment": augment, "epochs_run": len(hist),
                   **{k: v for k, v in rep.items() if k != "confusion_matrix"},
                   "confusion_matrix": json.dumps(rep["confusion_matrix"])}
            rows.append(row)
            pd.DataFrame(rows).to_csv(csv, index=False)  # save after every run (Colab-safe)

    df = pd.DataFrame(rows)
    metrics = ["macro_f1", "mean_iou", "macro_ap", "deforested_recall", "deforested_precision",
               "deforested_prevalence", "deforested_ap"]
    summ = df.groupby("experiment")[metrics].agg(["mean", "std"]).round(4)
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    summ = summ.reindex([e for e in EXPERIMENTS if e in summ.index])
    summ.to_csv(out / "summary.csv")
    print("\n", summ.to_string())


if __name__ == "__main__":
    main()
