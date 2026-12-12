"""Phase 2b: map GLAD 2000->2020 forest change classes from bi-temporal Landsat patches.

Classes: 0 non-forest, 1 stable forest, 2 loss, 3 gain, 4 disturbed/degraded.
Inputs (14): 2000 blue..swir2, 2020 blue..swir2, elevation, slope.

Experiments (all on the same spatially blocked split):
    rf_pixel       Random Forest on per-pixel bands + NDVI/NBR of both dates and their change
                   (classical baseline, CPU, one run)
    unet_stack     U-Net on the 14 stacked channels
    siamese_unet   shared encoder per date, fused with |difference| at every scale

Usage (Kaggle GPU):
    python scripts/train_phase2.py --patch-dir /kaggle/input/.../NEPAL_PHASE2_PATCHES \
        --out /kaggle/working/results/phase2 --seeds 0 1 2

Outputs in --out: split.json, band_stats.json, class_info.json, runs.csv, summary.csv,
progress.log, <exp>_seed<k>.pt, <exp>_seed<k>_history.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nepal_forest.data import (IGNORE_INDEX, BandStats, PatchDataset, class_counts,  # noqa: E402
                               compute_band_stats, load_split, make_spatial_split,
                               median_frequency_weights, read_patch)
from nepal_forest.metrics import segmentation_report  # noqa: E402
from nepal_forest.models import MODELS  # noqa: E402
from nepal_forest.train import make_loader, predict, set_seed, train_model  # noqa: E402

CLASSES = ["non-forest", "stable forest", "loss", "gain", "disturbed"]
N_IN = 14
CHANGE_KEYS = ["loss_f1", "gain_f1", "disturbed_f1"]
DL_EXPERIMENTS = {  # name: (architecture, batch size)
    "unet_stack": ("unet", 32),
    "siamese_unet": ("siamese_unet", 32),
}


def change_f1(rep):
    """Mean F1 of the three change classes: what the project is about."""
    return float(np.mean([rep[k] for k in CHANGE_KEYS]))


# --------------------------------------------------------------------------
# Random Forest baseline
# --------------------------------------------------------------------------
def pixel_features(img: np.ndarray) -> np.ndarray:
    """img [14,H,W] (NaN = nodata) -> [H*W, 20] features."""
    def nd(a, b):
        return (a - b) / (a + b + 1e-6)
    a, b = img[:6], img[6:12]
    ndvi_a, ndvi_b = nd(a[3], a[2]), nd(b[3], b[2])
    nbr_a, nbr_b = nd(a[3], a[5]), nd(b[3], b[5])
    extra = np.stack([ndvi_a, ndvi_b, ndvi_b - ndvi_a, nbr_a, nbr_b, nbr_b - nbr_a])
    f = np.concatenate([img, extra]).reshape(20, -1).T
    return np.nan_to_num(f, nan=0.0)


def run_rf(patch_dir, split, out, per_class=4000, seed=0, n_trees=200):
    from sklearn.ensemble import RandomForestClassifier
    rng = np.random.default_rng(seed)
    X, y = [[] for _ in CLASSES], [[] for _ in CLASSES]
    for f in split["train"]:
        img, lab = read_patch(Path(patch_dir) / f, N_IN)
        feats, lab = pixel_features(img), lab.ravel()
        for k in range(len(CLASSES)):
            idx = np.flatnonzero(lab == k)
            if idx.size:
                take = rng.choice(idx, size=min(idx.size, 40), replace=False)
                X[k].append(feats[take]); y[k].append(lab[take])
    Xb, yb = [], []
    for k in range(len(CLASSES)):
        xk, yk = np.concatenate(X[k]), np.concatenate(y[k])
        sel = rng.choice(len(yk), size=min(len(yk), per_class), replace=False)
        Xb.append(xk[sel]); yb.append(yk[sel])
    Xb, yb = np.concatenate(Xb), np.concatenate(yb)
    print(f"RF training pixels per class: {np.bincount(yb, minlength=5).tolist()}")
    rf = RandomForestClassifier(n_estimators=n_trees, max_depth=20, min_samples_leaf=2, n_jobs=-1, random_state=seed)
    t0 = time.time(); rf.fit(Xb, yb)
    ys, ps = [], []
    for f in split["test"]:
        img, lab = read_patch(Path(patch_dir) / f, N_IN)
        ps.append(rf.predict_proba(pixel_features(img))); ys.append(lab.ravel())
    rep = segmentation_report(np.concatenate(ys), np.concatenate(ps), class_names=CLASSES)
    print(f"RF done in {(time.time() - t0) / 60:.1f} min")
    imp = pd.Series(rf.feature_importances_, index=[*(f"b{i}" for i in range(14)),
                    "ndvi_a", "ndvi_b", "dndvi", "nbr_a", "nbr_b", "dnbr"]).sort_values(ascending=False)
    imp.to_csv(out / "rf_feature_importance.csv")
    return rep


# --------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch-dir", required=True)
    ap.add_argument("--out", default="results/phase2")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--experiments", nargs="+", default=["rf_pixel", *DL_EXPERIMENTS])
    ap.add_argument("--block-km", type=float, default=10.0)
    ap.add_argument("--buffer-km", type=float, default=2.0)  # patches are 1.92 km wide
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--no-augment", action="store_true")
    args = ap.parse_args(argv)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    sp, st = out / "split.json", out / "band_stats.json"
    split = load_split(sp) if sp.exists() else make_spatial_split(args.patch_dir, sp, block_km=args.block_km,
                                                                   buffer_km=args.buffer_km)
    print("split:", split["meta"]["counts"], "| blocks:", split["meta"]["n_blocks"],
          "| dropped by buffer:", len(split["meta"]["dropped_by_buffer"]))
    stats = BandStats.from_json(st) if st.exists() else compute_band_stats(args.patch_dir, split["train"], n_inputs=N_IN)
    stats.to_json(st)
    tr_counts = class_counts(args.patch_dir, split["train"], n_inputs=N_IN, n_classes=5)
    te_counts = class_counts(args.patch_dir, split["test"], n_inputs=N_IN, n_classes=5)
    # Square root of median-frequency weights: plain median-frequency gives the two common
    # classes ~0.04 with five classes, so the model floods the map with change.
    weights = np.sqrt(median_frequency_weights(tr_counts)).astype("float32")
    info = {"classes": CLASSES, "train_counts": tr_counts.tolist(), "test_counts": te_counts.tolist(),
            "test_prevalence": (te_counts / te_counts.sum()).round(5).tolist(),
            "median_frequency_weights": weights.round(3).tolist()}
    json.dump(info, open(out / "class_info.json", "w"), indent=1)
    print("test prevalence:", info["test_prevalence"], "| weights:", info["median_frequency_weights"])

    csv = out / "runs.csv"
    rows = pd.read_csv(csv).to_dict("records") if csv.exists() else []
    done = {(r["experiment"], int(r["seed"])) for r in rows}

    def record(name, seed, rep, extra):
        row = {"experiment": name, "seed": seed, **extra, "change_f1": change_f1(rep),
               **{k: v for k, v in rep.items() if k != "confusion_matrix"},
               "confusion_matrix": json.dumps(rep["confusion_matrix"])}
        rows.append(row); pd.DataFrame(rows).to_csv(csv, index=False)
        print(f"  -> {name} s{seed}: change-F1 {row['change_f1']:.3f} | loss {rep['loss_f1']:.3f} "
              f"gain {rep['gain_f1']:.3f} disturbed {rep['disturbed_f1']:.3f} | macro-F1 {rep['macro_f1']:.3f}")

    if "rf_pixel" in args.experiments and ("rf_pixel", 0) not in done:
        print("\n=== rf_pixel ===")
        record("rf_pixel", 0, run_rf(args.patch_dir, split, out), {"arch": "random_forest"})

    for name in [e for e in args.experiments if e in DL_EXPERIMENTS]:
        arch, bs = DL_EXPERIMENTS[name]
        for seed in args.seeds:
            if (name, seed) in done:
                print(f"skip {name} seed {seed}"); continue
            print(f"\n=== {name} | seed {seed} ===")
            set_seed(seed)
            mk = lambda files, aug: PatchDataset(args.patch_dir, files, stats, range(N_IN), augment=aug,  # noqa: E731
                                                 n_inputs=N_IN, seed=seed)
            tr = make_loader(mk(split["train"], not args.no_augment), bs, True, args.num_workers, seed)
            va = make_loader(mk(split["val"], False), bs, False, args.num_workers, seed)
            te = make_loader(mk(split["test"], False), bs, False, args.num_workers, seed)
            logf = open(out / "progress.log", "a")

            def log(msg, _f=logf, _n=name, _s=seed):
                line = f"[{time.strftime('%H:%M:%S')}] {_n} s{_s} {msg}"
                print(line); _f.write(line + "\n"); _f.flush()

            t0 = time.time()
            model, hist = train_model(MODELS[arch](N_IN, 5), tr, va, weights, epochs=args.epochs,
                                      patience=args.patience, checkpoint=out / f"{name}_seed{seed}.pt",
                                      log=log, class_names=CLASSES, select=change_f1)
            log(f"done in {(time.time() - t0) / 60:.1f} min"); logf.close()
            pd.DataFrame(hist).to_csv(out / f"{name}_seed{seed}_history.csv", index=False)
            y, p = predict(model, te, next(model.parameters()).device)
            record(name, seed, segmentation_report(y, p, class_names=CLASSES),
                   {"arch": arch, "epochs_run": len(hist)})

    df = pd.DataFrame(rows)
    cols = ["change_f1", "macro_f1", "loss_f1", "gain_f1", "disturbed_f1", "loss_ap", "gain_ap", "disturbed_ap",
            "stable_forest_f1", "non_forest_f1"]
    summ = df.groupby("experiment")[cols].agg(["mean", "std"]).round(4)
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    summ.to_csv(out / "summary.csv")
    print("\n", summ.to_string())


if __name__ == "__main__":
    main()
