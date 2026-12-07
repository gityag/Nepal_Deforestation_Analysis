"""Segmentation metrics that report class prevalence and threshold-free scores.

Adds to the original notebook's metrics:
  * prevalence of each class in the evaluated pixels, so a precision of 0.01
    can be compared with chance (= prevalence);
  * per-class average precision (PR-AUC) from softmax probabilities;
  * the full confusion matrix, saved with every run.
"""
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix

from .data import CLASS_NAMES, IGNORE_INDEX


def segmentation_report(y_true: np.ndarray, probs: np.ndarray, class_names=CLASS_NAMES,
                        max_pixels_for_ap: int = 2_000_000, seed: int = 0) -> dict:
    """y_true: [N] int labels (IGNORE_INDEX allowed); probs: [N, K] softmax."""
    k = len(class_names)
    keep = y_true != IGNORE_INDEX
    y, p = y_true[keep], probs[keep]
    pred = p.argmax(1)
    cm = confusion_matrix(y, pred, labels=list(range(k)))
    out = {"n_pixels": int(keep.sum()), "confusion_matrix": cm.tolist(),
           "pixel_accuracy": float(np.trace(cm) / max(cm.sum(), 1))}

    rng = np.random.default_rng(seed)
    sub = rng.choice(len(y), size=min(len(y), max_pixels_for_ap), replace=False) if len(y) else np.array([], int)
    f1s, ious, aps = [], [], []
    for c, name in enumerate(class_names):
        tp = cm[c, c]; fp = cm[:, c].sum() - tp; fn = cm[c, :].sum() - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
        prevalence = cm[c, :].sum() / max(cm.sum(), 1)
        yc = (y[sub] == c).astype(int)
        ap = float(average_precision_score(yc, p[sub, c])) if yc.any() else float("nan")
        key = name.lower().replace("-", "_").replace(" ", "_")
        out.update({f"{key}_precision": float(prec), f"{key}_recall": float(rec), f"{key}_f1": float(f1),
                    f"{key}_iou": float(iou), f"{key}_prevalence": float(prevalence), f"{key}_ap": ap})
        f1s.append(f1); ious.append(iou); aps.append(ap)
    out["macro_f1"] = float(np.mean(f1s))
    out["mean_iou"] = float(np.mean(ious))
    out["macro_ap"] = float(np.nanmean(aps))
    return out
