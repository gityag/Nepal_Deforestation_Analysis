"""Training and evaluation loop with seeding, checkpoints and early stopping."""
from __future__ import annotations

import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, get_worker_info

from .data import IGNORE_INDEX
from .metrics import segmentation_report


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _worker_init(_):
    """Give each DataLoader worker its own augmentation stream."""
    info = get_worker_info()
    info.dataset.rng = np.random.default_rng(torch.initial_seed() % 2**32)


def make_loader(ds, batch_size, shuffle, num_workers=2, seed=0):
    g = torch.Generator(); g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      worker_init_fn=_worker_init if num_workers else None, generator=g,
                      pin_memory=torch.cuda.is_available())


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        logits = model(x.to(device))
        ps.append(torch.softmax(logits, 1).permute(0, 2, 3, 1).reshape(-1, logits.shape[1]).cpu().numpy())
        ys.append(y.reshape(-1).numpy())
    return np.concatenate(ys), np.concatenate(ps)


def train_model(model, train_loader, val_loader, class_weights=None, epochs=40, lr=1e-3,
                weight_decay=1e-4, patience=8, checkpoint: str | os.PathLike | None = None,
                device=None, log=print, class_names=None, select=None):
    """Train with AdamW + ReduceLROnPlateau; keep the epoch with best val macro-F1.

    Selecting on macro-F1 (not loss) matters here: with heavy class weights the
    loss can fall while the rare class gets worse. ``select(report) -> float``
    overrides the selection score (default: macro F1); ``class_names`` sets the
    classes the report covers (default: the Phase 0 three classes).
    """
    select = select or (lambda r: r["macro_f1"])
    names_kw = {"class_names": class_names} if class_names else {}
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    w = torch.as_tensor(class_weights, dtype=torch.float32, device=device) if class_weights is not None else None
    criterion = nn.CrossEntropyLoss(weight=w, ignore_index=IGNORE_INDEX)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)

    best, best_state, since, history = -1.0, None, 0, []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train(); total, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward(); opt.step()
            total += loss.item() * x.size(0); n += x.size(0)
        yv, pv = predict(model, val_loader, device)
        rep = segmentation_report(yv, pv, **names_kw)
        score = select(rep)
        sched.step(score)
        history.append({"epoch": epoch, "train_loss": total / max(n, 1), "val_macro_f1": rep["macro_f1"],
                        "val_mean_iou": rep["mean_iou"], "val_select": score, "lr": opt.param_groups[0]["lr"]})
        log(f"epoch {epoch:3d}  loss {total / max(n, 1):.4f}  val macro-F1 {rep['macro_f1']:.4f}  select {score:.4f}  ({time.time() - t0:.0f}s)")
        if score > best:
            best, since = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if checkpoint:
                Path(checkpoint).parent.mkdir(parents=True, exist_ok=True)
                torch.save({"model_state_dict": best_state, "epoch": epoch, "val_select": best}, checkpoint)
        else:
            since += 1
            if since >= patience:
                log(f"early stop at epoch {epoch}")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history
