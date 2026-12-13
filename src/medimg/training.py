"""Training, validation and inference loops."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .metrics import dice


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class DiceCELoss(nn.Module):
    """Cross-entropy plus soft Dice over foreground classes, the nnU-Net default."""

    def __init__(self, n_classes, dice_weight=1.0, ce_weight=1.0, smooth=1e-5):
        super().__init__()
        self.n_classes, self.dw, self.cw, self.smooth = n_classes, dice_weight, ce_weight, smooth

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target)
        probs = logits.softmax(dim=1)
        onehot = F.one_hot(target, self.n_classes).movedim(-1, 1).float()
        dims = tuple(range(2, logits.ndim))
        inter = (probs * onehot).sum(dims)
        denom = probs.sum(dims) + onehot.sum(dims)
        dice_score = (2 * inter + self.smooth) / (denom + self.smooth)
        return self.cw * ce + self.dw * (1 - dice_score[:, 1:].mean())


def pad_to_multiple(x, multiple):
    """Pad the spatial dims of a (N, C, ...) tensor to a multiple; returns padded tensor and crop slices."""
    spatial = x.shape[2:]
    target = [int(np.ceil(s / multiple) * multiple) for s in spatial]
    pads = []
    for s, t in reversed(list(zip(spatial, target))):
        pads += [0, t - s]
    crop = (slice(None), slice(None)) + tuple(slice(0, s) for s in spatial)
    return F.pad(x, pads), crop


@torch.no_grad()
def predict(model, image, device=None, multiple=16):
    """Whole-image inference for an array of shape (C, ...). Returns class probabilities (K, ...)."""
    device = device or next(model.parameters()).device
    model.eval()
    x = torch.as_tensor(np.asarray(image, dtype=np.float32))[None].to(device)
    x, crop = pad_to_multiple(x, multiple)
    probs = model(x).softmax(dim=1)[crop]
    return probs[0].cpu().numpy()


@torch.no_grad()
def predict_tta_flip(model, image, device=None, multiple=16, axes=(0,)):
    """Average predictions over the original and flipped copies (test-time augmentation)."""
    probs = predict(model, image, device, multiple)
    for ax in axes:
        flipped = np.flip(image, axis=ax + 1).copy()
        probs += np.flip(predict(model, flipped, device, multiple), axis=ax + 1)
    return probs / (len(axes) + 1)


def evaluate_segmentation(model, images, labels, class_names, device=None, multiple=16):
    scores = {name: [] for name in class_names if name != "background"}
    for img, lab in zip(images, labels):
        pred = predict(model, img, device, multiple).argmax(0)
        for value, name in enumerate(class_names):
            if name != "background":
                scores[name].append(dice(pred == value, lab == value))
    return {k: float(np.mean(v)) for k, v in scores.items()}


def train_segmentation(model, train_loader, val_images, val_labels, class_names, epochs=20, lr=1e-3,
                       weight_decay=1e-5, out_dir=None, device=None, param_groups=None, multiple=16, log=print):
    """Train a segmentation network, keep the best validation checkpoint, and return the history."""
    device = device or get_device()
    model.to(device)
    loss_fn = DiceCELoss(len(class_names))
    params = param_groups if param_groups is not None else [p for p in model.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)
    history, best = [], -1.0
    out_dir = Path(out_dir) if out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimiser.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimiser.step()
            losses.append(loss.item())
        scheduler.step()
        val = evaluate_segmentation(model, val_images, val_labels, class_names, device, multiple)
        mean_dice = float(np.mean(list(val.values())))
        record = {"epoch": epoch, "loss": float(np.mean(losses)), "val_dice": mean_dice, **{f"dice_{k}": v for k, v in val.items()},
                  "seconds": round(time.time() - t0, 1)}
        history.append(record)
        log(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in record.items()))
        if mean_dice > best:
            best = mean_dice
            if out_dir:
                torch.save(model.state_dict(), out_dir / "best_model.pt")
    if out_dir:
        torch.save(model.state_dict(), out_dir / "last_model.pt")
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    return history


def train_classifier(model, train_loader, val_loader, epochs=10, lr=1e-3, weight_decay=1e-4, device=None,
                     param_groups=None, log=print):
    device = device or get_device()
    model.to(device)
    params = param_groups if param_groups is not None else [p for p in model.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimiser.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimiser.step()
            losses.append(loss.item())
        probs, targets = predict_classifier(model, val_loader, device)
        acc = float((probs.argmax(1) == targets).mean())
        record = {"epoch": epoch, "loss": float(np.mean(losses)), "val_acc": acc}
        history.append(record)
        log(f"epoch={epoch} loss={record['loss']:.4f} val_acc={acc:.4f}")
    return history


@torch.no_grad()
def predict_classifier(model, loader, device=None):
    device = device or next(model.parameters()).device
    model.eval()
    probs, targets = [], []
    for x, y in loader:
        probs.append(model(x.to(device)).softmax(1).cpu().numpy())
        targets.append(np.asarray(y))
    return np.concatenate(probs), np.concatenate(targets)
