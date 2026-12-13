"""Evaluation metrics for segmentation and classification."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def dice(pred, target):
    """Dice coefficient. Returns 1.0 when both masks are empty."""
    pred, target = np.asarray(pred, bool), np.asarray(target, bool)
    denom = pred.sum() + target.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * np.logical_and(pred, target).sum() / denom)


def iou(pred, target):
    pred, target = np.asarray(pred, bool), np.asarray(target, bool)
    union = np.logical_or(pred, target).sum()
    return 1.0 if union == 0 else float(np.logical_and(pred, target).sum() / union)


def sensitivity(pred, target):
    pred, target = np.asarray(pred, bool), np.asarray(target, bool)
    tp = np.logical_and(pred, target).sum()
    return float(tp / target.sum()) if target.sum() else float("nan")


def precision(pred, target):
    pred, target = np.asarray(pred, bool), np.asarray(target, bool)
    tp = np.logical_and(pred, target).sum()
    return float(tp / pred.sum()) if pred.sum() else float("nan")


def _surface(mask):
    return np.logical_xor(mask, ndimage.binary_erosion(mask))


def surface_distances(pred, target, spacing=None):
    """Distances in mm from each surface voxel of pred to the surface of target and back."""
    pred, target = np.asarray(pred, bool), np.asarray(target, bool)
    spacing = (1.0,) * pred.ndim if spacing is None else spacing
    sp, st = _surface(pred), _surface(target)
    dt_target = ndimage.distance_transform_edt(~st, sampling=spacing)
    dt_pred = ndimage.distance_transform_edt(~sp, sampling=spacing)
    return dt_target[sp], dt_pred[st]


def hausdorff95(pred, target, spacing=None):
    pred, target = np.asarray(pred, bool), np.asarray(target, bool)
    if not pred.any() and not target.any():
        return 0.0
    if not pred.any() or not target.any():
        return float("inf")
    a, b = surface_distances(pred, target, spacing)
    return float(np.percentile(np.concatenate([a, b]), 95))


def average_surface_distance(pred, target, spacing=None):
    a, b = surface_distances(pred, target, spacing)
    return float(np.concatenate([a, b]).mean())


def volume_ml(mask, spacing):
    return float(np.asarray(mask, bool).sum() * np.prod(spacing) / 1000.0)


def per_class_dice(pred, target, labels):
    return {name: dice(pred == value, target == value) for name, value in labels.items() if value != 0}


def brats_regions(labels):
    """BraTS evaluation regions: whole tumour, tumour core and enhancing tumour."""
    labels = np.asarray(labels)
    return {"WT": labels > 0, "TC": np.isin(labels, (1, 3)), "ET": labels == 3}


def roc_auc(scores, targets):
    scores, targets = np.asarray(scores, float), np.asarray(targets, int)
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    for v in np.unique(scores):
        tie = scores == v
        ranks[tie] = ranks[tie].mean()
    n_pos, n_neg = targets.sum(), (1 - targets).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[targets == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def expected_calibration_error(probs, targets, n_bins=10):
    probs, targets = np.asarray(probs, float), np.asarray(targets, int)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (probs > lo) & (probs <= hi)
        if m.any():
            ece += m.mean() * abs(targets[m].mean() - probs[m].mean())
    return float(ece)
