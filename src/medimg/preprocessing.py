"""Intensity and spatial preprocessing for CT and MRI volumes."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

CT_WINDOWS = {
    "brain": (40.0, 80.0),
    "subdural": (75.0, 215.0),
    "stroke": (35.0, 40.0),
    "soft_tissue": (50.0, 400.0),
    "abdomen": (40.0, 400.0),
    "liver": (60.0, 160.0),
    "mediastinum": (50.0, 350.0),
    "lung": (-600.0, 1500.0),
    "bone": (400.0, 1800.0),
}


def apply_window(hu, level, width, out_range=(0.0, 1.0)):
    """Map HU values inside [level - width/2, level + width/2] linearly to out_range."""
    lo, hi = level - width / 2.0, level + width / 2.0
    scaled = (np.clip(hu, lo, hi) - lo) / (hi - lo)
    return scaled * (out_range[1] - out_range[0]) + out_range[0]


def window(hu, name):
    level, width = CT_WINDOWS[name]
    return apply_window(hu, level, width)


def multi_window(hu, names=("brain", "subdural", "bone")):
    """Stack several windows as channels, a common input trick for CT networks."""
    return np.stack([window(hu, n) for n in names], axis=0)


def clip_hu(hu, lo=-1000.0, hi=1000.0):
    return np.clip(hu, lo, hi)


def scale_ct(hu, lo=-1000.0, hi=1000.0):
    """Clip a CT volume to a fixed HU range and scale it to [0, 1]."""
    return (clip_hu(hu, lo, hi) - lo) / (hi - lo)


def zscore(image, mask=None, eps=1e-8):
    """Zero-mean, unit-variance normalisation, computed inside a mask if given."""
    values = image[mask > 0] if mask is not None else image
    return ((image - values.mean()) / (values.std() + eps)).astype(np.float32)


def percentile_scale(image, lower=0.5, upper=99.5, mask=None):
    """Robust MRI scaling: clip at percentiles then rescale to [0, 1]."""
    values = image[mask > 0] if mask is not None else image
    lo, hi = np.percentile(values, [lower, upper])
    return ((np.clip(image, lo, hi) - lo) / (hi - lo + 1e-8)).astype(np.float32)


def foreground_mask(image, threshold=None, fill=True):
    """Largest connected component above a threshold (body or head mask)."""
    if threshold is None:
        threshold = threshold_otsu(image)
    mask = image > threshold
    lab, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    mask = lab == (int(np.argmax(sizes)) + 1)
    if fill:
        mask = ndimage.binary_fill_holes(mask)
    return mask


def threshold_otsu(image, bins=256):
    hist, edges = np.histogram(image.ravel(), bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    m1 = (np.sum(hist * centers) - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    return float(centers[np.argmax(w0 * w1 * (m0 - m1) ** 2)])


def resample_to_spacing(volume, spacing, new_spacing, is_label=False):
    """Resample a volume to a new voxel spacing.

    Images use linear interpolation; label maps use nearest neighbour so that
    no invalid label values are created. Returns (volume, actual_new_spacing).
    """
    spacing = np.asarray(spacing, dtype=float)
    new_spacing = np.asarray(new_spacing, dtype=float)
    zoom = spacing / new_spacing
    order = 0 if is_label else 1
    out = ndimage.zoom(volume, zoom, order=order, mode="nearest", grid_mode=True)
    actual = spacing * np.array(volume.shape) / np.array(out.shape)
    return out, tuple(float(v) for v in actual)


def update_affine_for_spacing(affine, old_spacing, new_spacing):
    """Affine of a volume resampled with resample_to_spacing (grid_mode=True keeps the field of view)."""
    affine = np.asarray(affine, dtype=float).copy()
    ratio = np.asarray(new_spacing, dtype=float) / np.asarray(old_spacing, dtype=float)
    direction = affine[:3, :3]
    new_dir = direction * ratio[None, :]
    shift = direction @ ((ratio - 1.0) / 2.0)
    out = np.eye(4)
    out[:3, :3] = new_dir
    out[:3, 3] = affine[:3, 3] + shift
    return out


def crop_or_pad(volume, target_shape, value=0):
    """Centre crop or pad a volume to target_shape."""
    out = np.full(target_shape, value, dtype=volume.dtype)
    src, dst = [], []
    for n, t in zip(volume.shape, target_shape):
        if n >= t:
            s = (n - t) // 2
            src.append(slice(s, s + t))
            dst.append(slice(0, t))
        else:
            d = (t - n) // 2
            src.append(slice(0, n))
            dst.append(slice(d, d + n))
    out[tuple(dst)] = volume[tuple(src)]
    return out


def bounding_box(mask, margin=0):
    idx = np.argwhere(mask)
    lo = np.maximum(idx.min(axis=0) - margin, 0)
    hi = np.minimum(idx.max(axis=0) + margin + 1, mask.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def crop_to_foreground(volume, mask, margin=4):
    box = bounding_box(mask, margin)
    return volume[box], box


def n4_bias_correction(image, mask=None, shrink=2, iterations=(50, 50, 30)):
    """N4 bias-field correction with SimpleITK. Returns (corrected, bias_field)."""
    import SimpleITK as sitk

    img = sitk.GetImageFromArray(np.asarray(image, dtype=np.float32))
    msk = sitk.OtsuThreshold(img, 0, 1, 200) if mask is None else sitk.GetImageFromArray(mask.astype(np.uint8))
    small = sitk.Shrink(img, [shrink] * img.GetDimension())
    small_mask = sitk.Shrink(msk, [shrink] * img.GetDimension())
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations(list(iterations))
    corrector.Execute(small, small_mask)
    log_field = corrector.GetLogBiasFieldAsImage(img)
    field = np.exp(sitk.GetArrayFromImage(log_field))
    return (np.asarray(image) / field).astype(np.float32), field.astype(np.float32)
