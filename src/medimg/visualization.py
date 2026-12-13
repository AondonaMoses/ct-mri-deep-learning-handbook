"""Display helpers that respect radiological viewing conventions.

All functions expect arrays in RAS+ order (axis 0 to the patient's Right,
axis 1 to Anterior, axis 2 to Superior), which is what
medimg.io.load_nifti(..., canonical=True) returns. Slices are shown the way
a radiologist would see them: the patient's right side on the left of the
screen, anterior at the top of axial images and superior at the top of
coronal and sagittal images.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

LABEL_COLOURS = ["#00000000", "#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231", "#911eb4", "#46f0f0", "#f032e6",
                 "#bcf60c", "#fabebe", "#008080", "#e6beff", "#9a6324", "#fffac8"]


def get_slice(volume, plane, index=None):
    """Return a 2D slice ready for imshow(origin='upper') in radiological convention."""
    axis = {"sagittal": 0, "coronal": 1, "axial": 2}[plane]
    if index is None:
        index = volume.shape[axis] // 2
    sl = np.take(volume, index, axis=axis)
    return np.flipud(np.fliplr(sl.T))


def slice_aspect(spacing, plane):
    sx, sy, sz = spacing
    return {"axial": sy / sx, "coronal": sz / sx, "sagittal": sz / sy}[plane]


def show_slice(ax, volume, plane="axial", index=None, spacing=(1, 1, 1), cmap="gray", vmin=None, vmax=None, title=None):
    img = get_slice(volume, plane, index)
    ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, aspect=slice_aspect(spacing, plane), interpolation="nearest")
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=10)
    return ax


def label_cmap(n=None):
    colours = LABEL_COLOURS if n is None else LABEL_COLOURS[: n + 1]
    return ListedColormap(colours)


def overlay(ax, volume, labels, plane="axial", index=None, spacing=(1, 1, 1), vmin=None, vmax=None, alpha=0.45, title=None):
    show_slice(ax, volume, plane, index, spacing, vmin=vmin, vmax=vmax, title=title)
    lab = get_slice(labels, plane, index).astype(float)
    lab = np.ma.masked_where(lab == 0, lab)
    ax.imshow(lab, cmap=label_cmap(), vmin=0, vmax=len(LABEL_COLOURS) - 1, alpha=alpha,
              aspect=slice_aspect(spacing, plane), interpolation="nearest")
    return ax


def show_orthogonal(volume, spacing=(1, 1, 1), index=None, labels=None, vmin=None, vmax=None, title=None, figsize=(12, 4)):
    """Axial, coronal and sagittal views through one point."""
    if index is None:
        index = tuple(n // 2 for n in volume.shape)
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    for ax, plane, idx in zip(axes, ("axial", "coronal", "sagittal"), (index[2], index[1], index[0])):
        if labels is None:
            show_slice(ax, volume, plane, idx, spacing, vmin=vmin, vmax=vmax, title=plane)
        else:
            overlay(ax, volume, labels, plane, idx, spacing, vmin=vmin, vmax=vmax, title=plane)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def montage(volume, plane="axial", n=12, cols=6, spacing=(1, 1, 1), vmin=None, vmax=None, figsize=None):
    axis = {"sagittal": 0, "coronal": 1, "axial": 2}[plane]
    idx = np.linspace(0, volume.shape[axis] - 1, n + 2).astype(int)[1:-1]
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=figsize or (2 * cols, 2 * rows))
    for ax, i in zip(np.ravel(axes), idx):
        show_slice(ax, volume, plane, i, spacing, vmin=vmin, vmax=vmax, title=f"{plane} {i}")
    for ax in np.ravel(axes)[len(idx):]:
        ax.set_axis_off()
    fig.tight_layout()
    return fig


def intensity_histogram(ax, volume, mask=None, bins=200, log=True, title=None):
    values = volume[mask > 0] if mask is not None else volume.ravel()
    ax.hist(values, bins=bins, color="#4363d8", log=log)
    ax.set_xlabel("intensity")
    ax.set_ylabel("voxel count")
    if title:
        ax.set_title(title)
    return ax
