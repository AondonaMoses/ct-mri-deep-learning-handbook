"""Datasets, splits and augmentations for volumetric images."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .io import load_nifti
from .preprocessing import foreground_mask, scale_ct, zscore


def patient_level_split(patient_ids, val_fraction=0.15, test_fraction=0.15, seed=0):
    """Split unique patient IDs so that no patient appears in two subsets."""
    unique = np.array(sorted(set(patient_ids)))
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    n_test = int(round(len(unique) * test_fraction))
    n_val = int(round(len(unique) * val_fraction))
    test = set(unique[:n_test])
    val = set(unique[n_test:n_test + n_val])
    train = set(unique[n_test + n_val:])
    return train, val, test


def read_dataset_json(root):
    """Read an nnU-Net / Medical Segmentation Decathlon style dataset folder."""
    root = Path(root)
    meta = json.loads((root / "dataset.json").read_text())
    cases = sorted({p.name.rsplit("_", 1)[0] for p in (root / "imagesTr").glob("*.nii.gz")})
    channels = meta.get("channel_names", {"0": "image"})
    items = []
    for case in cases:
        images = [root / "imagesTr" / f"{case}_{int(k):04d}.nii.gz" for k in sorted(channels, key=int)]
        label = root / "labelsTr" / f"{case}.nii.gz"
        items.append({"case": case, "images": images, "label": label if label.exists() else None})
    return meta, items


def normalise(volume, modality):
    if modality.upper() == "CT":
        return scale_ct(volume, -1000.0, 1000.0).astype(np.float32)
    mask = foreground_mask(volume)
    return zscore(volume, mask) * mask


def load_case(item, modalities):
    chans = []
    for path, mod in zip(item["images"], modalities):
        vol, _, _ = load_nifti(path, canonical=True)
        chans.append(normalise(vol, mod))
    image = np.stack(chans, axis=0).astype(np.float32)
    label = None
    if item.get("label") is not None:
        label = load_nifti(item["label"], canonical=True, dtype=np.int64)[0]
    return image, label


class RandomFlip:
    def __init__(self, axes=(0,), p=0.5):
        self.axes, self.p = axes, p

    def __call__(self, image, label, rng):
        for ax in self.axes:
            if rng.uniform() < self.p:
                image = np.flip(image, axis=ax + 1)
                if label is not None:
                    label = np.flip(label, axis=ax)
        return image, label


class RandomIntensity:
    def __init__(self, scale=0.1, shift=0.1, p=0.8):
        self.scale, self.shift, self.p = scale, shift, p

    def __call__(self, image, label, rng):
        if rng.uniform() < self.p:
            c = image.shape[0]
            s = rng.uniform(1 - self.scale, 1 + self.scale, size=(c,) + (1,) * (image.ndim - 1))
            b = rng.uniform(-self.shift, self.shift, size=(c,) + (1,) * (image.ndim - 1))
            image = image * s + b
        return image, label


class RandomNoise:
    def __init__(self, sigma=0.05, p=0.3):
        self.sigma, self.p = sigma, p

    def __call__(self, image, label, rng):
        if rng.uniform() < self.p:
            image = image + rng.normal(0, self.sigma, image.shape)
        return image, label


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, label, rng):
        for t in self.transforms:
            image, label = t(image, label, rng)
        return image, label


def random_patch(image, label, patch_size, rng, foreground_prob=0.5):
    """Crop a patch; with probability foreground_prob centre it on a labelled voxel."""
    spatial = image.shape[1:]
    pad = [(0, 0)] + [(0, max(p - s, 0)) for s, p in zip(spatial, patch_size)]
    image = np.pad(image, pad)
    if label is not None:
        label = np.pad(label, pad[1:])
    spatial = image.shape[1:]
    if label is not None and label.any() and rng.uniform() < foreground_prob:
        fg = np.argwhere(label > 0)
        centre = fg[rng.integers(len(fg))]
        start = [int(np.clip(c - p // 2, 0, s - p)) for c, p, s in zip(centre, patch_size, spatial)]
    else:
        start = [int(rng.integers(0, s - p + 1)) for s, p in zip(spatial, patch_size)]
    box = tuple(slice(a, a + p) for a, p in zip(start, patch_size))
    return image[(slice(None),) + box], (label[box] if label is not None else None)


class VolumeDataset(Dataset):
    """Holds preprocessed volumes in memory and returns (optionally) random patches."""

    def __init__(self, images, labels, patch_size=None, transform=None, foreground_prob=0.5, samples_per_volume=1, seed=0):
        self.images, self.labels = images, labels
        self.patch_size, self.transform = patch_size, transform
        self.foreground_prob, self.samples = foreground_prob, samples_per_volume
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.images) * self.samples

    def __getitem__(self, idx):
        i = idx % len(self.images)
        image, label = self.images[i], self.labels[i]
        if self.patch_size is not None:
            image, label = random_patch(image, label, self.patch_size, self.rng, self.foreground_prob)
        if self.transform is not None:
            image, label = self.transform(image, label, self.rng)
        image = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))
        label = torch.from_numpy(np.ascontiguousarray(label, dtype=np.int64))
        return image, label


class SliceDataset(Dataset):
    """2D slices with one class label each."""

    def __init__(self, slices, targets, transform=None, seed=0):
        self.slices, self.targets, self.transform = slices, targets, transform
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.slices)

    def __getitem__(self, idx):
        image = self.slices[idx]
        if image.ndim == 2:
            image = image[None]
        if self.transform is not None:
            image, _ = self.transform(image, None, self.rng)
        return torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32)), int(self.targets[idx])
