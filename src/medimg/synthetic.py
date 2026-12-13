"""Synthetic CT and MRI phantoms with ground-truth labels.

The phantoms are not anatomically exact. They are designed so that every
concept in the handbook (Hounsfield units, windowing, MRI contrast weighting,
orientation, resampling, segmentation) can be demonstrated and trained on
without downloading patient data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


CT_TISSUES = {
    "air": (0, -1000.0),
    "soft_tissue": (1, 45.0),
    "fat": (2, -100.0),
    "lung": (3, -850.0),
    "cortical_bone": (4, 1000.0),
    "bone_marrow": (5, 250.0),
    "liver": (6, 105.0),
    "spleen": (7, 115.0),
    "kidney": (8, 170.0),
    "aorta": (9, 250.0),
    "liver_lesion": (10, 35.0),
    "heart": (11, 45.0),
}

CT_ORGAN_LABELS = {"background": 0, "liver": 1, "spleen": 2, "kidney": 3, "liver_lesion": 4}


@dataclass(frozen=True)
class TissueMR:
    t1: float
    t2: float
    pd: float


BRAIN_TISSUES = {
    0: ("background", TissueMR(1.0, 1.0, 0.0)),
    1: ("scalp_fat", TissueMR(260.0, 80.0, 0.9)),
    2: ("skull", TissueMR(500.0, 10.0, 0.05)),
    3: ("csf", TissueMR(4000.0, 2000.0, 1.0)),
    4: ("grey_matter", TissueMR(950.0, 100.0, 0.8)),
    5: ("white_matter", TissueMR(600.0, 80.0, 0.7)),
    6: ("edema", TissueMR(1200.0, 180.0, 0.9)),
    7: ("enhancing_tumour", TissueMR(1000.0, 120.0, 0.85)),
    8: ("necrosis", TissueMR(2500.0, 600.0, 0.95)),
}

BRAIN_TISSUES.update({
    9: ("acute_infarct", TissueMR(780.0, 88.0, 0.76)),
    10: ("white_matter_lesion", TissueMR(950.0, 200.0, 0.9)),
    11: ("haemorrhage", TissueMR(800.0, 90.0, 0.85)),
    12: ("t2_shine_through_lesion", TissueMR(1400.0, 450.0, 0.95)),
})

BRAIN_ADC = {0: 0.0, 1: 0.05, 2: 0.0, 3: 3.0, 4: 0.8, 5: 0.7, 6: 1.4, 7: 1.0, 8: 2.0, 9: 0.35, 10: 1.1, 11: 0.6, 12: 1.3}

HEAD_CT_HU = {0: -1000.0, 1: 30.0, 2: 1200.0, 3: 5.0, 4: 38.0, 5: 28.0, 6: 18.0, 7: 40.0, 8: 15.0, 9: 33.0, 10: 24.0,
              11: 70.0, 12: 20.0}

TUMOUR_LABELS = {"background": 0, "necrosis": 1, "edema": 2, "enhancing": 3}

LESION_LABELS = {"infarct": 9, "periventricular": 10, "haemorrhage": 11, "shine_through": 12}

GADOLINIUM_T1 = {7: 300.0, 1: 260.0}

SEQUENCES = {
    "T1": dict(kind="SE", tr=500.0, te=15.0),
    "T2": dict(kind="SE", tr=4000.0, te=100.0),
    "PD": dict(kind="SE", tr=4000.0, te=15.0),
    "FLAIR": dict(kind="IR", tr=9000.0, te=120.0, ti=None),
    "T1Gd": dict(kind="SE", tr=500.0, te=15.0, contrast_agent=True),
}


def _grid(shape, spacing):
    axes = [(np.arange(n) - (n - 1) / 2.0) * s for n, s in zip(shape, spacing)]
    return np.meshgrid(*axes, indexing="ij")


def _affine(shape, spacing):
    aff = np.diag(list(spacing) + [1.0])
    aff[:3, 3] = [-(n - 1) / 2.0 * s for n, s in zip(shape, spacing)]
    return aff


def smooth_noise(shape, sigma_vox, rng):
    field = ndimage.gaussian_filter(rng.standard_normal(shape), sigma_vox)
    return field / (field.std() + 1e-8)


def _ellipsoid(x, y, z, center, radii, wobble=None):
    r = np.sqrt(((x - center[0]) / radii[0]) ** 2 + ((y - center[1]) / radii[1]) ** 2 + ((z - center[2]) / radii[2]) ** 2)
    if wobble is not None:
        r = r + wobble
    return r <= 1.0


def make_brain_phantom(spacing=(1.0, 1.0, 1.0), fov=(160.0, 200.0, 170.0), tumour=True, seed=0):
    """Return a dict with a tissue map, a BraTS-style tumour map and an RAS affine.

    Array axes follow the NIfTI/RAS convention: axis 0 increases towards the
    patient's Right, axis 1 towards Anterior, axis 2 towards Superior.
    """
    rng = np.random.default_rng(seed)
    spacing = tuple(float(s) for s in spacing)
    shape = tuple(int(round(f / s)) for f, s in zip(fov, spacing))
    x, y, z = _grid(shape, spacing)
    sig = 6.0 / np.array(spacing)
    scale = rng.uniform(0.92, 1.05)
    a, b, c = 68.0 * scale, 88.0 * scale, 72.0 * scale
    cz = -5.0

    def shell(d, wob=None):
        return _ellipsoid(x, y, z, (0, 0, cz), (a - d, b - d, c - d), wob)

    cortex_wobble = 0.07 * smooth_noise(shape, sig, rng)
    tissue = np.zeros(shape, dtype=np.uint8)
    tissue[shell(0)] = 1
    tissue[shell(5)] = 2
    tissue[shell(11)] = 3
    tissue[shell(13, 0.015 * smooth_noise(shape, sig, rng))] = 4
    tissue[shell(19, cortex_wobble)] = 5
    for side in (-1, 1):
        vent = _ellipsoid(x, y, z, (side * 8.0, 5.0, cz + 8.0), (5.0, 24.0, 9.0))
        tissue[vent & (tissue == 5)] = 3

    labels = np.zeros(shape, dtype=np.uint8)
    if tumour:
        wm = np.argwhere(tissue == 5)
        center_idx = wm[rng.integers(len(wm))]
        center = np.array([x[tuple(center_idx)], y[tuple(center_idx)], z[tuple(center_idx)]])
        radius = rng.uniform(9.0, 18.0)
        wob = 0.12 * smooth_noise(shape, sig, rng)
        rr = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2 + (z - center[2]) ** 2) / radius + wob
        brain = np.isin(tissue, (4, 5))
        edema = (rr <= rng.uniform(1.5, 2.0)) & brain
        core = (rr <= 1.0) & (tissue > 0)
        necrosis = rr <= rng.uniform(0.4, 0.65)
        tissue[edema] = 6
        tissue[core] = 7
        tissue[necrosis] = 8
        labels[edema] = TUMOUR_LABELS["edema"]
        labels[core] = TUMOUR_LABELS["enhancing"]
        labels[necrosis] = TUMOUR_LABELS["necrosis"]
    return {"tissue": tissue, "tumour": labels, "affine": _affine(shape, spacing), "spacing": spacing}


def add_lesion(phantom, kind="infarct", side=1, seed=0):
    """Add a non-tumour lesion to a brain phantom in place and return its mask.

    kind is one of "infarct" (acute stroke), "periventricular" (white matter
    lesions next to the ventricles), "haemorrhage" (a deep bleed) or
    "shine_through" (a lesion with very long T2 but normal diffusion).
    side=1 puts the lesion in the patient's right hemisphere, -1 in the left.
    """
    rng = np.random.default_rng(seed)
    tissue = phantom["tissue"]
    shape, spacing = tissue.shape, phantom["spacing"]
    x, y, z = _grid(shape, spacing)
    brain = np.isin(tissue, (4, 5))
    wob = 0.1 * smooth_noise(shape, 4.0 / np.array(spacing), rng)
    if kind in ("infarct", "shine_through"):
        mask = _ellipsoid(x, y, z, (side * 50.0, 15.0, 5.0), (22.0, 28.0, 22.0), wob) & brain
    elif kind == "haemorrhage":
        mask = _ellipsoid(x, y, z, (side * 24.0, 0.0, 2.0), (12.0, 16.0, 12.0), wob) & brain
    elif kind == "periventricular":
        mask = np.zeros(shape, bool)
        for _ in range(6):
            s = rng.choice((-1, 1))
            c = (s * rng.uniform(14.0, 18.0), rng.uniform(-18.0, 22.0), rng.uniform(-2.0, 10.0))
            r = rng.uniform(2.5, 5.0)
            mask |= _ellipsoid(x, y, z, c, (r, r * 1.6, r))
        mask &= tissue == 5
    else:
        raise ValueError(f"unknown lesion kind {kind}")
    tissue[mask] = LESION_LABELS[kind]
    return mask


def make_head_ct(tissue, haemorrhage_hu=70.0, noise_hu=4.0, seed=0):
    """Non-contrast head CT (HU) from a brain tissue map.

    haemorrhage_hu sets the density of label 11: about 60 to 80 HU when acute,
    close to brain (30 to 40 HU) when subacute and near CSF when chronic.
    """
    rng = np.random.default_rng(seed)
    hu = np.full(tissue.shape, -1000.0, dtype=np.float32)
    for label, value in HEAD_CT_HU.items():
        hu[tissue == label] = haemorrhage_hu if label == 11 else value
    hu = ndimage.gaussian_filter(hu, 0.6)
    hu += noise_hu * ndimage.gaussian_filter(rng.standard_normal(tissue.shape), 0.7) * 2.0
    return np.clip(hu, -1024, 3071).astype(np.float32)


def flair_null_ti(t1_csf=4000.0, tr=9000.0):
    """Inversion time that nulls a tissue with the given T1 in an IR sequence."""
    return -t1_csf * np.log((1.0 + np.exp(-tr / t1_csf)) / 2.0)


def mri_signal(t1, t2, pd, kind="SE", tr=500.0, te=15.0, ti=None):
    """Steady-state magnitude signal of spin-echo (SE) or inversion-recovery (IR) sequences."""
    t1 = np.asarray(t1, dtype=float)
    t2 = np.asarray(t2, dtype=float)
    pd = np.asarray(pd, dtype=float)
    if kind == "SE":
        return pd * (1.0 - np.exp(-tr / t1)) * np.exp(-te / t2)
    if kind == "IR":
        ti = flair_null_ti(tr=tr) if ti is None else ti
        return pd * np.abs(1.0 - 2.0 * np.exp(-ti / t1) + np.exp(-tr / t1)) * np.exp(-te / t2)
    raise ValueError(f"unknown sequence kind {kind}")


def simulate_mri(tissue, sequence="T1", noise=0.02, bias=0.0, blur=0.6, seed=0):
    """Turn a tissue map into an MR image of the requested weighting.

    sequence is one of T1, T2, PD, FLAIR, T1Gd, DWI (b = 1000 s/mm2, fat
    suppressed) or ADC. The ADC map is returned in units of 1e-6 mm2/s, so
    normal white matter is about 700; every other sequence is in arbitrary units.
    """
    rng = np.random.default_rng(seed)
    if sequence in ("DWI", "ADC"):
        adc = np.zeros(tissue.shape)
        for label, value in BRAIN_ADC.items():
            adc[tissue == label] = value * 1e-3
        if sequence == "ADC":
            head = tissue > 0
            img = ndimage.gaussian_filter(adc * 1e6, blur) if blur > 0 else adc * 1e6
            img = img + noise * 1000.0 * rng.standard_normal(img.shape)
            return np.where(head & (tissue != 2), np.clip(img, 0, None), 0.0).astype(np.float32)
        b_value = 1000.0
        t1, t2, pd = (np.ones(tissue.shape), np.ones(tissue.shape), np.zeros(tissue.shape))
        for label, (_, tp) in BRAIN_TISSUES.items():
            m = tissue == label
            t1[m], t2[m], pd[m] = tp.t1, tp.t2, (0.0 if label == 1 else tp.pd)
        img = mri_signal(t1, t2, pd, kind="SE", tr=4000.0, te=90.0) * np.exp(-b_value * adc)
        if blur > 0:
            img = ndimage.gaussian_filter(img, blur * 1.5)
        sigma = noise * np.percentile(img[tissue > 0], 99)
        img = np.sqrt((img + sigma * rng.standard_normal(img.shape)) ** 2 + (sigma * rng.standard_normal(img.shape)) ** 2)
        return (1000.0 * img / np.percentile(img, 99.9)).astype(np.float32)
    params = dict(SEQUENCES[sequence])
    use_gd = params.pop("contrast_agent", False)
    t1 = np.ones(tissue.shape)
    t2 = np.ones(tissue.shape)
    pd = np.zeros(tissue.shape)
    for label, (_, tp) in BRAIN_TISSUES.items():
        m = tissue == label
        t1[m] = GADOLINIUM_T1.get(label, tp.t1) if use_gd else tp.t1
        t2[m] = tp.t2
        pd[m] = tp.pd
    img = mri_signal(t1, t2, pd, **params)
    texture = 1.0 + 0.03 * smooth_noise(tissue.shape, 1.0, rng)
    img = img * texture
    if blur > 0:
        img = ndimage.gaussian_filter(img, blur)
    if bias > 0:
        field = np.exp(bias * smooth_noise(tissue.shape, np.array(tissue.shape) / 4.0, rng))
        img = img * field
    if noise > 0:
        sigma = noise * np.percentile(img[tissue > 0], 99)
        real = img + sigma * rng.standard_normal(img.shape)
        imag = sigma * rng.standard_normal(img.shape)
        img = np.sqrt(real**2 + imag**2)
    return (1000.0 * img / np.percentile(img, 99.9)).astype(np.float32)


def simulate_low_field(image, factor=2.0, snr_drop=3.0, seed=0):
    """Mimic a low-field acquisition: lower resolution and lower SNR."""
    rng = np.random.default_rng(seed)
    low = ndimage.zoom(ndimage.gaussian_filter(image, factor / 2.0), 1.0 / factor, order=1)
    low = ndimage.zoom(low, np.array(image.shape) / np.array(low.shape), order=1)
    sigma = snr_drop * 0.02 * np.percentile(image, 99)
    noisy = np.sqrt((low + sigma * rng.standard_normal(low.shape)) ** 2 + (sigma * rng.standard_normal(low.shape)) ** 2)
    return noisy.astype(np.float32)


def make_ct_phantom(spacing=(1.0, 1.0, 2.5), fov=(400.0, 300.0, 320.0), lesion=True, noise_hu=12.0, seed=0):
    """Return a dict with a portal-venous-phase contrast CT volume (HU), a tissue map, an organ label map and an RAS affine."""
    rng = np.random.default_rng(seed)
    spacing = tuple(float(s) for s in spacing)
    shape = tuple(int(round(f / s)) for f, s in zip(fov, spacing))
    x, y, z = _grid(shape, spacing)
    T = {k: v[0] for k, v in CT_TISSUES.items()}
    s = rng.uniform(0.92, 1.06)
    tissue = np.zeros(shape, dtype=np.uint8)

    body_a, body_b = 165.0 * s, 115.0 * s
    body = (x / body_a) ** 2 + (y / body_b) ** 2 <= 1.0
    inner = (x / (body_a - 18)) ** 2 + (y / (body_b - 14)) ** 2 <= 1.0
    tissue[body] = T["fat"]
    tissue[inner] = T["soft_tissue"]

    thorax = z > 20.0
    for side in (-1, 1):
        lung = _ellipsoid(x, y, z, (side * 75.0 * s, 5.0, 115.0), (60.0 * s, 80.0 * s, 110.0))
        tissue[lung & thorax & inner] = T["lung"]
    heart = _ellipsoid(x, y, z, (-15.0, 30.0, 75.0), (55.0, 45.0, 45.0))
    tissue[heart & inner] = T["heart"]

    liver_c = (70.0 * s, 10.0, 0.0)
    liver = _ellipsoid(x, y, z, liver_c, (85.0 * s, 75.0 * s, 70.0), 0.04 * smooth_noise(shape, 4, rng))
    tissue[liver & inner & (tissue != T["lung"])] = T["liver"]
    spleen = _ellipsoid(x, y, z, (-85.0 * s, -35.0, 10.0), (30.0, 45.0, 50.0))
    tissue[spleen & inner] = T["spleen"]
    for side in (-1, 1):
        kidney = _ellipsoid(x, y, z, (side * 65.0 * s, -55.0, -70.0), (28.0, 25.0, 55.0))
        tissue[kidney & inner] = T["kidney"]
    aorta = ((x + 20.0) ** 2 + (y + 45.0) ** 2) <= 12.0**2
    tissue[aorta & inner] = T["aorta"]

    spine_r = np.sqrt(x**2 + (y + 80.0) ** 2)
    tissue[(spine_r <= 20.0) & inner] = T["cortical_bone"]
    tissue[(spine_r <= 15.0) & inner] = T["bone_marrow"]
    for zc in np.arange(30.0, 160.0, 25.0):
        rib_shell = (x / (body_a - 22)) ** 2 + (y / (body_b - 18)) ** 2
        rib = (np.abs(rib_shell - 0.93) < 0.04) & (np.abs(z - zc) < 5.0) & (y < 60)
        tissue[rib & inner] = T["cortical_bone"]

    organs = np.zeros(shape, dtype=np.uint8)
    organs[tissue == T["liver"]] = CT_ORGAN_LABELS["liver"]
    organs[tissue == T["spleen"]] = CT_ORGAN_LABELS["spleen"]
    organs[tissue == T["kidney"]] = CT_ORGAN_LABELS["kidney"]

    if lesion:
        liv = np.argwhere(tissue == T["liver"])
        for _ in range(rng.integers(1, 4)):
            ci = liv[rng.integers(len(liv))]
            c = (x[tuple(ci)], y[tuple(ci)], z[tuple(ci)])
            r = rng.uniform(6.0, 18.0)
            les = _ellipsoid(x, y, z, c, (r, r, r)) & (tissue == T["liver"])
            tissue[les] = T["liver_lesion"]
            organs[les] = CT_ORGAN_LABELS["liver_lesion"]

    hu = np.full(shape, -1000.0, dtype=np.float32)
    for name, (label, value) in CT_TISSUES.items():
        hu[tissue == label] = value
    hu += 8.0 * smooth_noise(shape, 1.5, rng) * (tissue > 0)
    hu = ndimage.gaussian_filter(hu, 0.7)
    hu += noise_hu * rng.standard_normal(shape)
    hu = np.clip(hu, -1024, 3071).astype(np.float32)
    return {"hu": hu, "tissue": tissue, "organs": organs, "affine": _affine(shape, spacing), "spacing": spacing}
