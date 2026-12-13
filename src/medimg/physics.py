"""Small numerical models of CT and MRI image formation."""

from __future__ import annotations

import numpy as np
from skimage.transform import iradon, radon

GYROMAGNETIC_MHZ_PER_T = 42.577
MU_WATER_70KEV = 0.193
MU_AIR = 0.0


def hounsfield(mu, mu_water=MU_WATER_70KEV, mu_air=MU_AIR):
    return 1000.0 * (np.asarray(mu) - mu_water) / (mu_water - mu_air)


def attenuation_from_hu(hu, mu_water=MU_WATER_70KEV):
    return mu_water * (1.0 + np.asarray(hu) / 1000.0)


def beer_lambert(i0, mu, length_cm):
    return i0 * np.exp(-np.asarray(mu) * length_cm)


def sinogram(image, n_angles=180):
    theta = np.linspace(0.0, 180.0, n_angles, endpoint=False)
    return radon(image, theta=theta, circle=True), theta


def reconstruct(sino, theta, filtered=True):
    return iradon(sino, theta=theta, filter_name="ramp" if filtered else None, circle=True)


def larmor_mhz(b0_tesla):
    return GYROMAGNETIC_MHZ_PER_T * b0_tesla


def t1_recovery(t_ms, t1_ms):
    return 1.0 - np.exp(-np.asarray(t_ms) / t1_ms)


def t2_decay(t_ms, t2_ms):
    return np.exp(-np.asarray(t_ms) / t2_ms)


def fft2c(image):
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(image), norm="ortho"))


def ifft2c(kspace):
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(kspace), norm="ortho"))


def cartesian_mask(shape, acceleration=4, center_fraction=0.08, seed=0):
    """Random phase-encode line mask with a fully sampled centre, as in fastMRI."""
    rng = np.random.default_rng(seed)
    n = shape[1]
    n_center = int(round(n * center_fraction))
    prob = (n / acceleration - n_center) / (n - n_center)
    lines = rng.uniform(size=n) < prob
    start = (n - n_center) // 2
    lines[start:start + n_center] = True
    return np.broadcast_to(lines[None, :], shape).copy()
