"""Regenerate the figures in figures/ from real sample scans (medimg.sample_data) and schematics.

Usage: python scripts/make_figures.py [--out figures]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches
from scipy import ndimage

from medimg import physics, preprocessing as pp, sample_data as sd, synthetic as syn
from medimg.metrics import dice, hausdorff95
from medimg.visualization import get_slice, label_cmap, overlay, show_slice

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white"})

BLUE, RED, GREEN, ORANGE, PURPLE, GREY = "#4363d8", "#e6194b", "#3cb44b", "#f58231", "#911eb4", "#808080"


def save(fig, out, name):
    fig.savefig(out / name)
    plt.close(fig)
    print("wrote", name)


def build_data():
    names = ("head_ct", "head_ct_electrodes", "chest_ct", "abdomen_ct", "abdomen_ct_labels", "volunteer_t1", "volunteer_t2",
             "volunteer_pd", "stroke_t1", "stroke_t2", "stroke_flair", "t1_gd", "t1_raw", "brats_pat0001_flair",
             "brats_pat0001_t1c", "brats_pat0001_label", "brats_pat0001_mask")
    data = {}
    for name in names:
        arr, aff, sp = sd.load(name)
        data[name] = {"img": arr, "affine": aff, "spacing": sp}
    lab = data["brats_pat0001_label"]["img"]
    data["brats_k"] = int(np.argmax((lab > 0).sum(axis=(0, 1))))
    return data


def crop_box(img, threshold, margin=4):
    ys, xs = np.nonzero(img > threshold)
    return slice(max(ys.min() - margin, 0), ys.max() + margin + 1), slice(max(xs.min() - margin, 0), xs.max() + margin + 1)


def matching_index(src, dst, index, axis=2):
    """Index along `axis` of dst that is closest in world space to slice `index` of src."""
    centre = (np.array(src["img"].shape) - 1) / 2.0
    centre[axis] = index
    world = src["affine"] @ np.r_[centre, 1.0]
    return int(round((np.linalg.inv(dst["affine"]) @ world)[axis]))


CHEST_Z = 140
ABDO_Z = 70
HEAD_Z = 176
VOL_Z = 110


def chest_square(data, size=256):
    hu = get_slice(data["chest_ct"]["img"], "axial", CHEST_Z)
    n = max(hu.shape)
    sq = np.full((n, n), -1000.0)
    r0, c0 = (n - hu.shape[0]) // 2, (n - hu.shape[1]) // 2
    sq[r0:r0 + hu.shape[0], c0:c0 + hu.shape[1]] = np.clip(hu, -1000, None)
    sq = ndimage.zoom(sq, size / n, order=1)
    yy, xx = np.mgrid[:size, :size]
    sq[np.hypot(yy - (size - 1) / 2, xx - (size - 1) / 2) > size / 2 - 1] = -1000.0
    pixel_cm = data["chest_ct"]["spacing"][0] * n / size / 10.0
    return sq, pixel_cm


def fig_planes(out, data):
    v = data["volunteer_t1"]
    vol = v["img"]
    centre = (vol.shape[0] // 2, vol.shape[1] // 2 + 10, VOL_Z)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    labels = {"axial": ("A", "P", "R", "L"), "coronal": ("S", "I", "R", "L"), "sagittal": ("S", "I", "A", "P")}
    for ax, plane, idx in zip(axes, ("axial", "coronal", "sagittal"), (centre[2], centre[1], centre[0])):
        show_slice(ax, vol, plane, idx, spacing=v["spacing"], vmin=0, vmax=np.percentile(vol, 99.5))
        top, bottom, left, right = labels[plane]
        kw = dict(color="yellow", fontsize=13, fontweight="bold", transform=ax.transAxes, ha="center", va="center")
        ax.text(0.5, 0.96, top, **kw)
        ax.text(0.5, 0.04, bottom, **kw)
        ax.text(0.04, 0.5, left, **kw)
        ax.text(0.96, 0.5, right, **kw)
        ax.set_title({"axial": "Axial (transverse): seen from the feet",
                      "coronal": "Coronal (frontal): seen from the front",
                      "sagittal": "Sagittal (side): seen from the left"}[plane])
    fig.suptitle("The three standard planes in a real T1-weighted head MRI. R/L right/left, A/P anterior/posterior, S/I superior/inferior", fontsize=10)
    save(fig, out, "01_anatomical_planes.png")


def fig_ct_reconstruction(out, data):
    hu, _ = chest_square(data)
    mu = physics.attenuation_from_hu(hu).clip(0)
    sino, theta = physics.sinogram(mu, 360)
    bp = physics.reconstruct(sino, theta, filtered=False)
    fbp = physics.reconstruct(sino, theta, filtered=True)
    sparse_sino, sparse_theta = physics.sinogram(mu, 20)
    sparse = physics.reconstruct(sparse_sino, sparse_theta)
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.9))
    axes[0].imshow(hu, cmap="gray", vmin=-160, vmax=240)
    axes[0].set_title("(a) real chest CT slice (HU)")
    axes[1].imshow(sino, cmap="gray", aspect="auto", extent=(0, 180, -1, 1))
    axes[1].set_title("(b) its sinogram: one column per angle")
    axes[1].set_xlabel("projection angle (degrees)")
    axes[1].set_ylabel("detector position")
    axes[2].imshow(bp, cmap="gray")
    axes[2].set_title("(c) plain back-projection: blurred")
    axes[3].imshow(physics.hounsfield(fbp), cmap="gray", vmin=-160, vmax=240)
    axes[3].set_title("(d) filtered back-projection")
    axes[4].imshow(physics.hounsfield(sparse), cmap="gray", vmin=-160, vmax=240)
    axes[4].set_title("(e) only 20 angles: streaks")
    for ax in axes[[0, 2, 3, 4]]:
        ax.axis("off")
    fig.suptitle("Projections simulated from a real CT slice and reconstructed with medimg.physics", fontsize=10, y=1.06)
    save(fig, out, "03_ct_sinogram_reconstruction.png")


def fig_windowing(out, data):
    hu = data["chest_ct"]["img"]
    img = get_slice(hu, "axial", CHEST_Z)
    box_ = crop_box(img, -500)
    img = img[box_]
    fig, axes = plt.subplots(2, 4, figsize=(15, 5.6), gridspec_kw={"height_ratios": [1.15, 1]})
    settings = [("No window (-1024 to 3071)", None), ("Mediastinum L50 W350", (50, 350)),
                ("Lung L-600 W1500", (-600, 1500)), ("Bone L400 W1800", (400, 1800))]
    for col, (name, lw) in enumerate(settings):
        if lw is None:
            axes[0, col].imshow(img, cmap="gray", vmin=-1024, vmax=3071)
        else:
            axes[0, col].imshow(pp.apply_window(img, *lw), cmap="gray", vmin=0, vmax=1)
        axes[0, col].set_title(name)
        axes[0, col].axis("off")
        x = np.linspace(-1100, 2000, 500)
        y = (np.clip(x, -1024, 3071) + 1024) / 4095 if lw is None else pp.apply_window(x, *lw)
        axes[1, col].plot(x, y, color=BLUE, lw=2)
        axes[1, col].set_xlabel("HU")
        axes[1, col].set_ylabel("display grey level")
        axes[1, col].set_ylim(-0.05, 1.05)
        axes[1, col].grid(alpha=0.3)
    fig.suptitle("Windowing a real contrast-enhanced chest CT: the same HU data shown four ways (L = level, W = width)")
    fig.tight_layout()
    save(fig, out, "05_ct_windowing.png")


def fig_ct_views(out, data):
    ct, lab = data["abdomen_ct"], data["abdomen_ct_labels"]["img"]
    hu = pp.window(ct["img"], "abdomen")
    sp = ct["spacing"]
    liver = np.argwhere(lab == sd.ABDOMEN_LABELS["liver"])
    kidney = np.argwhere(lab == sd.ABDOMEN_LABELS["left kidney"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
    overlay(axes[0], hu, lab, "axial", ABDO_Z, sp, 0, 1, alpha=0.4, title="axial")
    overlay(axes[1], hu, lab, "coronal", int(liver[:, 1].mean()), sp, 0, 1, alpha=0.4, title="coronal")
    overlay(axes[2], hu, lab, "sagittal", int(kidney[:, 0].mean()), sp, 0, 1, alpha=0.4, title="sagittal (through the left kidney)")
    present = [n for n, v in sd.ABDOMEN_LABELS.items() if (lab == v).any()]
    handles = [patches.Patch(color=label_cmap().colors[sd.ABDOMEN_LABELS[n]], label=n) for n in present]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=8)
    fig.suptitle("Real contrast-enhanced abdominal CT with manual organ labels (abdomen window L40 W400). Note the 5 mm slices in coronal and sagittal views")
    fig.subplots_adjust(bottom=0.14)
    save(fig, out, "06_ct_organ_labels.png")


def fig_mri_contrasts(out, data):
    v1, v2, vpd = data["volunteer_t1"], data["volunteer_t2"], data["volunteer_pd"]
    k_pd = vpd["img"].shape[2] // 2 + 6
    k_vol = matching_index(vpd, v1, k_pd)
    ks = 86
    panels = [
        (v1["img"], k_vol, v1["spacing"], "T1-weighted\nCSF dark, white > grey"),
        (v2["img"], k_vol, v2["spacing"], "T2-weighted\nCSF bright, grey > white"),
        (vpd["img"], k_pd, vpd["spacing"], "Proton density\nlittle T1 or T2 contrast"),
        (data["t1_gd"]["img"], data["t1_gd"]["img"].shape[2] // 2 + 8, data["t1_gd"]["spacing"], "T1 + gadolinium (another person)\nvessels and dura enhance"),
        (data["stroke_t1"]["img"], ks, data["stroke_t1"]["spacing"], "T1-weighted\nold infarct dark"),
        (data["stroke_t2"]["img"], ks, data["stroke_t2"]["spacing"], "T2-weighted\ninfarct and CSF both bright"),
        (data["stroke_flair"]["img"], ks, data["stroke_flair"]["spacing"], "FLAIR\nCSF dark, injury stays bright"),
        (data["brats_pat0001_t1c"]["img"], data["brats_k"], (1, 1, 1), "T1 + gadolinium in a glioma\nenhancing tumour rim"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(17, 9))
    for ax, (vol, k, sp, title) in zip(axes.ravel(), panels):
        img = get_slice(vol, "axial", k)
        lo = 0 if vol.min() >= 0 else np.percentile(img, 1)
        show_slice(ax, vol, "axial", k, sp, vmin=lo, vmax=np.percentile(img, 99.7), title=title)
    axes[0, 0].text(-0.08, 0.5, "healthy volunteer", transform=axes[0, 0].transAxes, rotation=90, va="center", ha="center", fontsize=12, fontweight="bold")
    axes[1, 0].text(-0.08, 0.5, "chronic stroke patient", transform=axes[1, 0].transAxes, rotation=90, va="center", ha="center", fontsize=12, fontweight="bold")
    fig.suptitle("Real MRI: the anatomy is the same within each row; only the sequence changes the contrast")
    fig.tight_layout()
    save(fig, out, "08_mri_contrasts.png")


def fig_kspace(out, data):
    img = get_slice(data["volunteer_t2"]["img"], "axial", VOL_Z).astype(float)
    img = img / img.max()
    k = physics.fft2c(img)
    ny, nx = k.shape
    yy, xx = np.mgrid[:ny, :nx]
    r = np.hypot(yy - ny / 2, xx - nx / 2)
    centre_only = physics.ifft2c(k * (r < 12)).real
    edges_only = np.abs(physics.ifft2c(k * (r >= 12)))
    mask = physics.cartesian_mask(k.shape, acceleration=4, center_fraction=0.08, seed=0)
    under = np.abs(physics.ifft2c(k * mask))
    fig, axes = plt.subplots(2, 4, figsize=(15, 9))
    axes[0, 0].imshow(img, cmap="gray")
    axes[0, 0].set_title("(a) real T2-weighted slice")
    axes[0, 1].imshow(np.log1p(np.abs(k) * 50), cmap="magma")
    axes[0, 1].set_title("(b) its k-space (log magnitude)")
    axes[0, 2].imshow(np.log1p(np.abs(k * (r < 12)) * 50), cmap="magma")
    axes[0, 2].set_title("(c) keep only the centre of k-space")
    axes[0, 3].imshow(centre_only, cmap="gray")
    axes[0, 3].set_title("(d) result: contrast, no detail")
    axes[1, 0].imshow(edges_only, cmap="gray")
    axes[1, 0].set_title("(e) keep only the periphery:\nedges, no contrast")
    axes[1, 1].imshow(mask, cmap="gray")
    axes[1, 1].set_title("(f) 4x undersampling mask\n(phase-encode lines kept)")
    axes[1, 2].imshow(under, cmap="gray")
    axes[1, 2].set_title("(g) zero-filled 4x reconstruction:\naliasing")
    axes[1, 3].imshow(np.abs(under - img), cmap="inferno")
    axes[1, 3].set_title("(h) error map |g - a|")
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle("MRI measures spatial frequencies (k-space). The image is its inverse Fourier transform")
    fig.tight_layout()
    save(fig, out, "09_mri_kspace.png")


def fig_mri_artifacts(out, data):
    img = get_slice(data["volunteer_t1"]["img"], "axial", VOL_Z).astype(float)
    img /= img.max()
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[: img.shape[0], : img.shape[1]]
    bias = np.exp(0.7 * (xx / img.shape[1] - 0.5) + 0.5 * (yy / img.shape[0] - 0.5))
    k = physics.fft2c(img)
    motion = k.copy()
    lines = rng.choice(img.shape[1], img.shape[1] // 5, replace=False)
    ky = (np.arange(img.shape[0]) - img.shape[0] / 2)[:, None]
    motion[:, lines] *= np.exp(-2j * np.pi * ky * 4 / img.shape[0])
    motion = np.abs(physics.ifft2c(motion))
    trunc = np.zeros_like(k)
    c0, c1 = img.shape[0] // 2, img.shape[1] // 2
    trunc[c0 - 32:c0 + 32, c1 - 32:c1 + 32] = k[c0 - 32:c0 + 32, c1 - 32:c1 + 32]
    gibbs = np.abs(physics.ifft2c(trunc))
    wrap_k = np.zeros_like(k)
    wrap_k[:, ::2] = k[:, ::2]
    wrap = np.abs(physics.ifft2c(wrap_k))
    noisy = np.abs(img + 0.08 * (rng.standard_normal(img.shape) + 1j * rng.standard_normal(img.shape)))
    panels = [(img, "(a) real T1, as acquired"), (img * bias, "(b) bias field (shading)"), (noisy, "(c) low SNR (Rician noise)"),
              (motion, "(d) motion: ghost copies"), (gibbs, "(e) Gibbs ringing at edges"), (wrap, "(f) wrap-around (FOV too small)")]
    fig, axes = plt.subplots(1, 6, figsize=(18, 3.9))
    for ax, (im, title) in zip(axes, panels):
        ax.imshow(im, cmap="gray", vmin=0, vmax=np.percentile(im, 99.5))
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle("MRI artifacts (b to f) simulated on a real T1-weighted slice", fontsize=10)
    save(fig, out, "10_mri_artifacts.png")


def fig_ct_artifacts(out, data):
    hu, pix_cm = chest_square(data)
    mu = physics.attenuation_from_hu(hu).clip(0)
    rng = np.random.default_rng(0)

    def scan(m, i0, n_angles=360):
        sino, theta = physics.sinogram(m, n_angles)
        counts = rng.poisson(i0 * np.exp(-sino * pix_cm)).clip(1, None)
        return physics.hounsfield(physics.reconstruct(-np.log(counts / i0) / pix_cm, theta))

    standard = scan(mu, 1e6)
    low = scan(mu, 2e4)
    el = data["head_ct_electrodes"]
    metal = get_slice(el["img"], "axial", 40)
    chest = data["chest_ct"]
    j = chest["img"].shape[1] // 2
    thick = ndimage.uniform_filter1d(chest["img"], size=8, axis=2)
    fig, axes = plt.subplots(1, 5, figsize=(19, 4.3))
    for ax, im, title in zip(axes[:2], (standard, low), ("(a) standard dose (simulated)", "(b) very low dose: noise (simulated)")):
        ax.imshow(im, cmap="gray", vmin=-160, vmax=240)
        ax.set_title(title)
        ax.axis("off")
    axes[2].imshow(pp.apply_window(metal, 40, 160)[crop_box(metal, -500)], cmap="gray")
    axes[2].set_title("(c) REAL metal streaks:\nsubdural electrodes, head CT")
    axes[2].axis("off")
    show_slice(axes[3], pp.window(chest["img"], "mediastinum"), "coronal", j, chest["spacing"], vmin=0, vmax=1, title="(d) real 1.5 mm slices")
    show_slice(axes[4], pp.window(thick, "mediastinum"), "coronal", j, chest["spacing"], vmin=0, vmax=1, title="(e) averaged to 12 mm:\npartial volume blur")
    fig.suptitle("CT artifacts: (a, b) simulated from a real chest slice, (c) a real scan with metal, (d, e) a real scan before and after slab averaging", y=1.06)
    save(fig, out, "11_ct_artifacts.png")


def fig_voxel_spacing(out, data):
    v1, pd_ = data["volunteer_t1"], data["volunteer_pd"]
    j1 = v1["img"].shape[1] // 2 + 10
    j2 = matching_index(v1, pd_, j1, axis=1)
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.4))
    show_slice(axes[0], v1["img"], "coronal", j1, v1["spacing"], title="(a) 3D T1: 0.9 mm isotropic")
    show_slice(axes[1], pd_["img"], "coronal", j2, pd_["spacing"], title="(b) 2D PD: 0.86 x 0.86 x 2.4 mm\ncorrect aspect (blocky top to bottom)")
    show_slice(axes[2], pd_["img"], "coronal", j2, (1, 1, 1), title="(c) same PD, spacing ignored\n(head looks squashed)")
    ax = axes[3]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect("equal")
    ax.axis("off")
    for i in range(4):
        for jj in range(4):
            ax.add_patch(patches.Rectangle((0.5 + i * 1.0, 5.5 + jj * 1.0), 1, 1, fc="#cfe2f3", ec="k"))
    for i in range(4):
        ax.add_patch(patches.Rectangle((5.5 + i * 1.0, 1.0), 1, 5, fc="#f4cccc", ec="k"))
    ax.text(2.5, 5.0, "isotropic voxels\n1 x 1 x 1 mm", ha="center", va="top", fontsize=9)
    ax.text(7.5, 0.6, "anisotropic voxels\n1 x 1 x 5 mm", ha="center", va="top", fontsize=9)
    ax.set_title("(d) voxels are small boxes, not points")
    fig.suptitle("Real scans of the same volunteer acquired with different voxel sizes", fontsize=10)
    save(fig, out, "12_voxel_spacing.png")


def fig_orientation_pitfall(out, data):
    vol = data["brats_pat0001_flair"]["img"]
    k = data["brats_k"]
    raw = vol[:, :, k]
    correct = get_slice(vol, "axial", k)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    axes[0].imshow(raw, cmap="gray", vmin=-2, vmax=5)
    axes[0].set_title("(a) plt.imshow(volume[:, :, k])\nrotated 90 degrees: rows are x, not y")
    axes[1].imshow(np.flipud(raw.T), cmap="gray", vmin=-2, vmax=5)
    axes[1].set_title("(b) transposed and flipped up-down\nneurological view: patient's right on screen right")
    axes[2].imshow(correct, cmap="gray", vmin=-2, vmax=5)
    axes[2].set_title("(c) radiological view (standard)\npatient's right on screen left")
    for ax in axes:
        ax.axis("off")
    for ax, (left, right) in ((axes[2], ("R", "L")), (axes[1], ("L", "R"))):
        ax.text(0.03, 0.5, left, color="yellow", fontsize=14, fontweight="bold", transform=ax.transAxes)
        ax.text(0.93, 0.5, right, color="yellow", fontsize=14, fontweight="bold", transform=ax.transAxes)
    fig.suptitle("A real glioma (BraTS FLAIR). The tumour is in the same place in all three: only the display differs. Always check the axis codes")
    save(fig, out, "14_orientation_pitfall.png")


def fig_preprocessing(out, data):
    t = data["t1_raw"]
    raw = t["img"]
    mask = pp.foreground_mask(raw)
    corrected, field = pp.n4_bias_correction(raw, mask, shrink=4, iterations=(40, 30, 20))
    norm = pp.zscore(corrected, mask) * mask
    cropped, box_ = pp.crop_to_foreground(norm, mask, margin=4)
    norm_show = np.where(mask, norm, -2.0)
    cropped_show = np.where(mask[box_], cropped, -2.0)
    k = 172
    fig, axes = plt.subplots(2, 5, figsize=(18, 7.4), gridspec_kw={"height_ratios": [2, 1]})
    panels = [(raw, "(a) real raw T1 head scan"), (field, "(b) bias field estimated by N4"), (corrected, "(c) bias corrected"),
              (norm_show, "(d) z-score in head mask"), (cropped_show, "(e) cropped to the head")]
    for col, (vol, title) in enumerate(panels):
        kk = k - box_[2].start if col == 4 else k
        lims = {1: (None, None), 3: (-2, 4), 4: (-2, 4)}[col] if col in (1, 3, 4) else (0, np.percentile(vol[mask], 99.5))
        show_slice(axes[0, col], vol, "axial", kk, t["spacing"], cmap="viridis" if col == 1 else "gray",
                   vmin=lims[0], vmax=lims[1], title=title)
        if col != 1:
            values = cropped[mask[box_] > 0] if col == 4 else (norm if col == 3 else vol)[mask > 0]
            axes[1, col].hist(values, bins=120, color=BLUE)
            axes[1, col].set_yticks([])
            axes[1, col].set_xlabel("intensity inside the head")
        else:
            axes[1, col].axis("off")
    fig.suptitle("A typical MRI preprocessing chain on a real T1 scan (OpenNeuro ds000031). Bottom row: intensity histograms inside the head")
    fig.tight_layout()
    save(fig, out, "16_mri_preprocessing.png")


def fig_histograms(out, data):
    ct = data["chest_ct"]["img"]
    a, b = data["volunteer_t1"]["img"], data["t1_raw"]["img"]
    ma, mb = pp.foreground_mask(a), pp.foreground_mask(b)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    axes[0].hist(ct[::2, ::2, ::2].ravel(), bins=300, range=(-1100, 1200), color=GREY, log=True)
    for v, name in ((-1000, "air"), (-850, "lung"), (-100, "fat"), (50, "soft tissue"), (350, "contrast"), (900, "bone")):
        axes[0].annotate(name, (v, 2e5), ha="center", fontsize=8, rotation=90)
    axes[0].set_xlabel("HU")
    axes[0].set_title("(a) real chest CT: tissue peaks at fixed HU")
    axes[1].hist(a[ma], bins=150, alpha=0.6, label="scan A (8-bit, 0 to 255)", color=BLUE, density=True)
    axes[1].hist(b[mb], bins=150, alpha=0.6, label="scan B (12-bit, 0 to 958)", color=ORANGE, density=True)
    axes[1].set_xlabel("raw MRI intensity (arbitrary units)")
    axes[1].set_title("(b) two real T1 scans: different numbers")
    axes[1].legend(fontsize=8)
    axes[2].hist(pp.zscore(a, ma)[ma], bins=150, alpha=0.6, label="scan A", color=BLUE, density=True, range=(-3, 4))
    axes[2].hist(pp.zscore(b, mb)[mb], bins=150, alpha=0.6, label="scan B", color=ORANGE, density=True, range=(-3, 4))
    axes[2].set_xlabel("z-scored intensity")
    axes[2].set_title("(c) after per-scan z-score normalisation")
    axes[2].legend()
    for ax in axes:
        ax.set_yticks([])
    save(fig, out, "17_intensity_histograms.png")


def fig_tasks(out, data):
    k = data["brats_k"]
    flair = get_slice(data["brats_pat0001_flair"]["img"], "axial", k)
    lab = get_slice(data["brats_pat0001_label"]["img"], "axial", k)
    fig, axes = plt.subplots(1, 5, figsize=(18, 4.2))
    for ax in axes[:3]:
        ax.imshow(flair, cmap="gray", vmin=-2, vmax=5)
    axes[0].set_title("Classification\n'tumour present: yes (p = 0.97)'")
    ys, xs = np.nonzero(lab)
    axes[1].add_patch(patches.Rectangle((xs.min(), ys.min()), np.ptp(xs), np.ptp(ys), fill=False, ec=RED, lw=2))
    axes[1].set_title("Detection\nbounding box + score")
    axes[2].imshow(np.ma.masked_where(lab == 0, lab), cmap=label_cmap(), vmin=0, vmax=len(label_cmap().colors) - 1, alpha=0.55)
    axes[2].set_title("Segmentation\na class for every voxel")
    t1 = get_slice(data["volunteer_t1"]["img"], "axial", VOL_Z).astype(float)
    moved = ndimage.shift(ndimage.rotate(t1, 8, reshape=False), (6, -4))
    axes[3].imshow(np.dstack([t1 / t1.max(), moved / moved.max(), t1 / t1.max()]))
    axes[3].set_title("Registration\nalign two scans (green = moving)")
    t2 = data["volunteer_t2"]["img"][:, :, VOL_Z - 4:VOL_Z + 4]
    low = syn.simulate_low_field(t2, factor=3, snr_drop=4)[:, :, 4]
    axes[4].imshow(np.hstack([np.flipud(np.fliplr(low.T)), get_slice(data["volunteer_t2"]["img"], "axial", VOL_Z)]), cmap="gray")
    axes[4].set_title("Reconstruction / enhancement\nlow quality in, high quality out")
    for ax in axes:
        ax.axis("off")
    fig.suptitle("Deep learning tasks on real scans: a BraTS glioma (left three) and a healthy volunteer (right two; degradations simulated)", fontsize=10, y=1.08)
    save(fig, out, "18_dl_tasks.png")


def fig_metrics(out, data):
    k = data["brats_k"]
    flair = get_slice(data["brats_pat0001_flair"]["img"], "axial", k)
    gt = get_slice(data["brats_pat0001_label"]["img"], "axial", k) > 0
    pred = ndimage.binary_dilation(ndimage.shift(gt.astype(float), (5, -4), order=0) > 0, iterations=2)
    pred &= flair > -1
    ys, xs = np.nonzero(gt | pred)
    box_ = (slice(ys.min() - 15, ys.max() + 15), slice(xs.min() - 15, xs.max() + 15))
    base = np.clip((flair[box_] + 2) / 7, 0, 1)
    rgb = np.dstack([base] * 3)
    g, p = gt[box_], pred[box_]
    rgb[g & p] = 0.5 * rgb[g & p] + 0.5 * np.array([0.24, 0.71, 0.29])
    rgb[p & ~g] = 0.4 * rgb[p & ~g] + 0.6 * np.array([0.90, 0.10, 0.29])
    rgb[g & ~p] = 0.4 * rgb[g & ~p] + 0.6 * np.array([0.26, 0.39, 0.85])
    n = 120
    yy, xx = np.mgrid[:n, :n]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    axes[0].imshow(rgb)
    axes[0].set_title(f"(a) real tumour label vs a shifted prediction\nDice {dice(pred, gt):.2f}, HD95 {hausdorff95(pred, gt, (1, 1)):.1f} mm")
    axes[0].legend(handles=[patches.Patch(color=c, label=l) for c, l in (((0.24, 0.71, 0.29), "true positive"), ((0.90, 0.10, 0.29), "false positive"), ((0.26, 0.39, 0.85), "false negative"))], loc="lower right", fontsize=8)
    axes[0].axis("off")
    radii = np.arange(3, 40)
    d = []
    for r in radii:
        gg = (yy - 60) ** 2 + (xx - 60) ** 2 < r**2
        pp_ = (yy - 60) ** 2 + (xx - 62) ** 2 < r**2
        d.append(dice(pp_, gg))
    axes[1].plot(radii * 2, d, color=BLUE, lw=2)
    axes[1].set_xlabel("object diameter (pixels)")
    axes[1].set_ylabel("Dice")
    axes[1].set_title("(b) the same 2-pixel shift costs\nfar more Dice on small objects")
    axes[1].grid(alpha=0.3)
    gg = (yy - 60) ** 2 + (xx - 60) ** 2 < 25**2
    pp_ = gg.copy()
    pp_[(yy - 15) ** 2 + (xx - 100) ** 2 < 4**2] = True
    rgb2 = np.ones((n, n, 3))
    rgb2[gg & pp_] = [0.24, 0.71, 0.29]
    rgb2[pp_ & ~gg] = [0.90, 0.10, 0.29]
    axes[2].imshow(rgb2)
    axes[2].set_title(f"(c) one small false blob: Dice {dice(pp_, gg):.2f} barely moves,\nHD95 jumps to {hausdorff95(pp_, gg, (1, 1)):.1f} px")
    axes[2].axis("off")
    save(fig, out, "21_segmentation_metrics.png")


def fig_augmentation(out, data):
    img = get_slice(data["brats_pat0001_flair"]["img"], "axial", data["brats_k"]).astype(float)
    img = np.clip((img + 2) / 7, 0, 1.2)
    rng = np.random.default_rng(0)
    dx = ndimage.gaussian_filter(rng.standard_normal(img.shape), 8) * 60
    dy = ndimage.gaussian_filter(rng.standard_normal(img.shape), 8) * 60
    yy, xx = np.mgrid[: img.shape[0], : img.shape[1]]
    elastic = ndimage.map_coordinates(img, [yy + dy, xx + dx], order=1)
    zoomed = ndimage.zoom(img, 1.15)
    oy, ox = (zoomed.shape[0] - img.shape[0]) // 2, (zoomed.shape[1] - img.shape[1]) // 2
    panels = [(img, "original"), (np.fliplr(img), "left-right flip"), (ndimage.rotate(img, 15, reshape=False), "rotation 15 degrees"),
              (zoomed[oy:oy + img.shape[0], ox:ox + img.shape[1]], "scaling"), (elastic, "elastic deformation"),
              (img.clip(0) ** 1.6, "gamma / contrast"), (img + 0.08 * rng.standard_normal(img.shape), "added noise"),
              (ndimage.gaussian_filter(img, 1.5), "blur (lower resolution)")]
    fig, axes = plt.subplots(2, 4, figsize=(13, 7))
    for ax, (im, title) in zip(axes.ravel(), panels):
        ax.imshow(im, cmap="gray", vmin=0, vmax=1.1)
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle("Data augmentation on a real FLAIR slice with a glioma (apply the same spatial change to the label)")
    fig.tight_layout()
    save(fig, out, "23_augmentation.png")


def fig_ct_principle(out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axes[0]
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.6, 1.6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(patches.Circle((0, 0), 1.45, fill=False, lw=8, ec="#d9d9d9"))
    ax.add_patch(patches.Ellipse((0, 0), 1.3, 0.85, fc="#f2d0b5", ec="k"))
    ax.add_patch(patches.Circle((0, -0.25), 0.1, fc="white", ec="k"))
    ax.add_patch(patches.Rectangle((-0.12, 1.15), 0.24, 0.22, fc=ORANGE, ec="k"))
    ax.text(0, 1.47, "X-ray tube", ha="center", fontsize=10)
    for t in np.linspace(-0.55, 0.55, 9):
        ax.plot([0, t * 1.9], [1.15, -1.2], color=ORANGE, lw=0.8, alpha=0.7)
    th = np.linspace(np.pi + 0.6, 2 * np.pi - 0.6, 30)
    ax.plot(1.3 * np.cos(th), 1.3 * np.sin(th) + 0.05, color=BLUE, lw=6)
    ax.text(0, -1.55, "Detector array", ha="center", fontsize=10, color=BLUE)
    ax.annotate("", xy=(1.25, 0.75), xytext=(0.75, 1.25), arrowprops=dict(arrowstyle="->", lw=2, connectionstyle="arc3,rad=-0.3"))
    ax.text(1.15, 1.15, "tube and detector\nrotate together", fontsize=9)
    ax.text(0, 0.05, "patient", ha="center", fontsize=9)
    ax.set_title("(a) CT gantry seen along the patient's long axis")

    ax = axes[1]
    x = np.linspace(0, 30, 600)
    mu = np.where(x < 2, 0.0, 0.19)
    mu = np.where((x >= 2) & (x < 4), 0.17, mu)
    mu = np.where((x >= 12) & (x < 15), 0.45, mu)
    mu = np.where((x >= 20) & (x < 24), 0.05, mu)
    mu = np.where(x >= 28, 0.0, mu)
    intensity = np.exp(-np.cumsum(mu) * (x[1] - x[0]))
    ax.fill_between(x, 0, mu / mu.max(), color=GREY, alpha=0.25, step="mid", label="attenuation coefficient mu (scaled)")
    ax.plot(x, intensity, color=RED, lw=2, label="remaining X-ray intensity I/I0")
    for a, b, name in ((2, 4, "fat"), (12, 15, "bone"), (20, 24, "lung")):
        ax.text((a + b) / 2, 0.93, name, ha="center", fontsize=9)
    ax.set_xlabel("distance along one ray through the body (cm)")
    ax.set_ylabel("relative value")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="center left", fontsize=8)
    ax.set_title("(b) Beer-Lambert law: I = I0 exp(-sum of mu along the ray)")
    save(fig, out, "02_ct_principle.png")


def fig_hounsfield(out):
    tissues = [("Air", -1000, -1000), ("Lung", -900, -500), ("Fat", -120, -60), ("Water", 0, 0), ("CSF", 0, 15),
               ("Kidney/muscle", 30, 50), ("Grey/white matter", 20, 45), ("Liver (unenhanced)", 45, 65),
               ("Fresh blood clot", 50, 80), ("Contrast-filled vessel", 150, 400), ("Cancellous bone", 300, 700),
               ("Cortical bone", 700, 2000), ("Metal", 2500, 3071)]
    fig, ax = plt.subplots(figsize=(12, 5.2))
    cmap = plt.get_cmap("gray")
    for i, (name, lo, hi) in enumerate(tissues):
        mid = (lo + hi) / 2
        colour = cmap(np.clip((mid + 1000) / 2500, 0.05, 1.0))
        width = max(hi - lo, 25)
        ax.barh(i, width, left=lo - (width - (hi - lo)) / 2, color=colour, ec="k")
        ax.text(hi + 60, i, f"{name}  ({lo} to {hi} HU)" if lo != hi else f"{name}  ({lo} HU)", va="center", fontsize=9)
    ax.set_yticks([])
    ax.set_xlim(-1100, 4200)
    ax.axvline(0, color=BLUE, ls="--", lw=1)
    ax.set_xlabel("Hounsfield units (HU)")
    ax.set_title("Typical CT numbers. Bar shade = brightness on a wide window. Values vary with scanner, kV and contrast timing")
    ax.invert_yaxis()
    save(fig, out, "04_hounsfield_scale.png")


def fig_mri_relaxation(out):
    t = np.linspace(0, 5000, 500)
    tissues = [("white matter", 600, 80, BLUE), ("grey matter", 950, 100, GREEN), ("CSF", 4000, 2000, RED), ("fat", 260, 80, ORANGE)]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    b = np.linspace(0, 7.5, 100)
    axes[0].plot(b, physics.larmor_mhz(b), color=PURPLE, lw=2)
    for f, name in ((0.064, "0.064 T"), (1.5, "1.5 T"), (3.0, "3 T"), (7.0, "7 T")):
        axes[0].plot(f, physics.larmor_mhz(f), "o", color="k")
        axes[0].annotate(f"{name}: {physics.larmor_mhz(f):.1f} MHz", (f, physics.larmor_mhz(f)), xytext=(8, -12), textcoords="offset points", fontsize=8)
    axes[0].set_xlabel("main field B0 (tesla)")
    axes[0].set_ylabel("proton resonance frequency (MHz)")
    axes[0].set_title("(a) Larmor equation: f = 42.58 MHz/T x B0")
    for name, t1, t2, c in tissues:
        axes[1].plot(t, physics.t1_recovery(t, t1), color=c, lw=2, label=f"{name} (T1 {t1} ms)")
        axes[2].plot(t[:150], physics.t2_decay(t[:150], t2), color=c, lw=2, label=f"{name} (T2 {t2} ms)")
    axes[1].axvline(500, color="k", ls="--")
    axes[1].text(520, 0.05, "short TR = 500 ms:\nbiggest T1 differences", fontsize=8)
    axes[1].set_xlabel("time after excitation (ms)")
    axes[1].set_ylabel("longitudinal magnetisation Mz/M0")
    axes[1].set_title("(b) T1 recovery")
    axes[1].legend(fontsize=8, loc="lower right")
    axes[2].axvline(100, color="k", ls="--")
    axes[2].text(105, 0.85, "long TE = 100 ms:\nbiggest T2 differences", fontsize=8)
    axes[2].set_xlabel("echo time (ms)")
    axes[2].set_ylabel("transverse magnetisation Mxy/M0")
    axes[2].set_title("(c) T2 decay")
    axes[2].legend(fontsize=8)
    fig.text(0.5, -0.02, "Approximate 1.5 T relaxation times; real values depend on field strength and measurement method.", ha="center", fontsize=8)
    save(fig, out, "07_mri_relaxation.png")


def fig_coordinates(out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, name, xdir, ydir, note in ((axes[0], "RAS+ (NIfTI, nibabel, FreeSurfer)", "R", "A", "x to the patient's Right\ny to Anterior, z to Superior"),
                                       (axes[1], "LPS+ (DICOM, ITK, SimpleITK, 3D Slicer internally)", "L", "P", "x to the patient's Left\ny to Posterior, z to Superior")):
        ax.set_xlim(-2.2, 2.2)
        ax.set_ylim(-2.2, 2.2)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.add_patch(patches.Ellipse((0, 0), 2.6, 2.0, fc="#f2d0b5", ec="k"))
        ax.add_patch(patches.Ellipse((0, 1.05), 0.5, 0.3, fc="#f2d0b5", ec="k"))
        ax.text(0, 1.45, "nose (anterior)", ha="center", fontsize=8)
        ax.text(-1.45, 0, "patient's\nright", ha="right", va="center", fontsize=8)
        ax.text(1.45, 0, "patient's\nleft", ha="left", va="center", fontsize=8)
        sx = -1 if xdir == "R" else 1
        sy = 1 if ydir == "A" else -1
        ax.annotate("", xy=(sx * 1.0, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", lw=2.5, color=RED))
        ax.annotate("", xy=(0, sy * 0.8), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", lw=2.5, color=GREEN))
        ax.plot(0, 0, "o", ms=12, mfc="white", mec=BLUE, mew=2)
        ax.plot(0, 0, "o", ms=3, color=BLUE)
        ax.text(sx * 1.05, -0.2, f"+x ({xdir})", color=RED, ha="center", fontweight="bold")
        ax.text(0.15, sy * 0.85, f"+y ({ydir})", color=GREEN, fontweight="bold")
        ax.text(0.15, -0.2, "+z (S) out of page", color=BLUE, fontsize=8)
        ax.set_title(name, fontsize=10)
        ax.text(0, -1.8, note, ha="center", fontsize=9)
    fig.suptitle("Axial view from the feet. RAS and LPS differ by flipping x and y: (x, y, z)_LPS = (-x, -y, z)_RAS")
    save(fig, out, "13_coordinate_systems.png")


def box(ax, xy, w, h, text, fc, fs=9, ha="center"):
    ax.add_patch(patches.FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec="k"))
    ax.text(xy[0] + (w / 2 if ha == "center" else 0.1), xy[1] + h / 2, text, ha=ha, va="center", fontsize=fs)


def fig_dicom_vs_nifti(out):
    fig, ax = plt.subplots(figsize=(14, 6.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.4)
    ax.axis("off")
    for i in range(5):
        box(ax, (0.3 + i * 0.18, 1.0 + i * 0.18), 3.6, 3.8, "", "#fff2cc")
    box(ax, (1.02, 1.72), 3.6, 3.8,
        "IM0042.dcm (one slice)\n\nHeader (tags):\nPatientID, StudyInstanceUID\nSeriesInstanceUID, Modality\nImagePositionPatient\n"
        "ImageOrientationPatient\nPixelSpacing, SliceThickness\nRescaleSlope / Intercept\n\nPixel data: 512 x 512 integers", "#fff2cc", 8)
    ax.text(2.4, 0.5, "DICOM series: a folder with one file per slice\n(plus a header in every file)", ha="center", fontsize=9)
    ax.annotate("", xy=(8.0, 3.4), xytext=(5.0, 3.4), arrowprops=dict(arrowstyle="-|>", lw=3))
    ax.text(6.5, 3.75, "sort slices by position\napply rescale (HU)\nbuild the affine", ha="center", fontsize=9)
    ax.text(6.5, 2.6, "dcm2niix, SimpleITK,\nmedimg.io.dicom_to_nifti", ha="center", fontsize=8, style="italic")
    box(ax, (8.3, 1.4), 5.2, 4.3, "", "#d9ead3")
    box(ax, (8.5, 4.3), 4.8, 1.2, "Header (348 bytes): dimensions, voxel size,\ndata type, units, qform/sform", "#ffffff", 8)
    box(ax, (8.5, 3.1), 4.8, 1.0, "Affine (4 x 4): voxel index (i, j, k) to\nworld position (x, y, z) in mm, RAS+", "#ffffff", 8)
    box(ax, (8.5, 1.6), 4.8, 1.3, "3D (or 4D) array of voxel values\ne.g. 512 x 512 x 300 float32", "#ffffff", 8)
    ax.text(10.9, 0.9, "scan.nii.gz: one file per volume", ha="center", fontsize=9)
    ax.set_title("From the hospital format (DICOM) to the research format (NIfTI)")
    save(fig, out, "15_dicom_vs_nifti.png")


def fig_2d_3d(out):
    fig = plt.figure(figsize=(14, 4.4))
    titles = ["2D: one slice at a time", "2.5D: neighbouring slices as channels", "3D: a sub-volume (patch)"]
    for i, title in enumerate(titles):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        filled = np.zeros((8, 8, 8), bool)
        if i == 0:
            filled[:, :, 4] = True
        elif i == 1:
            filled[:, :, 3:6] = True
        else:
            filled[2:7, 2:7, 2:7] = True
        colours = np.empty(filled.shape, dtype=object)
        colours[filled] = [BLUE, ORANGE, GREEN][i]
        ax.voxels(np.ones((8, 8, 8), bool), facecolors="#eeeeee10", edgecolors="#cccccc30")
        ax.voxels(filled, facecolors=colours, edgecolors="k", alpha=0.85)
        ax.set_title(title)
        ax.set_axis_off()
    fig.suptitle("How much of the volume does the network see at once? Grey cube = whole scan")
    save(fig, out, "19_2d_25d_3d.png")


def fig_unet(out):
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7)
    ax.axis("off")
    levels = [(1.0, 5.5, 16, "128^3"), (2.6, 4.2, 32, "64^3"), (4.2, 2.9, 64, "32^3"), (5.9, 1.4, 128, "16^3")]
    for x, y, c, s in levels:
        w = 0.25 + c / 160
        ax.add_patch(patches.Rectangle((x, y), w, 1.0, fc="#cfe2f3", ec="k"))
        ax.text(x + w / 2, y - 0.25, f"{c} ch, {s}", ha="center", fontsize=8)
    for (x, y, c, s) in levels[:-1]:
        mx = 13 - x - (0.25 + c / 160)
        w = 0.25 + c / 160
        ax.add_patch(patches.Rectangle((mx, y), w, 1.0, fc="#d9ead3", ec="k"))
        ax.annotate("", xy=(mx, y + 0.5), xytext=(x + w, y + 0.5), arrowprops=dict(arrowstyle="-|>", color=GREY, ls="--"))
    for (x1, y1, c1, _), (x2, y2, c2, _) in zip(levels[:-1], levels[1:]):
        ax.annotate("", xy=(x2 + 0.1, y2 + 1.0), xytext=(x1 + 0.2, y1), arrowprops=dict(arrowstyle="-|>", color=RED, lw=2))
        w2 = 0.25 + c2 / 160
        mx1 = 13 - x1 - (0.25 + c1 / 160)
        mx2 = 13 - x2 - w2 if c2 != 128 else x2
        ax.annotate("", xy=(mx1 + 0.3, y1), xytext=(mx2 + w2 - 0.1, y2 + 1.0), arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2))
    ax.text(0.2, 6.75, "input: image patch\n(C channels, e.g. T1, T1Gd, T2, FLAIR)", fontsize=9)
    ax.text(10.3, 6.75, "output: one score per class\nper voxel (softmax)", fontsize=9)
    ax.text(1.4, 0.4, "red: downsample (encoder learns 'what')", color=RED, fontsize=9)
    ax.text(1.4, 0.0, "green: upsample (decoder restores 'where')", color=GREEN, fontsize=9)
    ax.text(8.0, 0.0, "grey dashed: skip connections copy fine detail across", color=GREY, fontsize=9)
    ax.set_title("U-Net: the default architecture for medical image segmentation")
    save(fig, out, "20_unet.png")


def fig_leakage(out):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    colours = [BLUE, ORANGE, GREEN, PURPLE, RED]
    rng = np.random.default_rng(1)
    for ax, title, patient_level in ((axes[0], "Wrong: split slices at random", False), (axes[1], "Right: split by patient", True)):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")
        ax.set_title(title)
        ax.text(2.2, 5.5, "TRAIN", ha="center", fontweight="bold")
        ax.text(7.8, 5.5, "TEST", ha="center", fontweight="bold")
        ax.plot([5, 5], [0.3, 5.3], color="k", lw=1)
        for p in range(5):
            for s in range(6):
                to_test = (p == 4) if patient_level else rng.uniform() < 0.25
                x = (6.2 if to_test else 0.3) + (s % 6) * 0.55 + (0 if to_test else 0.4)
                ax.add_patch(patches.Rectangle((x, 4.4 - p * 0.95), 0.45, 0.75, fc=colours[p], ec="k"))
        ax.text(5, -0.1, "each colour = one patient, each square = one slice", ha="center", fontsize=8)
    axes[0].text(5, 5.85, "neighbouring slices of the same patient leak into test: scores look great, then fail in the clinic", ha="center", fontsize=8, color=RED)
    save(fig, out, "22_data_leakage.png")


def fig_finetune(out):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    strategies = [("Train from scratch", ["new", "new", "new", "new"], "random init,\nneeds lots of data"),
                  ("Linear probe", ["frozen", "frozen", "frozen", "new"], "only the head learns,\nvery little data"),
                  ("Partial fine-tune", ["frozen", "frozen", "tuned", "new"], "late layers adapt"),
                  ("Full fine-tune", ["tuned", "tuned", "tuned", "new"], "all layers adapt,\nsmall learning rate")]
    colour = {"new": GREEN, "frozen": "#9fc5e8", "tuned": ORANGE}
    names = ["early layers\n(edges, texture)", "middle layers", "late layers\n(shapes, parts)", "task head"]
    for ax, (title, states, note) in zip(axes, strategies):
        ax.set_xlim(0, 4)
        ax.set_ylim(0, 6)
        ax.axis("off")
        for i, (state, nm) in enumerate(zip(states, names)):
            ax.add_patch(patches.FancyBboxPatch((0.4, 0.5 + i * 1.2), 3.2, 0.9, boxstyle="round,pad=0.02", fc=colour[state], ec="k"))
            ax.text(2.0, 0.95 + i * 1.2, f"{nm}: {state}", ha="center", va="center", fontsize=8)
        ax.set_title(title)
        ax.text(2.0, 5.55, note, ha="center", fontsize=8, va="center")
    fig.suptitle("Transfer-learning strategies (blue frozen, orange updated with a small learning rate, green trained from scratch)")
    save(fig, out, "24_finetuning_strategies.png")


def fig_roadmap(out):
    steps = ["1 Anatomy and\norientation", "2 CT physics\nand HU", "3 MRI physics\nand sequences", "4 Reading CT\nand MRI",
             "5 File formats\nDICOM / NIfTI", "6 Geometry:\nspacing, affine", "7 Preprocessing", "8 Datasets",
             "9 Tasks and\narchitectures", "10 Training and\nevaluation", "11 Fine-tuning\nand transfer",
             "12 Pitfalls\nand ethics"]
    fig, ax = plt.subplots(figsize=(16, 3.6))
    ax.set_xlim(0, 24.6)
    ax.set_ylim(0, 4)
    ax.axis("off")
    fills = ["#fff2cc"] * 4 + ["#cfe2f3"] * 4 + ["#d9ead3"] * 3 + ["#f4cccc"]
    for i, (s_, f) in enumerate(zip(steps, fills)):
        x = 0.2 + i * 2.03
        y = 2.0 if i % 2 == 0 else 0.6
        box(ax, (x, y), 1.85, 1.2, s_, f, 8)
        if i:
            px = 0.2 + (i - 1) * 2.03 + 1.85
            py = 2.6 if (i - 1) % 2 == 0 else 1.2
            ax.annotate("", xy=(x, y + 0.6), xytext=(px, py), arrowprops=dict(arrowstyle="-|>", color=GREY))
    ax.text(0.2, 3.6, "understand the images", color="#b45f06", fontweight="bold")
    ax.text(8.3, 3.6, "handle the data", color=BLUE, fontweight="bold")
    ax.text(16.4, 3.6, "build and evaluate models", color=GREEN, fontweight="bold")
    ax.text(22.5, 3.6, "do it responsibly", color=RED, fontweight="bold")
    save(fig, out, "00_roadmap.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = build_data()
    fig_roadmap(out)
    fig_planes(out, data)
    fig_ct_principle(out)
    fig_ct_reconstruction(out, data)
    fig_hounsfield(out)
    fig_windowing(out, data)
    fig_ct_views(out, data)
    fig_mri_relaxation(out)
    fig_mri_contrasts(out, data)
    fig_kspace(out, data)
    fig_mri_artifacts(out, data)
    fig_ct_artifacts(out, data)
    fig_voxel_spacing(out, data)
    fig_coordinates(out)
    fig_orientation_pitfall(out, data)
    fig_dicom_vs_nifti(out)
    fig_preprocessing(out, data)
    fig_histograms(out, data)
    fig_tasks(out, data)
    fig_2d_3d(out)
    fig_unet(out)
    fig_metrics(out, data)
    fig_leakage(out)
    fig_augmentation(out, data)
    fig_finetune(out)


if __name__ == "__main__":
    main()
