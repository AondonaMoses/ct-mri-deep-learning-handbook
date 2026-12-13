"""Explainer-card figures for Chapter 4 (reading CT and MRI like a clinician), built from real sample scans.

Usage: python scripts/make_infographics.py [--out figures]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches

from scipy import ndimage

from medimg import physics, preprocessing as pp, sample_data as sd
from medimg.visualization import get_slice

plt.rcParams.update({"font.size": 10, "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "#fbf7ee"})

CREAM, INK, TEAL = "#fbf7ee", "#222222", "#2a7f86"
GOOD, BAD, ACCENT = "#2e7d32", "#c62828", "#b45f06"


def card(figsize, title):
    fig = plt.figure(figsize=figsize, facecolor=CREAM)
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, 1)
    bg.set_ylim(0, 1)
    bg.axis("off")
    bg.add_patch(patches.FancyBboxPatch((0.008, 0.01), 0.984, 0.975, boxstyle="round,pad=0,rounding_size=0.015",
                                        fc=CREAM, ec=TEAL, lw=2.5, transform=bg.transAxes))
    bg.text(0.5, 0.955, title, ha="center", va="center", fontsize=18, fontweight="bold", color=INK)
    bg.plot([0.06, 0.94], [0.915, 0.915], color=TEAL, lw=2)
    return fig, bg


def image_ax(fig, rect, img, title=None, vmin=None, vmax=None, cmap="gray"):
    ax = fig.add_axes(rect)
    ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(INK)
    if title:
        ax.set_title(title, fontsize=10, fontweight="bold")
    return ax


def lesion_slice(mask):
    return int(np.argmax(mask.sum(axis=(0, 1))))


def ring(ax, mask2d, colour="yellow"):
    ys, xs = np.nonzero(mask2d)
    if len(xs):
        cy, cx = ys.mean(), xs.mean()
        r = max(np.ptp(xs), np.ptp(ys)) / 2 + 6
        ax.add_patch(patches.Circle((cx, cy), r, fill=False, ec=colour, lw=1.8, ls="--"))


def bullet(bg, x, y, text, good=True, size=10.5):
    colour = GOOD if good else BAD
    bg.add_patch(patches.Circle((x, y), 0.008, color=colour, transform=bg.transAxes))
    bg.text(x, y, "+" if good else "x", color="white", ha="center", va="center", fontsize=8, fontweight="bold")
    bg.text(x + 0.018, y, text, va="center", fontsize=size, color=INK)


HEAD_Z = 176


def crop2d(img, threshold, margin=3):
    ys, xs = np.nonzero(img > threshold)
    return img[max(ys.min() - margin, 0):ys.max() + margin + 1, max(xs.min() - margin, 0):xs.max() + margin + 1]


def fig_ct_vs_mri(out):
    ct, _, _ = sd.load("head_ct")
    t1, _, _ = sd.load("volunteer_t1")
    fig, bg = card((15, 9.2), "CT or MRI? Strengths and weaknesses")
    bg.plot([0.5, 0.5], [0.05, 0.88], color=TEAL, lw=1.5)
    for x, name in ((0.25, "CT SCAN (X-rays)"), (0.75, "MRI SCAN (magnet + radio waves)")):
        bg.text(x, 0.87, name, ha="center", fontsize=15, fontweight="bold", color=TEAL)
    ct_sl = get_slice(ct, "axial", HEAD_Z)
    image_ax(fig, [0.04, 0.56, 0.2, 0.28], pp.window(crop2d(ct_sl, -500), "brain"), "real head CT, brain window", 0, 1)
    image_ax(fig, [0.52, 0.56, 0.19, 0.28], get_slice(t1, "sagittal", t1.shape[0] // 2), "real T1-weighted MRI, sagittal", 0, np.percentile(t1, 99.5))
    ct_good = ["Fast (seconds): fine for unstable or", "  trauma patients", "Best for bone and fractures",
               "Shows acute bleeding immediately", "Shows mass effect, herniation,", "  hydrocephalus",
               "First scan in suspected stroke", "  (to exclude bleeding)", "Cheap and widely available",
               "Intensities in physical units (HU)"]
    mri_good = ["Excellent soft-tissue contrast", "Best for brain anatomy, brainstem,", "  cerebellum, spinal cord",
                "Sees an acute stroke within minutes", "  (diffusion imaging)", "Characterises tumours, infection,",
                "  inflammation, MS plaques", "No ionising radiation", "Many sequences = many tissue properties"]
    ct_bad = ["Ionising radiation (dose matters,", "  especially for children and in pregnancy)", "Poorer soft-tissue contrast",
              "Can look normal in the first hours", "  of an ischaemic stroke", "Streaks near dense bone and metal",
              "  (posterior fossa)"]
    mri_bad = ["Slow (often 20 to 45 minutes)", "Expensive, fewer scanners", "Sensitive to patient motion",
               "Hard for claustrophobic patients", "Some metal implants and devices are", "  unsafe or need special conditions",
               "Intensities have no fixed units"]

    def column(x0, good, bad):
        y = 0.82
        bg.text(x0 + 0.215, y + 0.02, "WINS AT", fontsize=11, fontweight="bold", color=GOOD)
        y -= 0.015
        for line in good:
            if line.startswith("  "):
                bg.text(x0 + 0.233, y, line.strip(), va="center", fontsize=10.5, color=INK)
            else:
                bullet(bg, x0 + 0.215, y, line)
            y -= 0.036
        y = 0.43
        bg.text(x0 + 0.01, y, "WEAKNESSES", fontsize=11, fontweight="bold", color=BAD)
        y -= 0.04
        for line in bad:
            if line.startswith("  "):
                bg.text(x0 + 0.028, y, line.strip(), va="center", fontsize=10.5, color=INK)
            else:
                bullet(bg, x0 + 0.01, y, line, good=False)
            y -= 0.04

    column(0.03, ct_good, ct_bad)
    column(0.52, mri_good, mri_bad)
    bg.text(0.5, 0.035, "Neither is 'better'. The clinical question decides: bleeding, bone, emergencies -> CT;  subtle soft-tissue disease -> MRI.",
            ha="center", fontsize=10.5, style="italic", color=INK)
    fig.savefig(out / "25_ct_vs_mri_card.png")
    plt.close(fig)


def add_bleed(hu, centre, radii_vox, target_hu, seed=0):
    """Insert a smooth-edged haemorrhage of a given density into brain tissue of a real CT."""
    rng = np.random.default_rng(seed)
    grid = np.meshgrid(*[np.arange(n) for n in hu.shape], indexing="ij")
    r = np.sqrt(sum(((g - c) / rad) ** 2 for g, c, rad in zip(grid, centre, radii_vox)))
    r = r + 0.12 * ndimage.gaussian_filter(rng.standard_normal(hu.shape), 3) / 0.02
    brain = (hu > 15) & (hu < 60)
    core = (r <= 1.0) & ndimage.binary_closing(brain, iterations=2)
    soft = ndimage.gaussian_filter(core.astype(float), 1.0)
    background = ndimage.median_filter(np.where(brain, hu, 35.0), size=5)
    return hu + soft * (target_hu - background), core


def fig_blood_over_time(out):
    ct, _, sp = sd.load("head_ct")
    sub = ct[:, :, HEAD_Z - 30:HEAD_Z + 30].copy()
    brain = (sub > 15) & (sub < 60)
    cx, cy, _ = np.argwhere(brain).mean(axis=0)
    centre = (cx + 22 / sp[0], cy + 4 / sp[1], 30 - 3)
    radii = (11 / sp[0], 15 / sp[1], 10 / sp[2])
    fig, bg = card((15, 9.5), "CT appearance of a brain bleed over time")
    stages = [(70, "ACUTE  (hours to ~3 days)", "BRIGHT (hyperdense)", "fresh clot, 60 to 80 HU"),
              (36, "SUBACUTE  (~1 to 3 weeks)", "ISODENSE: easy to miss", "breaking down, close to brain HU"),
              (8, "CHRONIC  (> 3 weeks)", "DARK (hypodense)", "fluid-like remnant, near CSF HU")]
    for i, (target, when, look, why) in enumerate(stages):
        x = 0.04 + i * 0.32
        vol, mask = add_bleed(sub, centre, radii, target, seed=1)
        img = get_slice(vol, "axial", 30)
        ys, xs = np.nonzero(img > -500)
        box_ = (slice(ys.min() - 3, ys.max() + 4), slice(xs.min() - 3, xs.max() + 4))
        ax = image_ax(fig, [x + 0.04, 0.42, 0.22, 0.36], pp.window(img[box_], "brain"), vmin=0, vmax=1)
        ring(ax, get_slice(mask, "axial", 30)[box_])
        bg.text(x + 0.15, 0.85, when, ha="center", fontsize=12, fontweight="bold", color=INK)
        bg.text(x + 0.15, 0.81, look, ha="center", fontsize=12.5, fontweight="bold", color=[BAD, ACCENT, "#1565c0"][i])
        bg.text(x + 0.15, 0.395, why, ha="center", fontsize=10, color=INK)
        if i < 2:
            bg.annotate("", xy=(x + 0.335, 0.6), xytext=(x + 0.3, 0.6), xycoords=bg.transAxes,
                        arrowprops=dict(arrowstyle="-|>", lw=2.5, color=TEAL))
    bg.text(0.5, 0.33, "Search pattern for head CT:  \"Blood Can Be Very Bad\"", ha="center", fontsize=15, fontweight="bold", color=INK)
    steps = [("B", "Blood", "any bright collection:\ninside brain, around it,\nunder the skull"),
             ("C", "Cisterns", "CSF spaces around the\nbrainstem: open or\neffaced / filled?"),
             ("B", "Brain", "grey-white differentiation,\nswelling, midline shift,\nmasses"),
             ("V", "Ventricles", "size and symmetry:\nhydrocephalus? blood\ninside them?"),
             ("B", "Bone", "fractures: switch to\nthe bone window")]
    for i, (letter, word, note) in enumerate(steps):
        x = 0.05 + i * 0.182
        bg.add_patch(patches.FancyBboxPatch((x, 0.06), 0.165, 0.22, boxstyle="round,pad=0,rounding_size=0.01", fc="#e3f0f1", ec=TEAL, lw=1.5))
        bg.text(x + 0.03, 0.215, letter, fontsize=34, fontweight="bold", color=INK, va="center")
        bg.text(x + 0.065, 0.215, word, fontsize=14, fontweight="bold", color=INK, va="center")
        bg.text(x + 0.0825, 0.115, note, fontsize=9.5, ha="center", va="center", color=INK)
    bg.text(0.5, 0.025, "Real head CT (brain window L40 W80) with a simulated haemorrhage inserted at three densities. Bright = high density, dark = low density. Timings are approximate.",
            ha="center", fontsize=9, style="italic")
    fig.savefig(out / "26_blood_on_ct_over_time.png")
    plt.close(fig)


def spin(ax, x, y, angle_deg, length=0.03, colour=INK, phase=None):
    a = np.deg2rad(angle_deg)
    dx, dy = length * np.cos(a), length * np.sin(a)
    ax.add_patch(patches.Ellipse((x, y), 0.03, 0.012, angle=angle_deg + 90, fc="#d7e9ea", ec=colour, lw=1))
    ax.annotate("", xy=(x + dx, y + dy), xytext=(x, y), xycoords=ax.transAxes, arrowprops=dict(arrowstyle="-|>", lw=1.8, color=colour))


def fig_spins(out):
    fig, bg = card((15, 9.5), "How MRI makes a signal: magnetic field, protons and relaxation")
    bg.annotate("", xy=(0.12, 0.88), xytext=(0.12, 0.6), xycoords=bg.transAxes, arrowprops=dict(arrowstyle="simple", fc="white", ec=INK, lw=1.5, mutation_scale=40))
    bg.text(0.07, 0.74, "B0", fontsize=26, fontweight="bold")
    bg.add_patch(patches.Ellipse((0.36, 0.74), 0.3, 0.26, fc="#ffffff", ec=INK, lw=1.5))
    rng = np.random.default_rng(1)
    for i in range(10):
        x, y = 0.25 + (i % 5) * 0.045, 0.79 - (i // 5) * 0.09
        spin(bg, x, y, 90, length=0.05)
    for x, y in ((0.43, 0.68), (0.46, 0.76)):
        spin(bg, x, y, 0, length=0.05, colour=ACCENT)
    t = np.linspace(0, 1, 200)
    bg.plot(0.6 + 0.08 * t, 0.74 + 0.02 * np.sin(2 * np.pi * 6 * t), color=ACCENT, lw=2)
    bg.annotate("", xy=(0.52, 0.74), xytext=(0.59, 0.74), xycoords=bg.transAxes, arrowprops=dict(arrowstyle="-|>", lw=2.5, color=ACCENT))
    bg.text(0.62, 0.79, "RF pulse at the Larmor frequency", fontsize=11, color=ACCENT, fontweight="bold")
    bg.text(0.70, 0.70, "1. In the magnet, hydrogen protons (in water and fat)\n    line up with B0 and precess (wobble) around it.\n"
            "2. A radio-frequency pulse tips them over.\n3. When the pulse stops they relax, and the\n    receiver coil picks up the signal they emit.",
            fontsize=10, va="top")
    bg.text(0.5, 0.57, "RELAXATION (after the RF pulse is switched off)", ha="center", fontsize=14, fontweight="bold")
    bg.plot([0.5, 0.5], [0.06, 0.53], color=TEAL, lw=1.5)
    bg.text(0.25, 0.52, "T1 = REGROWTH along B0 (longitudinal)", ha="center", fontsize=12, fontweight="bold", color=TEAL)
    bg.text(0.75, 0.52, "T2 = LOSS of sync (transverse decay)", ha="center", fontsize=12, fontweight="bold", color=TEAL)
    for j, (ang, lab) in enumerate(((0, "just tipped"), (45, "partly recovered"), (90, "fully recovered"))):
        for k in range(3):
            spin(bg, 0.06 + j * 0.15 + k * 0.035, 0.43, ang)
        bg.text(0.095 + j * 0.15, 0.375, lab, ha="center", fontsize=9.5)
    for j, (spread, lab) in enumerate(((0, "in phase: big signal"), (25, "fanning out"), (70, "out of sync: no signal"))):
        for k, off in enumerate((-1, 0, 1)):
            spin(bg, 0.56 + j * 0.15 + k * 0.035, 0.43, off * spread + rng.uniform(-5, 5) * (j > 0), colour=INK)
        bg.text(0.595 + j * 0.15, 0.375, lab, ha="center", fontsize=9.5)
    ax1 = fig.add_axes([0.08, 0.09, 0.34, 0.24], facecolor=CREAM)
    ax2 = fig.add_axes([0.58, 0.09, 0.34, 0.24], facecolor=CREAM)
    tt = np.linspace(0, 4000, 300)
    ax1.plot(tt, physics.t1_recovery(tt, 260), color=ACCENT, lw=2.5, label="fat (T1 ~260 ms): rises fast")
    ax1.plot(tt, physics.t1_recovery(tt, 4000), color="#1565c0", lw=2.5, label="water / CSF (T1 ~4000 ms): rises slowly")
    ax1.set_xlabel("time (ms)")
    ax1.set_ylabel("Mz / M0")
    ax1.legend(fontsize=9, frameon=False)
    te = np.linspace(0, 400, 300)
    ax2.plot(te, physics.t2_decay(te, 2000), color="#1565c0", lw=2.5, label="water / CSF (T2 ~2000 ms): falls slowly")
    ax2.plot(te, physics.t2_decay(te, 80), color=INK, lw=2.5, label="brain tissue (T2 ~80 to 100 ms): falls fast")
    ax2.set_xlabel("time (ms)")
    ax2.set_ylabel("Mxy / M0")
    ax2.legend(fontsize=9, frameon=False)
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "27_mri_signal_card.png")
    plt.close(fig)


def fig_sequence_cheatsheet(out):
    v1, a1, _ = sd.load("volunteer_t1")
    v2, _, _ = sd.load("volunteer_t2")
    pd_, apd, _ = sd.load("volunteer_pd")
    fl, _, _ = sd.load("stroke_flair")
    t1c, _, _ = sd.load("brats_pat0001_t1c")
    lab, _, _ = sd.load("brats_pat0001_label")
    k_pd = pd_.shape[2] // 2 + 6
    world = apd @ np.r_[(np.array(pd_.shape) - 1) / 2.0 * [1, 1, 0] + [0, 0, k_pd], 1.0]
    k_v = int(round((np.linalg.inv(a1) @ world)[2]))
    k_t = int(np.argmax((lab > 0).sum(axis=(0, 1))))
    cols = [("T1", get_slice(v1, "axial", k_v), "the anatomy scan", "CSF dark, fat bright,\nwhite matter > grey"),
            ("T2", get_slice(v2, "axial", k_v), "the water scan", "CSF bright, grey > white,\nmost disease bright"),
            ("PD", get_slice(pd_, "axial", k_pd), "proton density", "CSF close to tissue,\nlittle T1 or T2 contrast"),
            ("FLAIR", get_slice(fl, "axial", 86), "T2 with CSF switched off", "CSF dark, oedema and\nlesions bright"),
            ("T1 + Gd", get_slice(t1c, "axial", k_t), "T1 after gadolinium", "leaky vessels enhance:\ntumour, infection, inflammation")]
    fig, bg = card((17, 7.8), "Spot the sequence: a cheat sheet for brain MRI (real scans)")
    for i, (seq, img, role, spot) in enumerate(cols):
        x = 0.025 + i * 0.193
        img = crop2d(img, np.percentile(img, 20) if img.min() < 0 else 1)
        lo = np.percentile(img, 1) if img.min() < 0 else 0
        image_ax(fig, [x + 0.005, 0.33, 0.18, 0.48], img, vmin=lo, vmax=np.percentile(img, 99.7))
        bg.text(x + 0.095, 0.86, seq, ha="center", fontsize=16, fontweight="bold", color=TEAL)
        bg.text(x + 0.095, 0.27, role, ha="center", fontsize=10.5, fontweight="bold")
        bg.text(x + 0.095, 0.18, "Spot it:\n" + spot, ha="center", va="center", fontsize=9.5)
    bg.text(0.5, 0.06, "Quick test: look at the ventricles (CSF). Dark: T1, FLAIR, T1 + Gd.  Bright: T2.  Grey: PD.  Then compare grey and white matter.",
            ha="center", fontsize=11, fontweight="bold")
    bg.text(0.5, 0.025, "T1, T2 and PD: one healthy volunteer. FLAIR: a patient with chronic stroke. T1 + Gd: a patient with glioma (BraTS).",
            ha="center", fontsize=9, style="italic")
    fig.savefig(out / "28_sequence_cheatsheet.png")
    plt.close(fig)


def fig_t2_flair(out):
    fl, _, _ = sd.load("stroke_flair")
    t2, _, _ = sd.load("stroke_t2")
    brain = fl > 10
    z = (fl - fl[brain].mean()) / fl[brain].std()
    hyper = (z > 2.0) & ndimage.binary_erosion(brain, iterations=4)
    lab, n = ndimage.label(hyper)
    sizes = ndimage.sum(hyper, lab, range(1, n + 1))
    lesions = np.isin(lab, [i + 1 for i, s_ in enumerate(sizes) if s_ > 80])
    k = 86
    fig, bg = card((14, 8.2), "T2 and pathology: most disease means more water, so it is bright")
    t2s, fls, ms = get_slice(t2, "axial", k), get_slice(fl, "axial", k), get_slice(lesions, "axial", k)
    ax1 = image_ax(fig, [0.06, 0.2, 0.28, 0.62], t2s, "T2: lesions sit next to bright CSF", 0, np.percentile(t2s, 99.7))
    ax2 = image_ax(fig, [0.38, 0.2, 0.28, 0.62], fls, "FLAIR: CSF dark, lesions stand out", 0, np.percentile(fls, 99.7))
    for ax in (ax1, ax2):
        ax.contour(ms, levels=[0.5], colors="yellow", linewidths=1.2, linestyles="--")
    text = ("Why it matters\n\n"
            "Oedema, inflammation, demyelination,\ntumour and infarcts all add water.\n"
            "Extra water lengthens T2, so these\nregions turn bright on T2.\n\n"
            "Problem: a bright lesion beside the\nbright ventricles can hide.\n\n"
            "FLAIR adds an inversion pulse timed\nto null free water (CSF). Lesions keep\ntheir signal, CSF goes dark.\n\n"
            "Memory aid: on T2, water is white.")
    bg.text(0.70, 0.82, text, va="top", fontsize=11.5, linespacing=1.35)
    bg.text(0.36, 0.12, "Real 3T scans of a patient with chronic left-hemisphere stroke. Yellow: FLAIR-bright tissue next to the ventricles\n(stroke damage and white matter hyperintensities), outlined automatically.",
            ha="center", fontsize=9.5, style="italic")
    fig.savefig(out / "29_t2_vs_flair.png")
    plt.close(fig)


def diffusion_from_b0(b0, lesion=None, lesion_adc=None, lesion_t2_gain=1.0, b_value=1000.0):
    """ADC and DWI maps built from a real b = 0 image, with an optional simulated lesion."""
    brain = b0 > np.percentile(b0[b0 > 0], 25)
    tissue, csf = np.percentile(b0[brain], 50), np.percentile(b0[brain], 98)
    adc = 0.7e-3 + 2.3e-3 * np.clip((b0 - tissue) / (csf - tissue), 0, 1)
    s0 = b0.astype(float).copy()
    if lesion is not None:
        soft = ndimage.gaussian_filter(lesion.astype(float), 0.8)
        adc = adc * (1 - soft) + lesion_adc * soft
        s0 = s0 * (1 + (lesion_t2_gain - 1) * soft)
    dwi = s0 * np.exp(-b_value * adc)
    return s0, dwi, np.where(brain, adc, 0.0)


def fig_dwi_adc(out):
    b0, _, sp = sd.load("dwi_b0")
    brain = b0 > np.percentile(b0[b0 > 0], 25)
    cx, cy, cz = np.argwhere(brain).mean(axis=0)
    grid = np.meshgrid(*[np.arange(n) for n in b0.shape], indexing="ij")
    rng = np.random.default_rng(3)
    wob = 0.15 * ndimage.gaussian_filter(rng.standard_normal(b0.shape), 2) / 0.05
    def blob(dx):
        r = np.sqrt(((grid[0] - (cx + dx / sp[0])) / (9 / sp[0])) ** 2 + ((grid[1] - (cy + 8 / sp[1])) / (13 / sp[1])) ** 2
                    + ((grid[2] - (cz + 6 / sp[2])) / (9 / sp[2])) ** 2) + wob
        return (r <= 1) & brain
    k = int(round(cz + 6 / sp[2]))
    fig, bg = card((15, 10), "Diffusion imaging: DWI and ADC must be read together")
    rows = [(blob(32), 0.35e-3, 1.15, "Acute ischaemic stroke pattern", "DWI bright + ADC dark = RESTRICTED diffusion (acute infarct pattern)", BAD),
            (blob(-32), 1.1e-3, 2.2, "Lesion with long T2, normal diffusion", "DWI bright + ADC not dark = T2 SHINE-THROUGH (not restriction)", "#1565c0")]
    for row, (mask, ladc, gain, title, verdict, colour) in enumerate(rows):
        s0, dwi, adc = diffusion_from_b0(b0, mask, ladc, gain)
        y = 0.5 - row * 0.44
        bg.text(0.035, y + 0.36, title, fontsize=14, fontweight="bold", color=colour)
        for col, (img, label, vmax) in enumerate(((s0, "b = 0 (T2-weighted)", np.percentile(s0, 99.5)),
                                                  (dwi, "DWI, b = 1000", 2.2 * np.median(dwi[brain])),
                                                  (adc * 1e6, "ADC (x 1e-6 mm2/s)", 2000))):
            ax = image_ax(fig, [0.035 + col * 0.19, y, 0.18, 0.33], get_slice(img, "axial", k), label, 0, vmax)
            ring(ax, get_slice(mask, "axial", k))
        bg.text(0.62, y + 0.2, verdict.replace(" = ", "\n= "), fontsize=12, fontweight="bold", color=colour, va="center")
    bg.text(0.62, 0.44, "DWI: bright where water molecules cannot move freely\n(swollen cells in an acute stroke).\n"
            "ADC: a computed map in mm2/s that removes T2 effects;\nrestriction is DARK.\n"
            "CT and FLAIR in the first hours are often near normal:\nCT is used mainly to rule out bleeding, and a DWI lesion\nwithout a FLAIR change suggests onset within ~4.5 hours.\n"
            "ADC darkening fades after about 1 to 2 weeks\n(pseudonormalisation).", fontsize=10, va="center")
    bg.text(0.5, 0.02, "The b = 0 image is a real diffusion scan. The lesions and the diffusion weighting are simulated from it to show the reading rule.",
            ha="center", fontsize=9, style="italic")
    fig.savefig(out / "30_dwi_adc_stroke.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    for f in (fig_ct_vs_mri, fig_blood_over_time, fig_spins, fig_sequence_cheatsheet, fig_t2_flair, fig_dwi_adc):
        f(out)
        print("done", f.__name__)


if __name__ == "__main__":
    main()
