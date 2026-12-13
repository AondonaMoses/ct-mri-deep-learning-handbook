"""Write a synthetic dataset in Medical Segmentation Decathlon / nnU-Net layout.

Examples:
    python scripts/make_synthetic_dataset.py --task brain_tumour --n 40 --out data/synthetic_brain
    python scripts/make_synthetic_dataset.py --task brain_tumour --n 12 --low-field --out data/synthetic_brain_lowfield
    python scripts/make_synthetic_dataset.py --task ct_organs --n 30 --out data/synthetic_ct
    python scripts/make_synthetic_dataset.py --task ct_organs --n 1 --dicom --out data/synthetic_ct_dicom
"""

import argparse
import json
from pathlib import Path

import numpy as np

from medimg import io, synthetic as syn

BRAIN_CHANNELS = ("T1", "T1Gd", "T2", "FLAIR")


def brain_case(seed, spacing, low_field):
    ph = syn.make_brain_phantom(spacing=spacing, tumour=True, seed=seed)
    rng = np.random.default_rng(seed)
    channels = []
    for i, seq in enumerate(BRAIN_CHANNELS):
        img = syn.simulate_mri(ph["tissue"], seq, noise=rng.uniform(0.01, 0.04), bias=rng.uniform(0.0, 0.3), seed=seed * 10 + i)
        img = img * rng.uniform(0.5, 2.0) + rng.uniform(0, 200)
        if low_field:
            img = syn.simulate_low_field(img, factor=2.0, snr_drop=3.0, seed=seed * 10 + i)
        channels.append(img)
    return channels, ph["tumour"], ph["affine"]


def ct_case(seed, spacing):
    ph = syn.make_ct_phantom(spacing=spacing, seed=seed, noise_hu=np.random.default_rng(seed).uniform(8, 25))
    return [ph["hu"]], ph["organs"], ph["affine"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=("brain_tumour", "ct_organs"), required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--spacing", type=float, nargs=3, default=None)
    ap.add_argument("--low-field", action="store_true", help="simulate low-field MRI (brain task only)")
    ap.add_argument("--dicom", action="store_true", help="also write each CT case as a DICOM series")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "imagesTr").mkdir(parents=True, exist_ok=True)
    (out / "labelsTr").mkdir(parents=True, exist_ok=True)
    if args.task == "brain_tumour":
        spacing = tuple(args.spacing or (2.5, 2.5, 2.5))
        channel_names = {str(i): s for i, s in enumerate(BRAIN_CHANNELS)}
        labels = syn.TUMOUR_LABELS
    else:
        spacing = tuple(args.spacing or (4.0, 4.0, 5.0))
        channel_names = {"0": "CT"}
        labels = syn.CT_ORGAN_LABELS

    for i in range(args.n):
        seed = args.seed + i
        case = f"case_{i:03d}"
        if args.task == "brain_tumour":
            channels, label, affine = brain_case(seed, spacing, args.low_field)
        else:
            channels, label, affine = ct_case(seed, spacing)
        for c, img in enumerate(channels):
            io.save_nifti(img, affine, out / "imagesTr" / f"{case}_{c:04d}.nii.gz", dtype=np.float32)
        io.save_nifti(label, affine, out / "labelsTr" / f"{case}.nii.gz", dtype=np.uint8)
        if args.dicom and args.task == "ct_organs":
            io.write_dicom_series(channels[0], affine, out / "dicom" / case, patient_id=f"PHANTOM{i:03d}")
        print("wrote", case, label.shape)

    meta = {
        "name": f"synthetic_{args.task}",
        "description": "Synthetic phantoms from ct-mri-deep-learning-handbook",
        "channel_names": channel_names,
        "labels": labels,
        "numTraining": args.n,
        "file_ending": ".nii.gz",
        "spacing": list(spacing),
        "low_field": bool(args.low_field),
    }
    (out / "dataset.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
