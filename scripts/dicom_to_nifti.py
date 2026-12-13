"""Convert every DICOM series under a folder to NIfTI and print a summary table.

Example:
    python scripts/dicom_to_nifti.py --dicom data/synthetic_ct/dicom --out data/converted
"""

import argparse
from pathlib import Path

import pydicom

from medimg.geometry import orientation_codes, spacing_from_affine
from medimg.io import list_dicom_series, read_dicom_series, save_nifti


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dicom", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    for uid, files in list_dicom_series(args.dicom).items():
        ds = pydicom.dcmread(str(files[0]), stop_before_pixels=True)
        name = f"{ds.get('PatientID', 'unknown')}_{ds.get('SeriesNumber', 0)}_{ds.get('Modality', 'XX')}"
        volume, affine, _ = read_dicom_series(Path(files[0]).parent, uid)
        path = save_nifti(volume, affine, out / f"{name}.nii.gz")
        sp = ", ".join(f"{s:.2f}" for s in spacing_from_affine(affine))
        print(f"{path.name}: shape {volume.shape}, spacing ({sp}) mm, orientation {orientation_codes(affine)}, "
              f"range [{volume.min():.0f}, {volume.max():.0f}], series '{ds.get('SeriesDescription', '')}'")


if __name__ == "__main__":
    main()
