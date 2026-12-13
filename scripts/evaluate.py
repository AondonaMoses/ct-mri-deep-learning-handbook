"""Compare predicted label maps with reference labels and write a per-case CSV.

Example:
    python scripts/evaluate.py --pred runs/brain_synthetic/predictions --ref data/synthetic_brain/labelsTr --labels data/synthetic_brain/dataset.json
"""

import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from medimg.geometry import spacing_from_affine
from medimg.metrics import dice, hausdorff95, volume_ml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--labels", required=True, help="dataset.json with a 'labels' mapping")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    labels = {k: v for k, v in json.loads(Path(args.labels).read_text())["labels"].items() if v != 0}
    rows = []
    for pred_path in sorted(Path(args.pred).glob("*.nii.gz")):
        ref_img = nib.as_closest_canonical(nib.load(str(Path(args.ref) / pred_path.name)))
        pred_img = nib.as_closest_canonical(nib.load(str(pred_path)))
        if not np.allclose(ref_img.affine, pred_img.affine, atol=1e-3):
            raise ValueError(f"{pred_path.name}: prediction and reference are not on the same grid")
        ref = np.asarray(ref_img.dataobj).astype(int)
        pred = np.asarray(pred_img.dataobj).astype(int)
        spacing = spacing_from_affine(ref_img.affine)
        for name, value in labels.items():
            p, r = pred == value, ref == value
            rows.append({"case": pred_path.name.replace(".nii.gz", ""), "label": name, "dice": round(dice(p, r), 4),
                         "hd95_mm": round(hausdorff95(p, r, spacing), 2), "ref_ml": round(volume_ml(r, spacing), 2),
                         "pred_ml": round(volume_ml(p, spacing), 2)})
    out = Path(args.out or Path(args.pred) / "metrics.csv")
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name in labels:
        d = np.array([r["dice"] for r in rows if r["label"] == name])
        print(f"{name:>14}: Dice median {np.median(d):.3f}  mean {d.mean():.3f}  (n={len(d)})")
    print("wrote", out)


if __name__ == "__main__":
    main()
