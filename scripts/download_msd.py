"""Download a Medical Segmentation Decathlon task with MONAI and write an nnU-Net style dataset.json.

Requires: pip install monai

Examples:
    python scripts/download_msd.py --task Task09_Spleen --root data
    python scripts/download_msd.py --task Task04_Hippocampus --root data

Check the licence on http://medicaldecathlon.com before using the data.
"""

import argparse
import json
from pathlib import Path

import nibabel as nib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="Task09_Spleen")
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", default=None, help="where to write the converted dataset (default data/<task>_nnunet)")
    args = ap.parse_args()

    from monai.apps import DecathlonDataset

    DecathlonDataset(root_dir=args.root, task=args.task, section="training", download=True, cache_rate=0.0)
    src = Path(args.root) / args.task
    meta = json.loads((src / "dataset.json").read_text())
    out = Path(args.out or Path(args.root) / f"{args.task}_nnunet")
    (out / "imagesTr").mkdir(parents=True, exist_ok=True)
    (out / "labelsTr").mkdir(parents=True, exist_ok=True)
    for i, entry in enumerate(meta["training"]):
        case = f"case_{i:03d}"
        img = nib.load(str(src / entry["image"]))
        lab = nib.load(str(src / entry["label"]))
        data = img.get_fdata()
        if data.ndim == 4:
            for c in range(data.shape[3]):
                nib.save(nib.Nifti1Image(data[..., c].astype("float32"), img.affine), str(out / "imagesTr" / f"{case}_{c:04d}.nii.gz"))
        else:
            nib.save(img, str(out / "imagesTr" / f"{case}_0000.nii.gz"))
        nib.save(lab, str(out / "labelsTr" / f"{case}.nii.gz"))
    new_meta = {
        "name": meta.get("name", args.task),
        "channel_names": {k: v for k, v in meta["modality"].items()},
        "labels": {v: int(k) for k, v in meta["labels"].items()},
        "numTraining": len(meta["training"]),
        "file_ending": ".nii.gz",
        "licence": meta.get("licence", "see medicaldecathlon.com"),
    }
    (out / "dataset.json").write_text(json.dumps(new_meta, indent=2))
    print("dataset ready at", out)


if __name__ == "__main__":
    main()
