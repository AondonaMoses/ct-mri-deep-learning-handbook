"""Run a trained 3D U-Net on every case in a dataset folder and save NIfTI predictions.

Predictions are written in RAS orientation with the matching affine, so they
overlay correctly on the input images in any viewer.

Example:
    python scripts/predict.py --run runs/brain_synthetic --data data/synthetic_brain --out runs/brain_synthetic/predictions
"""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from medimg.data import load_case, read_dataset_json
from medimg.io import save_nifti
from medimg.models import UNet
from medimg.training import get_device, predict, predict_tta_flip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="training output folder with config.json and best_model.pt")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", choices=("val", "all"), default="val")
    ap.add_argument("--tta", action="store_true")
    args = ap.parse_args()

    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    meta, items = read_dataset_json(args.data)
    modalities = [meta["channel_names"][k] for k in sorted(meta["channel_names"], key=int)]
    features = tuple(cfg.get("features", (16, 32, 64, 128)))
    model = UNet(len(modalities), len(meta["labels"]), dims=3, features=features)
    model.load_state_dict(torch.load(run / "best_model.pt", map_location="cpu"))
    device = get_device()
    model.to(device)
    if args.cases == "val":
        val = set(json.loads((run / "split.json").read_text())["val"])
        items = [it for it in items if it["case"] in val]
    out = Path(args.out)
    for it in items:
        image, _ = load_case({**it, "label": None}, ["CT" if m.upper() == "CT" else "MR" for m in modalities])
        fn = predict_tta_flip if args.tta else predict
        probs = fn(model, image, device, multiple=2 ** (len(features) - 1))
        affine = nib.as_closest_canonical(nib.load(str(it["images"][0]))).affine
        save_nifti(probs.argmax(0).astype(np.uint8), affine, out / f"{it['case']}.nii.gz")
        print("predicted", it["case"])


if __name__ == "__main__":
    main()
