"""Train a 3D U-Net on any MSD / nnU-Net style dataset.

Examples:
    python scripts/train_segmentation.py --config configs/brain_tumour_synthetic.yaml
    python scripts/train_segmentation.py --config configs/ct_organs_synthetic.yaml --epochs 5
    python scripts/train_segmentation.py --config configs/finetune_lowfield.yaml
"""

import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from medimg.data import Compose, RandomFlip, RandomIntensity, RandomNoise, VolumeDataset, load_case, patient_level_split, read_dataset_json
from medimg.models import UNet, count_parameters, set_trainable
from medimg.training import get_device, set_seed, train_segmentation


def load_config(path, overrides):
    cfg = yaml.safe_load(Path(path).read_text())
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    return cfg


def build_model(cfg, n_channels, n_classes):
    model = UNet(in_channels=n_channels, out_channels=n_classes, dims=3, features=tuple(cfg.get("features", (16, 32, 64, 128))))
    if cfg.get("pretrained"):
        state = torch.load(cfg["pretrained"], map_location="cpu")
        model.load_state_dict(state)
        print("loaded pretrained weights from", cfg["pretrained"])
    if cfg.get("freeze_encoder"):
        for enc in model.encoders:
            set_trainable(enc, False)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-train-cases", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config, {"data": args.data, "out": args.out, "epochs": args.epochs, "max_train_cases": args.max_train_cases})
    set_seed(cfg.get("seed", 0))

    meta, items = read_dataset_json(cfg["data"])
    modalities = [meta["channel_names"][k] for k in sorted(meta["channel_names"], key=int)]
    class_names = sorted(meta["labels"], key=lambda k: meta["labels"][k])
    train_ids, val_ids, _ = patient_level_split([it["case"] for it in items], cfg.get("val_fraction", 0.2), 0.0, cfg.get("seed", 0))
    train_items = [it for it in items if it["case"] in train_ids]
    if cfg.get("max_train_cases"):
        train_items = train_items[: cfg["max_train_cases"]]
    val_items = [it for it in items if it["case"] in val_ids]

    def load(items_):
        pairs = [load_case(it, ["CT" if m.upper() == "CT" else "MR" for m in modalities]) for it in items_]
        return [p[0] for p in pairs], [p[1] for p in pairs]

    tr_x, tr_y = load(train_items)
    va_x, va_y = load(val_items)
    print(f"train {len(tr_x)} cases, val {len(va_x)} cases, channels {modalities}, classes {class_names}")

    flip_axes = tuple(cfg.get("flip_axes", (0,)))
    transform = Compose([RandomFlip(flip_axes), RandomIntensity(), RandomNoise()])
    ds = VolumeDataset(tr_x, tr_y, patch_size=tuple(cfg["patch_size"]), transform=transform,
                       foreground_prob=cfg.get("foreground_prob", 0.5), samples_per_volume=cfg.get("samples_per_volume", 4),
                       seed=cfg.get("seed", 0))
    loader = DataLoader(ds, batch_size=cfg.get("batch_size", 2), shuffle=True, num_workers=cfg.get("num_workers", 0))

    model = build_model(cfg, len(modalities), len(class_names))
    print("trainable parameters:", count_parameters(model, trainable_only=True))
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    (out / "split.json").write_text(json.dumps({"train": [it["case"] for it in train_items], "val": sorted(val_ids)}, indent=2))
    multiple = 2 ** (len(cfg.get("features", (16, 32, 64, 128))) - 1)
    train_segmentation(model, loader, va_x, va_y, class_names, epochs=cfg.get("epochs", 30), lr=cfg.get("lr", 1e-3),
                       out_dir=out, device=get_device(), multiple=multiple)


if __name__ == "__main__":
    main()
