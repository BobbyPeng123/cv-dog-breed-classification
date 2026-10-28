"""Extract frozen MobileNetV2 embeddings for the fixed ten-breed split."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2


REPO = Path(__file__).resolve().parents[1]
IMAGE_ROOT = REPO.parent / "images" / "Images"
EXPECTED_SPLIT_SHA256 = "3caa3a3bd1a2ef7463d2ae45e5401d1be1f30510b2060c9ed98fb18eeadbfd8a"
FEATURE_NAME = "mobilenet_v2_imagenet1k_v2"
SPLITS = ("train", "val", "test")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ManifestImages(Dataset):
    def __init__(self, rows: pd.DataFrame, image_root: Path, transform):
        self.rows = rows.reset_index(drop=True)
        self.image_root = image_root
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        path = self.image_root / row["path"]
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            tensor = self.transform(image)
        return tensor, index


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=Path, default=REPO / "data" / "splits.csv")
    parser.add_argument("--images", type=Path, default=IMAGE_ROOT)
    parser.add_argument("--output", type=Path, default=REPO / "data" / "features")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    split_hash = sha256(args.split)
    if split_hash != EXPECTED_SPLIT_SHA256:
        raise ValueError(
            "Refusing to extract features from a changed split: "
            f"expected {EXPECTED_SPLIT_SHA256}, got {split_hash}"
        )
    manifest = pd.read_csv(args.split)
    if list(manifest.columns) != ["path", "breed", "split"]:
        raise ValueError("Split manifest columns must be: path, breed, split")
    if manifest["path"].duplicated().any() or set(manifest["split"]) != set(SPLITS):
        raise ValueError("Split manifest contains duplicate paths or unexpected split names")

    outputs = [args.output / f"{split}_{FEATURE_NAME}.npy" for split in SPLITS]
    outputs += [args.output / f"{split}_{FEATURE_NAME}_labels.npy" for split in SPLITS]
    metadata_path = args.output / f"{FEATURE_NAME}_metadata.json"
    if not args.overwrite and any(path.exists() for path in [*outputs, metadata_path]):
        raise FileExistsError("Feature outputs already exist; use --overwrite to replace them")

    weights = MobileNet_V2_Weights.IMAGENET1K_V2
    transform = weights.transforms()
    model = mobilenet_v2(weights=weights)
    model.classifier = nn.Identity()
    model.eval()
    device = choose_device(args.device)
    model.to(device)
    print(f"Device: {device}")

    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "architecture": "torchvision.models.mobilenet_v2",
        "weights": "MobileNet_V2_Weights.IMAGENET1K_V2",
        "weights_url": weights.url,
        "feature_layer": "classifier input after global average pooling",
        "feature_dimension": 1280,
        "split_sha256": split_hash,
        "device": str(device),
        "versions": {"torch": torch.__version__, "torchvision": torchvision.__version__},
        "splits": {},
    }

    with torch.inference_mode():
        for split in SPLITS:
            rows = manifest.loc[manifest["split"] == split].reset_index(drop=True)
            dataset = ManifestImages(rows, args.images, transform)
            loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
            features = np.empty((len(rows), 1280), dtype=np.float32)
            completed = 0
            for images, indices in loader:
                embeddings = model(images.to(device)).detach().cpu().numpy().astype(np.float32)
                features[indices.numpy()] = embeddings
                completed += len(indices)
                print(f"{split}: {completed}/{len(rows)}", flush=True)
            if not np.isfinite(features).all():
                raise ValueError(f"Non-finite {split} embeddings produced")

            feature_path = args.output / f"{split}_{FEATURE_NAME}.npy"
            label_path = args.output / f"{split}_{FEATURE_NAME}_labels.npy"
            np.save(feature_path, features, allow_pickle=False)
            np.save(label_path, rows["breed"].to_numpy(dtype=str), allow_pickle=False)
            metadata["splits"][split] = {
                "count": len(rows),
                "shape": list(features.shape),
                "feature_sha256": sha256(feature_path),
                "labels_sha256": sha256(label_path),
            }

    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {metadata_path}")


if __name__ == "__main__":
    main()
