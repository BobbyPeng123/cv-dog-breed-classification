"""Compare pretrained backbones on compatible mixed-breed images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import (
    EfficientNet_B0_Weights,
    MobileNet_V2_Weights,
    ResNet18_Weights,
    efficientnet_b0,
    mobilenet_v2,
    resnet18,
)


REPO = Path(__file__).resolve().parents[1]
MODEL_NAMES = ("mobilenet_v2", "resnet18", "efficientnet_b0")
C_VALUES = (0.001, 0.01, 0.1, 1.0, 10.0)
LABEL_ALIASES = {
    "chihuahua": "Chihuahua",
    "german_shepherd": "German_shepherd",
    "labrador_retriever": "Labrador_retriever",
    "siberian_husky": "Siberian_husky",
}


def normalize_label(label: str) -> str:
    return LABEL_ALIASES.get(label.strip(), label.strip())


class ImageRows(Dataset):
    def __init__(self, paths: list[Path], transform):
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        with Image.open(self.paths[index]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            return self.transform(image), index


def build_backbone(name: str):
    if name == "mobilenet_v2":
        model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V2)
        model.classifier = nn.Identity()
        dimension = 1280
    elif name == "resnet18":
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        model.fc = nn.Identity()
        dimension = 512
    elif name == "efficientnet_b0":
        model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        model.classifier = nn.Identity()
        dimension = 1280
    else:
        raise ValueError(f"Unknown model: {name}")
    model.requires_grad_(False)
    model.eval()
    return model, MobileNet_V2_Weights.IMAGENET1K_V2.transforms(), dimension


def extract(model, transform, dimension, paths, batch_size, device):
    loader = DataLoader(ImageRows(paths, transform), batch_size=batch_size, shuffle=False)
    output = np.empty((len(paths), dimension), dtype=np.float32)
    model.to(device)
    with torch.inference_mode():
        for tensors, indices in loader:
            output[indices.numpy()] = model(tensors.to(device)).cpu().numpy()
    return output


def fit_classifier(features, labels, partitions):
    train = partitions == "train"
    validation = partitions == "val"
    sweep = []
    for c_value in C_VALUES:
        classifier = make_pipeline(
            StandardScaler(),
            LinearSVC(C=c_value, dual="auto", max_iter=10000, tol=0.0001, random_state=100),
        )
        classifier.fit(features[train], labels[train])
        prediction = classifier.predict(features[validation])
        sweep.append({
            "C": c_value,
            "accuracy": float(accuracy_score(labels[validation], prediction)),
            "macro_f1": float(f1_score(labels[validation], prediction, average="macro", zero_division=0)),
        })
    selected_index = min(
        range(len(sweep)),
        key=lambda i: (-sweep[i]["macro_f1"], -sweep[i]["accuracy"], sweep[i]["C"]),
    )
    selected = sweep[selected_index]
    final = make_pipeline(
        StandardScaler(),
        LinearSVC(C=selected["C"], dual="auto", max_iter=10000, tol=0.0001, random_state=100),
    )
    final.fit(features[train | validation], labels[train | validation])
    return final, sweep, selected


def resolve_external_paths(rows, image_root):
    paths = []
    for relative_path in rows["filename"]:
        path = image_root / relative_path
        if not path.is_file():
            matches = list(path.parent.glob(f"{path.stem}.*"))
            if len(matches) != 1:
                raise FileNotFoundError(f"Could not resolve annotated image path: {path}")
            path = matches[0]
        paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=Path, default=REPO / "data/splits.csv")
    parser.add_argument("--training-images", type=Path, default=REPO.parent / "images/Images")
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("cpu", "mps", "auto"), default="auto")
    args = parser.parse_args()

    device = "mps" if args.device == "auto" and torch.backends.mps.is_available() else (
        "cpu" if args.device == "auto" else args.device
    )
    split = pd.read_csv(args.split)
    if list(split.columns) != ["path", "breed", "split"]:
        raise ValueError("Unexpected split manifest columns")
    fit_rows = split[split["split"].isin(["train", "val"])].reset_index(drop=True)
    fit_paths = [args.training_images / path for path in fit_rows["path"]]
    if not all(path.is_file() for path in fit_paths):
        raise FileNotFoundError("One or more fixed-split training images are missing")
    labels = fit_rows["breed"].to_numpy(dtype=str)
    partitions = fit_rows["split"].to_numpy(dtype=str)
    class_set = set(labels)

    rows = pd.read_csv(args.annotations)
    rows["parent_1_class"] = rows["parent_1"].map(normalize_label)
    rows["parent_2_class"] = rows["parent_2"].map(normalize_label)
    compatible = rows[
        rows["parent_1_class"].isin(class_set) & rows["parent_2_class"].isin(class_set)
    ].copy().reset_index(drop=True)
    external_paths = resolve_external_paths(compatible, args.images)
    compatible["resolved_path"] = [str(path.relative_to(args.images)) for path in external_paths]
    expected = [
        {row.parent_1_class, row.parent_2_class}
        for row in compatible.itertuples(index=False)
    ]

    model_metrics = {}
    for name in args.models:
        print(f"Running {name}", flush=True)
        backbone, transform, dimension = build_backbone(name)
        fit_features = extract(backbone, transform, dimension, fit_paths, args.batch_size, device)
        external_features = extract(backbone, transform, dimension, external_paths, args.batch_size, device)
        classifier, sweep, selected = fit_classifier(fit_features, labels, partitions)
        scores = classifier.decision_function(external_features)
        ranking = np.argsort(-scores, axis=1, kind="stable")
        ranked = classifier.classes_[ranking]
        compatible[f"{name}_top1"] = ranked[:, 0]
        compatible[f"{name}_top2"] = ranked[:, 1]
        compatible[f"{name}_top3"] = ranked[:, 2]
        compatible[f"{name}_both_in_top2"] = [truth == set(pred[:2]) for truth, pred in zip(expected, ranked)]
        compatible[f"{name}_at_least_one_in_top2"] = [bool(truth & set(pred[:2])) for truth, pred in zip(expected, ranked)]
        compatible[f"{name}_both_in_top3"] = [truth.issubset(set(pred[:3])) for truth, pred in zip(expected, ranked)]
        compatible[f"{name}_at_least_one_in_top3"] = [bool(truth & set(pred[:3])) for truth, pred in zip(expected, ranked)]
        measure = lambda column: float(compatible[f"{name}_{column}"].mean())
        model_metrics[name] = {
            "selected_c": selected["C"],
            "validation_selection": selected,
            "validation_sweep": sweep,
            "both_labels_in_top2": measure("both_in_top2"),
            "at_least_one_label_in_top2": measure("at_least_one_in_top2"),
            "both_labels_in_top3": measure("both_in_top3"),
            "at_least_one_label_in_top3": measure("at_least_one_in_top3"),
            "by_combination": {
                combination: {
                    "count": int(len(group)),
                    "both_labels_in_top2": float(group[f"{name}_both_in_top2"].mean()),
                    "at_least_one_label_in_top2": float(group[f"{name}_at_least_one_in_top2"].mean()),
                    "both_labels_in_top3": float(group[f"{name}_both_in_top3"].mean()),
                    "at_least_one_label_in_top3": float(group[f"{name}_at_least_one_in_top3"].mean()),
                }
                for combination, group in compatible.groupby("breed", sort=True)
            },
        }
        del backbone

    metrics = {
        "scope": "exploratory evaluation against externally assigned two-breed labels",
        "label_limitation": "labels are Google Images dataset annotations, not DNA- or pedigree-verified ancestry",
        "source_rows": int(len(rows)),
        "compatible_rows": int(len(compatible)),
        "compatible_combinations": sorted(compatible["breed"].unique().tolist()),
        "fit_counts": fit_rows["split"].value_counts().sort_index().to_dict(),
        "preprocessing": "MobileNet_V2_Weights.IMAGENET1K_V2 common transform for all backbones",
        "models": model_metrics,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    compatible.to_csv(args.output / "predictions.csv", index=False)
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
