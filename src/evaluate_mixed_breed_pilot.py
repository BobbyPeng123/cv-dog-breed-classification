"""Evaluate the ten-breed MobileNetV2 classifier on compatible mixed-breed images.

The external annotations are search-derived two-breed labels, not verified ancestry.
Only rows whose two labels both occur in the fitted ten-breed classifier are used.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2


LABEL_ALIASES = {
    "chihuahua": "Chihuahua",
    "german_shepherd": "German_shepherd",
    "labrador_retriever": "Labrador_retriever",
    "siberian_husky": "Siberian_husky",
}


def normalize_label(label: str) -> str:
    return LABEL_ALIASES.get(label.strip(), label.strip())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    classifier = joblib.load(args.model)
    classes = classifier.classes_.tolist()
    class_set = set(classes)
    rows = pd.read_csv(args.annotations)
    rows["parent_1_class"] = rows["parent_1"].map(normalize_label)
    rows["parent_2_class"] = rows["parent_2"].map(normalize_label)
    compatible = rows[
        rows["parent_1_class"].isin(class_set) & rows["parent_2_class"].isin(class_set)
    ].copy()
    if compatible.empty:
        raise ValueError("No rows have two parent labels covered by the classifier")

    weights = MobileNet_V2_Weights.IMAGENET1K_V2
    backbone = mobilenet_v2(weights=weights)
    backbone.classifier = nn.Identity()
    backbone.eval()
    transform = weights.transforms()

    features = []
    resolved_paths = []
    with torch.inference_mode():
        for relative_path in compatible["filename"]:
            path = args.images / relative_path
            if not path.is_file():
                matches = list(path.parent.glob(f"{path.stem}.*"))
                if len(matches) != 1:
                    raise FileNotFoundError(f"Could not resolve annotated image path: {path}")
                path = matches[0]
            with Image.open(path) as source:
                tensor = transform(ImageOps.exif_transpose(source).convert("RGB")).unsqueeze(0)
            features.append(backbone(tensor).squeeze(0).numpy())
            resolved_paths.append(str(path.relative_to(args.images)))
    feature_array = np.asarray(features, dtype=np.float32)
    scores = classifier.decision_function(feature_array)
    ranking = np.argsort(-scores, axis=1, kind="stable")
    ranked_labels = np.asarray(classes)[ranking]

    expected = [
        {row.parent_1_class, row.parent_2_class}
        for row in compatible.itertuples(index=False)
    ]
    compatible["top1"] = ranked_labels[:, 0]
    compatible["resolved_path"] = resolved_paths
    compatible["top2"] = ranked_labels[:, 1]
    compatible["top3"] = ranked_labels[:, 2]
    compatible["both_in_top2"] = [
        truth == set(predicted[:2]) for truth, predicted in zip(expected, ranked_labels)
    ]
    compatible["at_least_one_in_top2"] = [
        bool(truth & set(predicted[:2])) for truth, predicted in zip(expected, ranked_labels)
    ]
    compatible["both_in_top3"] = [
        truth.issubset(set(predicted[:3])) for truth, predicted in zip(expected, ranked_labels)
    ]
    compatible["at_least_one_in_top3"] = [
        bool(truth & set(predicted[:3])) for truth, predicted in zip(expected, ranked_labels)
    ]

    metrics = {
        "scope": "exploratory evaluation against externally assigned two-breed labels",
        "label_limitation": "labels are Google Images dataset annotations, not DNA- or pedigree-verified ancestry",
        "source_rows": int(len(rows)),
        "compatible_rows": int(len(compatible)),
        "compatible_combinations": sorted(compatible["breed"].unique().tolist()),
        "classifier_classes": classes,
        "both_labels_in_top2": float(compatible["both_in_top2"].mean()),
        "at_least_one_label_in_top2": float(compatible["at_least_one_in_top2"].mean()),
        "both_labels_in_top3": float(compatible["both_in_top3"].mean()),
        "at_least_one_label_in_top3": float(compatible["at_least_one_in_top3"].mean()),
        "by_combination": {
            name: {
                "count": int(len(group)),
                "both_labels_in_top2": float(group["both_in_top2"].mean()),
                "at_least_one_label_in_top2": float(group["at_least_one_in_top2"].mean()),
                "both_labels_in_top3": float(group["both_in_top3"].mean()),
                "at_least_one_label_in_top3": float(group["at_least_one_in_top3"].mean()),
            }
            for name, group in compatible.groupby("breed", sort=True)
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    compatible.to_csv(args.output / "predictions.csv", index=False)
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
