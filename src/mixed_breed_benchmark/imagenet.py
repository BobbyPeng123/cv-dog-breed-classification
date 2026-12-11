"""ImageNet classifier-head baselines for mixed-breed label recovery."""

from __future__ import annotations

from typing import Any

import numpy as np

from .data import match_parent_label, resolve_samples
from .metrics import score_rankings


DOG_INDICES = tuple(range(151, 269)) + (273, 274)


def imagenet_categories() -> dict[int, str]:
    """Return the ImageNet dog category names used by torchvision weights."""
    from torchvision.models import ResNet18_Weights

    categories = ResNet18_Weights.DEFAULT.meta["categories"]
    return {index: categories[index].lower() for index in DOG_INDICES}


def build_model(name: str):
    """Build a configured torchvision classifier and its native transform."""
    from torchvision import models

    specifications = {
        "mobilenet_v2": (models.mobilenet_v2, models.MobileNet_V2_Weights.IMAGENET1K_V2),
        "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
        "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1),
        "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
        "convnext_tiny": (models.convnext_tiny, models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1),
        "vit_b_16": (models.vit_b_16, models.ViT_B_16_Weights.IMAGENET1K_V1),
    }
    if name not in specifications:
        raise ValueError(f"Unsupported ImageNet model: {name}")
    builder, weights = specifications[name]
    return builder(weights=weights).eval(), weights.transforms()


def run(
    rows: list[dict[str, str]],
    image_root,
    settings: dict[str, Any],
    aliases: dict[str, list[str]],
    device: str,
    max_samples: int | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run configured ImageNet models and vocabulary masks."""
    import torch
    from PIL import Image, ImageOps

    class_names = imagenet_categories()
    parent_labels = sorted({row["parent_1"] for row in rows} | {row["parent_2"] for row in rows})
    parent_map = {
        label: match_parent_label(label, class_names, aliases)
        for label in parent_labels
    }
    samples, excluded = resolve_samples(rows, image_root, parent_map, max_samples)
    parent_indices = sorted(set().union(*(parent_map.values())))
    vocabularies = {
        "120": list(DOG_INDICES),
        "24": parent_indices,
    }
    requested_vocabularies = settings.get("vocabularies", ["120", "24"])
    parent_pairs = [
        (sample["parent_1_indices"], sample["parent_2_indices"])
        for sample in samples
    ]
    predictions: list[dict[str, Any]] = []
    model_metrics: dict[str, Any] = {}

    for model_name in settings["models"]:
        model, transform = build_model(model_name)
        model.to(device)
        logits_rows = []
        with torch.inference_mode():
            for sample in samples:
                with Image.open(sample["image_path"]) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
                    tensor = transform(image).unsqueeze(0).to(device)
                logits_rows.append(model(tensor)[0].detach().cpu().numpy())
        logits = np.stack(logits_rows)

        for vocabulary_name in requested_vocabularies:
            vocabulary = vocabularies[vocabulary_name]
            positions = np.argsort(-logits[:, vocabulary], axis=1, kind="stable")[:, :3]
            rankings = [[vocabulary[position] for position in row] for row in positions]
            shifted = logits[:, vocabulary] - logits[:, vocabulary].max(axis=1, keepdims=True)
            probabilities = np.exp(shifted)
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            entropies = -(probabilities * np.log(probabilities + 1e-12)).sum(axis=1)
            metrics, detail = score_rankings(rankings, parent_pairs)
            key = f"{model_name}:{vocabulary_name}"
            model_metrics[key] = metrics
            for sample, ranking, hits, entropy in zip(samples, rankings, detail, entropies):
                predictions.append({
                    "experiment": "imagenet",
                    "method": model_name,
                    "vocabulary": vocabulary_name,
                    "filename": sample["filename"],
                    "breed": sample["breed"],
                    "parent_1": sample["parent_1"],
                    "parent_2": sample["parent_2"],
                    "top1": class_names[ranking[0]],
                    "top2": class_names[ranking[1]],
                    "top3": class_names[ranking[2]],
                    "entropy": float(entropy),
                    **hits,
                })
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    return {
        "sample_count": len(samples),
        "excluded_count": len(excluded),
        "excluded_reasons": dict(
            (reason, sum(item["reason"] == reason for item in excluded))
            for reason in sorted({item["reason"] for item in excluded})
        ),
        "class_order_120": [class_names[index] for index in DOG_INDICES],
        "class_order_24": [class_names[index] for index in parent_indices],
        "methods": model_metrics,
    }, predictions
