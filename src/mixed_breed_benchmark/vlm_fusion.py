"""VLM inference, test-time augmentation, fusion, and residual ranking."""

from __future__ import annotations

from typing import Any

import numpy as np

from .data import match_parent_label, resolve_samples
from .imagenet import imagenet_categories
from .metrics import score_rankings


MODEL_IDS = {
    "clip_vit_b32": "openai/clip-vit-base-patch32",
    "clip_vit_l14": "openai/clip-vit-large-patch14",
    "siglip_base": "google/siglip-base-patch16-224",
    "siglip_so400m": "google/siglip-so400m-patch14-384",
}


def _tensor_output(value):
    if hasattr(value, "pooler_output"):
        return value.pooler_output
    if isinstance(value, tuple):
        return value[0]
    return value


def _normalize(tensor):
    return tensor / tensor.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def _load_model(name: str, device: str):
    from transformers import AutoModel, AutoProcessor

    if name not in MODEL_IDS:
        raise ValueError(f"Unsupported VLM: {name}")
    model_id = MODEL_IDS[name]
    model = AutoModel.from_pretrained(model_id).to(device).eval()
    processor = AutoProcessor.from_pretrained(model_id)
    return model, processor


def _encode(
    name: str,
    samples: list[dict[str, Any]],
    class_names: list[str],
    templates: list[str],
    device: str,
    flip_tta: bool,
) -> tuple[np.ndarray, np.ndarray]:
    import torch
    from PIL import Image, ImageOps

    model, processor = _load_model(name, device)
    text_rows = []
    with torch.inference_mode():
        for class_name in class_names:
            prompts = [template.format(class_name) for template in templates]
            padding = "max_length" if name.startswith("siglip") else True
            inputs = processor(text=prompts, padding=padding, return_tensors="pt").to(device)
            features = _normalize(_tensor_output(model.get_text_features(**inputs)))
            mean = features.mean(dim=0)
            text_rows.append(mean / mean.norm().clamp_min(1e-12))
        text_features = torch.stack(text_rows)

        image_rows = []
        for sample in samples:
            with Image.open(sample["image_path"]) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                images = [image, ImageOps.mirror(image)] if flip_tta else [image]
                inputs = processor(images=images, return_tensors="pt").to(device)
                features = _normalize(_tensor_output(model.get_image_features(**inputs)))
                mean = features.mean(dim=0)
                image_rows.append(mean / mean.norm().clamp_min(1e-12))
        image_features = torch.stack(image_rows)
    output = image_features.cpu().numpy(), text_features.cpu().numpy()
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return output


def _prepare_samples(rows, image_root, aliases, max_samples):
    class_map = imagenet_categories()
    labels = sorted({row["parent_1"] for row in rows} | {row["parent_2"] for row in rows})
    parent_map = {label: match_parent_label(label, class_map, aliases) for label in labels}
    samples, excluded = resolve_samples(rows, image_root, parent_map, max_samples)
    class_indices = sorted(set().union(*(parent_map.values())))
    class_names = [class_map[index] for index in class_indices]
    parents = [(sample["parent_1_indices"], sample["parent_2_indices"]) for sample in samples]
    return class_map, class_indices, class_names, samples, excluded, parents


def _records(experiment, method, samples, rankings, names, details, entropies=None):
    if entropies is None:
        entropies = [None] * len(samples)
    return [{
        "experiment": experiment,
        "method": method,
        "vocabulary": "24",
        "filename": sample["filename"],
        "breed": sample["breed"],
        "parent_1": sample["parent_1"],
        "parent_2": sample["parent_2"],
        "top1": names[ranking[0]],
        "top2": names[ranking[1]],
        "top3": names[ranking[2]],
        "entropy": None if entropy is None else float(entropy),
        **hits,
    } for sample, ranking, hits, entropy in zip(samples, rankings, details, entropies)]


def _softmax_entropy(scores: np.ndarray) -> np.ndarray:
    shifted = scores - scores.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return -(probabilities * np.log(probabilities + 1e-12)).sum(axis=1)


def _pairwise_prompt_control(model_name, samples, indices, names, parents, device):
    """Score every unordered source-parent pair with a CLIP model."""
    import itertools
    import torch
    from PIL import Image, ImageOps

    model, processor = _load_model(model_name, device)
    pairs = list(itertools.combinations(range(len(indices)), 2))
    prompts = [f"a photo of a {names[first]} and {names[second]} mix dog" for first, second in pairs]
    with torch.inference_mode():
        text_inputs = processor(text=prompts, padding=True, return_tensors="pt").to(device)
        text_features = _normalize(_tensor_output(model.get_text_features(**text_inputs)))
        ranked_pairs = []
        for sample in samples:
            with Image.open(sample["image_path"]) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            image_inputs = processor(images=image, return_tensors="pt").to(device)
            image_feature = _normalize(_tensor_output(model.get_image_features(**image_inputs)))
            scores = (image_feature @ text_features.T)[0]
            positions = torch.topk(scores, k=5).indices.cpu().tolist()
            ranked_pairs.append([pairs[position] for position in positions])
    rows = []
    totals = {"exact_pair_top1": 0, "exact_pair_top3": 0, "exact_pair_top5": 0}
    for sample, ranked, (parent_1, parent_2) in zip(samples, ranked_pairs, parents):
        def matches(pair):
            first, second = indices[pair[0]], indices[pair[1]]
            return (first in parent_1 and second in parent_2) or (first in parent_2 and second in parent_1)

        hits = {
            "exact_pair_top1": int(matches(ranked[0])),
            "exact_pair_top3": int(any(matches(pair) for pair in ranked[:3])),
            "exact_pair_top5": int(any(matches(pair) for pair in ranked[:5])),
        }
        for key, value in hits.items():
            totals[key] += value
        rows.append({
            "experiment": "vlm",
            "method": f"{model_name}_pairwise",
            "vocabulary": "276_pairs",
            "filename": sample["filename"],
            "breed": sample["breed"],
            "parent_1": sample["parent_1"],
            "parent_2": sample["parent_2"],
            "top1": f"{names[ranked[0][0]]} + {names[ranked[0][1]]}",
            **hits,
        })
    count = len(samples)
    return {key: value / count for key, value in totals.items()}, rows


def run_vlm(rows, image_root, settings, aliases, device, max_samples):
    """Run each configured CLIP or SigLIP model independently."""
    class_map, indices, names, samples, excluded, parents = _prepare_samples(
        rows, image_root, aliases, max_samples
    )
    metrics = {}
    predictions = []
    for model_name in settings["models"]:
        images, texts = _encode(
            model_name,
            samples,
            names,
            settings["prompt_templates"],
            device,
            bool(settings.get("flip_tta", False)),
        )
        scores = images @ texts.T
        ranking_positions = np.argsort(-scores, axis=1, kind="stable")[:, :3]
        rankings = [[indices[position] for position in row] for row in ranking_positions]
        method_metrics, details = score_rankings(rankings, parents)
        metrics[model_name] = method_metrics
        predictions.extend(_records(
            "vlm", model_name, samples, rankings, class_map, details, _softmax_entropy(scores)
        ))
    if settings.get("pairwise_prompts", False):
        pair_model = settings.get("pairwise_model", "clip_vit_l14")
        pair_metrics, pair_predictions = _pairwise_prompt_control(
            pair_model, samples, indices, names, parents, device
        )
        metrics[f"{pair_model}_pairwise"] = pair_metrics
        predictions.extend(pair_predictions)
    return {
        "sample_count": len(samples),
        "excluded_count": len(excluded),
        "class_order_24": names,
        "methods": metrics,
    }, predictions


def _zscore(matrix: np.ndarray) -> np.ndarray:
    return (matrix - matrix.mean(axis=1, keepdims=True)) / (
        matrix.std(axis=1, keepdims=True) + 1e-8
    )


def run_fusion(rows, image_root, vlm_settings, fusion_settings, aliases, device, max_samples):
    """Run score fusion and residual ranking for two configured VLMs."""
    class_map, indices, names, samples, excluded, parents = _prepare_samples(
        rows, image_root, aliases, max_samples
    )
    model_names = fusion_settings["models"]
    if len(model_names) != 2:
        raise ValueError("Fusion requires exactly two configured VLM models")
    encoded = [
        _encode(
            name,
            samples,
            names,
            vlm_settings["prompt_templates"],
            device,
            bool(vlm_settings.get("flip_tta", False)),
        )
        for name in model_names
    ]
    base_scores = [images @ texts.T for images, texts in encoded]
    methods = {}
    predictions = []

    for weight in fusion_settings["weights"]:
        fused = weight * _zscore(base_scores[0]) + (1 - weight) * _zscore(base_scores[1])
        positions = np.argsort(-fused, axis=1, kind="stable")[:, :3]
        rankings = [[indices[position] for position in row] for row in positions]
        key = f"linear_fusion_{weight:.2f}"
        method_metrics, details = score_rankings(rankings, parents)
        methods[key] = method_metrics
        predictions.extend(_records(
            "fusion", key, samples, rankings, class_map, details, _softmax_entropy(fused)
        ))

    for strength in fusion_settings["residual_strengths"]:
        residual_sets = []
        for images, texts in encoded:
            scores = images @ texts.T
            residual_scores = np.empty_like(scores)
            for row_index, image in enumerate(images):
                top1 = int(np.argmax(scores[row_index]))
                direction = texts[top1]
                residual = image - strength * float(image @ direction) * direction
                residual /= max(float(np.linalg.norm(residual)), 1e-12)
                residual_scores[row_index] = residual @ texts.T
            residual_sets.append(residual_scores)
        base_fused = 0.5 * _zscore(base_scores[0]) + 0.5 * _zscore(base_scores[1])
        residual_fused = 0.5 * _zscore(residual_sets[0]) + 0.5 * _zscore(residual_sets[1])
        positions = []
        for base_row, residual_row in zip(base_fused, residual_fused):
            top1 = int(np.argmax(base_row))
            remaining = residual_row.copy()
            remaining[top1] = -np.inf
            next_two = np.argsort(-remaining, kind="stable")[:2]
            positions.append([top1, int(next_two[0]), int(next_two[1])])
        rankings = [[indices[position] for position in row] for row in positions]
        key = f"residual_fusion_{strength:.2f}"
        method_metrics, details = score_rankings(rankings, parents)
        methods[key] = method_metrics
        predictions.extend(_records(
            "fusion", key, samples, rankings, class_map, details, _softmax_entropy(base_fused)
        ))

    return {
        "sample_count": len(samples),
        "excluded_count": len(excluded),
        "class_order_24": names,
        "methods": methods,
    }, predictions
