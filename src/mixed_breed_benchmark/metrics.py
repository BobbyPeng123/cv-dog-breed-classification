"""Pure metric, grouping, and ranking functions for the benchmark."""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Sequence

import numpy as np


def score_rankings(
    rankings: Sequence[Sequence[int]],
    parent_pairs: Sequence[tuple[set[int], set[int]]],
) -> tuple[dict[str, float], list[dict[str, int]]]:
    """Calculate both-label and at-least-one-label Top-2/Top-3 metrics."""
    if len(rankings) != len(parent_pairs) or not rankings:
        raise ValueError("Rankings and parent labels must contain the same non-zero number of rows")
    totals = Counter()
    details: list[dict[str, int]] = []
    for ranking, (parent_1, parent_2) in zip(rankings, parent_pairs):
        if len(ranking) < 3:
            raise ValueError("Each ranking must contain at least three predictions")
        top2 = set(ranking[:2])
        top3 = set(ranking[:3])
        hit_1_2, hit_2_2 = bool(top2 & parent_1), bool(top2 & parent_2)
        hit_1_3, hit_2_3 = bool(top3 & parent_1), bool(top3 & parent_2)
        row = {
            "both_top2": int(hit_1_2 and hit_2_2),
            "one_top2": int(hit_1_2 or hit_2_2),
            "both_top3": int(hit_1_3 and hit_2_3),
            "one_top3": int(hit_1_3 or hit_2_3),
        }
        totals.update(row)
        details.append(row)
    count = len(rankings)
    metrics = {key: totals[key] / count for key in details[0]}
    return metrics, details


def residual_ranking(image_feature: np.ndarray, text_features: np.ndarray, strength: float) -> list[int]:
    """Return Top-3 indices after removing a scaled Top-1 text direction."""
    image = np.asarray(image_feature, dtype=float)
    texts = np.asarray(text_features, dtype=float)
    if image.ndim != 1 or texts.ndim != 2 or texts.shape[1] != image.shape[0]:
        raise ValueError("Image and text feature shapes are incompatible")
    similarities = texts @ image
    top1 = int(np.argmax(similarities))
    direction = texts[top1]
    residual = image - strength * float(image @ direction) * direction
    norm = float(np.linalg.norm(residual))
    if norm <= 1e-12:
        raise ValueError("Residual feature has zero norm")
    residual_scores = texts @ (residual / norm)
    residual_scores[top1] = -np.inf
    remaining = np.argsort(-residual_scores, kind="stable")[:2]
    return [top1, int(remaining[0]), int(remaining[1])]


def score_group_rankings(
    predicted_names: Sequence[Sequence[str]],
    parent_names: Sequence[tuple[str, str]],
    groups: dict[str, str],
    strict_same_group: bool = False,
) -> dict[str, float]:
    """Score Top-K recovery after mapping breeds to broader groups."""
    rows: list[tuple[set[int], set[int]]] = []
    rankings: list[list[int]] = []
    group_ids = {name: index for index, name in enumerate(sorted(set(groups.values())))}
    for predicted, parents in zip(predicted_names, parent_names):
        predicted_groups = [group_ids[groups[name]] for name in predicted[:3]]
        first = group_ids[groups[parents[0]]]
        second = group_ids[groups[parents[1]]]
        if first == second and strict_same_group:
            sentinel = len(group_ids)
            rows.append(({first}, {sentinel}))
            occurrence = 0
            adjusted = []
            for group in predicted_groups:
                if group == first:
                    occurrence += 1
                    adjusted.append(first if occurrence == 1 else sentinel)
                else:
                    adjusted.append(group)
            rankings.append(adjusted)
        else:
            rows.append(({first}, {second}))
            rankings.append(predicted_groups)
    metrics, _ = score_rankings(rankings, rows)
    return metrics


def selective_metrics(
    entropies: Iterable[float],
    detail_rows: Sequence[dict[str, int]],
    coverages: Sequence[float],
) -> list[dict[str, Any]]:
    """Calculate recovery rates for the lowest-entropy sample prefixes."""
    entropy_values = list(entropies)
    if len(entropy_values) != len(detail_rows):
        raise ValueError("Entropy and metric rows must align")
    order = np.argsort(entropy_values, kind="stable")
    output = []
    for coverage in coverages:
        if not 0 < coverage <= 1:
            raise ValueError("Coverage must be in the interval (0, 1]")
        count = max(1, int(len(order) * coverage))
        subset = [detail_rows[index] for index in order[:count]]
        output.append({
            "coverage": coverage,
            "samples": count,
            **{key: sum(row[key] for row in subset) / count for key in subset[0]},
        })
    return output
