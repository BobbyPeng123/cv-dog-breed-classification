"""Data loading, label matching, and result writing for the benchmark."""

from __future__ import annotations

import csv
import importlib.metadata
import json
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


def normalize_label(value: str) -> str:
    """Return a lowercase label containing only normalized word separators."""
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def match_parent_label(
    label: str,
    class_names: dict[int, str],
    aliases: dict[str, list[str]] | None = None,
) -> set[int]:
    """Match an external parent label to one or more model class indices."""
    target = normalize_label(label)
    normalized = {index: normalize_label(name) for index, name in class_names.items()}
    exact = {index for index, name in normalized.items() if name == target}
    if exact:
        return exact

    alias_targets = (aliases or {}).get(target, [])
    if alias_targets:
        wanted = {normalize_label(name) for name in alias_targets}
        return {index for index, name in normalized.items() if name in wanted}

    return {
        index
        for index, name in normalized.items()
        if target and (target in name or name in target)
    }


def load_annotations(path: Path) -> list[dict[str, str]]:
    """Load and validate the external mixed-breed annotation file."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    required = {"breed", "parent_1", "parent_2", "filename"}
    if not rows:
        raise ValueError(f"Annotation file contains no rows: {path}")
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"Annotation file is missing columns: {sorted(missing)}")
    return rows


def resolve_samples(
    rows: Iterable[dict[str, str]],
    image_root: Path,
    parent_map: dict[str, set[int]],
    max_samples: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Resolve images in annotation order and record excluded samples."""
    included: list[dict[str, Any]] = []
    excluded: list[dict[str, str]] = []
    for row in rows:
        relative = Path(row["filename"])
        image_path = image_root / relative
        if not image_path.is_file():
            matches = sorted(image_path.parent.glob(f"{image_path.stem}.*"))
            if len(matches) == 1:
                image_path = matches[0]
            else:
                excluded.append({"filename": row["filename"], "reason": "image_not_found"})
                continue
        parent_1 = parent_map.get(row["parent_1"], set())
        parent_2 = parent_map.get(row["parent_2"], set())
        if not parent_1 or not parent_2:
            excluded.append({"filename": row["filename"], "reason": "unmatched_parent_label"})
            continue
        included.append({
            **row,
            "image_path": image_path,
            "parent_1_indices": set(parent_1),
            "parent_2_indices": set(parent_2),
        })
        if max_samples is not None and len(included) >= max_samples:
            break
    if not included:
        raise ValueError("No usable benchmark samples were found")
    return included, excluded


def load_config(path: Path, repo_root: Path) -> dict[str, Any]:
    """Load the single benchmark configuration and resolve repository paths."""
    config = json.loads(path.read_text(encoding="utf-8"))
    for key in ("annotations", "images", "stanford_images", "results"):
        value = Path(config["paths"][key])
        config["paths"][key] = value if value.is_absolute() else repo_root / value
    return config


def current_commit(repo_root: Path) -> str:
    """Return the current Git commit when available."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else "unavailable"


def dependency_versions() -> dict[str, str]:
    """Return versions of benchmark dependencies installed in the active environment."""
    output = {}
    for package in ("numpy", "pandas", "Pillow", "torch", "torchvision", "transformers"):
        try:
            output[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            output[package] = "not-installed"
    return output


def write_results(
    output_dir: Path,
    metrics: dict[str, Any],
    predictions: list[dict[str, Any]],
    run_details: dict[str, Any],
) -> None:
    """Write the three repository-standard benchmark result files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    serializable = dict(metrics)
    serializable["run"] = {
        **run_details,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(serializable, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    fieldnames = sorted({key for row in predictions for key in row})
    with (output_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(predictions)

    run_md = f"""# {run_details['run_id']} - Mixed-Breed Benchmark

**Status: Completed**

- Execution mode: {run_details['mode']}
- Code commit SHA used for the run: {run_details['commit']}
- Exact command: `{run_details['command']}`
- Configuration path: `{run_details['config_path']}`
- Dataset source and version: {run_details['dataset_source']}
- Environment and dependency versions: `{json.dumps(run_details['dependencies'], sort_keys=True)}`
- Hardware: {run_details['hardware']}
- Device: {run_details['device']}
- Experiment: {run_details['experiment']}
- Evaluated sample count: {metrics['sample_count']}
- Seed: {run_details['seed']}
- Source identifiers: `{json.dumps(run_details['source_identifiers'], sort_keys=True)}`
- Effective settings: `{json.dumps(metrics['effective_settings'], sort_keys=True)}`
- Class ordering: stored in `metrics.json`
- Metric definition: both-label and at-least-one-label recovery within the stable Top-2 and Top-3 rankings

## Evidence

- Metrics file: `metrics.json`
- Predictions with sample identifiers and source labels: `predictions.csv`

## Limitations

The external labels are source category labels, not DNA- or pedigree-verified ancestry. Smoke runs verify execution on a fixed small prefix and are not reportable benchmark results.
"""
    (output_dir / "run.md").write_text(run_md, encoding="utf-8")
