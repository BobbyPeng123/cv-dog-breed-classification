"""Command-line entry point for the mixed-breed benchmark."""

from __future__ import annotations

import argparse
import copy
import random
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from mixed_breed_benchmark.data import (
    current_commit,
    dependency_versions,
    load_annotations,
    load_config,
    write_results,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs/mixed_breed_benchmark.json"
EXPERIMENTS = ("imagenet", "vlm", "fusion", "qwen", "finetune")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run mixed-breed recovery experiments")
    parser.add_argument("--experiment", choices=EXPERIMENTS, required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps", "auto"), default="auto")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def resolve_device(requested: str) -> str:
    import torch

    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available")
    return requested


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_config(config_path, REPO_ROOT)
    effective_config = copy.deepcopy(config)
    if args.mode == "smoke":
        if args.experiment == "imagenet":
            effective_config["imagenet"]["models"] = config["imagenet"]["smoke_models"]
        elif args.experiment == "vlm":
            effective_config["vlm"]["models"] = config["vlm"]["smoke_models"]
            effective_config["vlm"]["pairwise_prompts"] = False
        elif args.experiment == "fusion":
            effective_config["fusion"]["models"] = config["fusion"]["smoke_models"]
    device = resolve_device(args.device)
    max_samples = args.max_samples
    if max_samples is None and args.mode == "smoke":
        max_samples = 8
    if max_samples is not None and max_samples <= 0:
        raise ValueError("--max-samples must be positive")

    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass

    rows = load_annotations(config["paths"]["annotations"])
    common = (
        rows,
        config["paths"]["images"],
        config["aliases"],
        device,
        max_samples,
    )
    if args.experiment == "imagenet":
        from mixed_breed_benchmark.imagenet import run
        metrics, predictions = run(rows, config["paths"]["images"], effective_config["imagenet"], config["aliases"], device, max_samples)
    elif args.experiment == "vlm":
        from mixed_breed_benchmark.vlm_fusion import run_vlm
        metrics, predictions = run_vlm(*common[:2], effective_config["vlm"], *common[2:])
    elif args.experiment == "fusion":
        from mixed_breed_benchmark.vlm_fusion import run_fusion
        metrics, predictions = run_fusion(
            rows,
            config["paths"]["images"],
            effective_config["vlm"],
            effective_config["fusion"],
            config["aliases"],
            device,
            max_samples,
        )
    elif args.experiment == "qwen":
        from mixed_breed_benchmark.extra_controls import run_qwen
        metrics, predictions = run_qwen(*common[:2], config["qwen"], *common[2:])
    else:
        from mixed_breed_benchmark.extra_controls import run_finetune
        metrics, predictions = run_finetune(
            rows,
            config["paths"]["images"],
            config["paths"]["stanford_images"],
            config["finetune"],
            config["aliases"],
            device,
            max_samples,
            args.mode == "smoke",
        )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{timestamp}-{args.experiment}"
    output_dir = (
        config["paths"]["results"] / "smoke" / args.experiment
        if args.mode == "smoke"
        else config["paths"]["results"] / run_id
    )
    run_details = {
        "run_id": run_id,
        "mode": args.mode,
        "commit": current_commit(REPO_ROOT),
        "command": " ".join(shlex.quote(value) for value in sys.argv),
        "config_path": str(config_path.relative_to(REPO_ROOT)),
        "dataset_source": f"{config['source']['repository']}@{config['source']['revision']}",
        "device": device,
        "hardware": (
            torch.cuda.get_device_name(0)
            if device == "cuda"
            else ("Apple Metal Performance Shaders" if device == "mps" else "CPU")
        ),
        "experiment": args.experiment,
        "seed": seed,
        "max_samples": max_samples,
        "dependencies": dependency_versions(),
        "source_identifiers": config["source"],
    }
    metrics["scope"] = "exploratory recovery of externally assigned source category labels"
    experiment_settings = effective_config[args.experiment]
    if args.experiment == "fusion":
        experiment_settings = {"vlm": effective_config["vlm"], "fusion": effective_config["fusion"]}
    metrics["effective_settings"] = {
        "mode": args.mode,
        "device": device,
        "max_samples": max_samples,
        "seed": seed,
        "experiment": experiment_settings,
    }
    metrics["metric_definitions"] = {
        "both_top_k": "both source category labels have a mapped class in the first k ranked predictions",
        "one_top_k": "at least one source category label has a mapped class in the first k ranked predictions",
        "tie_handling": "stable descending rank in configured class order",
    }
    write_results(output_dir, metrics, predictions, run_details)
    print(f"Wrote {len(predictions)} prediction rows to {output_dir}")


if __name__ == "__main__":
    main()
