"""Create reviewable benchmark summaries and figures from saved predictions."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MATPLOTLIB_CACHE = REPO_ROOT / "data/cache/matplotlib"
MATPLOTLIB_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MATPLOTLIB_CACHE))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


sys.path.insert(0, str(REPO_ROOT / "src"))

from mixed_breed_benchmark.data import normalize_label  # noqa: E402
from mixed_breed_benchmark.metrics import score_group_rankings  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze a completed mixed-breed benchmark run")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "docs/figures/mixed_breed_benchmark",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics_path = args.run_dir / "metrics.json"
    predictions_path = args.run_dir / "predictions.csv"
    if not metrics_path.is_file() or not predictions_path.is_file():
        raise FileNotFoundError("Run directory must contain metrics.json and predictions.csv")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    predictions = pd.read_csv(predictions_path)
    required = {"method", "vocabulary", "breed", "both_top2", "one_top2", "both_top3", "one_top3"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Predictions are missing analysis columns: {sorted(missing)}")

    scored = predictions.dropna(subset=["both_top2", "one_top2", "both_top3", "one_top3"]).copy()
    if scored.empty:
        raise ValueError("Predictions contain no Top-K recovery rows")
    scored["method_key"] = scored["method"].astype(str) + ":" + scored["vocabulary"].astype(str)
    summary = (
        scored.groupby("method_key", sort=True)[["both_top2", "one_top2", "both_top3", "one_top3"]]
        .mean()
        .sort_values("both_top2", ascending=False)
    )
    args.output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output / "method_summary.csv")

    ax = (summary[["both_top2", "both_top3"]] * 100).plot(
        kind="bar",
        figsize=(10, 5),
        color=["#4C78A8", "#F58518"],
        rot=20,
    )
    ax.set_ylabel("Both-label recovery rate (%)")
    ax.set_title(f"Mixed-Breed Benchmark ({metrics['sample_count']} samples)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(["Both labels in Top-2", "Both labels in Top-3"])
    plt.tight_layout()
    plt.savefig(args.output / "method_comparison.png", dpi=220, bbox_inches="tight")
    plt.close()

    combination = (
        scored.groupby(["method_key", "breed"], sort=True)[["both_top2", "both_top3"]]
        .mean()
        .reset_index()
    )
    combination.to_csv(args.output / "combination_summary.csv", index=False)

    if "entropy" in scored and scored["entropy"].notna().any():
        coverage_rows = []
        for method, group in scored.dropna(subset=["entropy"]).groupby("method_key", sort=True):
            ordered = group.sort_values("entropy", kind="stable")
            for coverage in (0.3, 0.5, 0.7, 0.85, 1.0):
                count = max(1, int(len(ordered) * coverage))
                subset = ordered.iloc[:count]
                coverage_rows.append({
                    "method": method,
                    "coverage": coverage,
                    "samples": count,
                    "both_top2": subset["both_top2"].mean(),
                    "one_top2": subset["one_top2"].mean(),
                    "both_top3": subset["both_top3"].mean(),
                })
        pd.DataFrame(coverage_rows).to_csv(args.output / "selective_prediction.csv", index=False)

    config = json.loads((REPO_ROOT / "configs/mixed_breed_benchmark.json").read_text(encoding="utf-8"))
    akc_groups = {normalize_label(name): group for name, group in config["groups"]["akc"].items()}
    group_rows = []
    for method, group in scored.groupby("method_key", sort=True):
        predicted = [
            [normalize_label(row.top1), normalize_label(row.top2), normalize_label(row.top3)]
            for row in group.itertuples(index=False)
        ]
        parents = [
            (normalize_label(row.parent_1), normalize_label(row.parent_2))
            for row in group.itertuples(index=False)
        ]
        referenced = {name for row in predicted for name in row} | {name for row in parents for name in row}
        if referenced <= set(akc_groups):
            group_rows.append({
                "method": method,
                **score_group_rankings(predicted, parents, akc_groups),
            })
    if group_rows:
        pd.DataFrame(group_rows).to_csv(args.output / "akc_group_summary.csv", index=False)
    source = {
        "run_directory": str(args.run_dir),
        "metrics_file": str(metrics_path),
        "predictions_file": str(predictions_path),
        "sample_count": metrics["sample_count"],
        "scope": metrics.get("scope"),
    }
    (args.output / "source.json").write_text(
        json.dumps(source, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote analysis outputs to {args.output}")


if __name__ == "__main__":
    main()
