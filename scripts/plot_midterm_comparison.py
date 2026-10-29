"""Plot ten-breed results on one shared 258-image evaluation set.

Accuracy, macro-F1, top-3, and confusion matrices are checked against scored
predictions. Test images whose bytes occur in the final training/validation fit
are excluded consistently; historical experiment outputs are never modified.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


ROOT = Path(__file__).resolve().parents[1]
SPLIT_SHA256 = "3caa3a3bd1a2ef7463d2ae45e5401d1be1f30510b2060c9ed98fb18eeadbfd8a"
OUTPUT = ROOT / "docs/figures/ten_breed_hog_mobilenet_comparison"
ABLATION_OUTPUT = ROOT / "docs/figures/ten_breed_backbone_ablation"


def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def expected_test_images():
    """Derive the shared evaluation identities from the audited input hashes."""
    split_path = ROOT / "data/splits.csv"
    assert hashlib.sha256(split_path.read_bytes()).hexdigest() == SPLIT_SHA256
    manifest = read_csv(split_path)
    reference = ROOT / "results/backbone_ablation/ten_breed/mobilenet_v2-seed100"
    inputs = read_csv(reference / "input_hashes.csv")
    metadata = json.loads((reference / "metadata.json").read_text())
    assert metadata["manifest_sha256"] == SPLIT_SHA256
    assert len(inputs) == len(manifest) == 1724
    assert [(row["path"], row["breed"], row["split"]) for row in inputs] == [
        (row["path"], row["breed"], row["split"]) for row in manifest
    ]
    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == metadata["input_identity_sha256"]
    fitted_hashes = {row["sha256"] for row in inputs if row["split"] in ("train", "val")}
    expected = [(row["path"], row["breed"]) for row in inputs
                if row["split"] == "test" and row["sha256"] not in fitted_hashes]
    assert len(expected) == len(set(expected)) == 258
    return expected


def checked_metrics(directory: Path, metric_key: str, prediction_name: str,
                    matrix_name: str, expected):
    report = json.loads((directory / "metrics.json").read_text())
    if "split_sha256" in report:
        assert report["split_sha256"] == SPLIT_SHA256
        assert report["counts"]["test"] == 258
    else:
        metadata = json.loads((directory / "metadata.json").read_text())
        assert metadata["manifest_sha256"] == SPLIT_SHA256
    metrics = report[metric_key]
    predictions = read_csv(directory / prediction_name)
    assert metrics["n_samples"] == len(predictions) == len(expected) == 258
    assert [(row["path"], row["actual"]) for row in predictions] == expected
    actual = np.asarray([row["actual"] for row in predictions])
    predicted = np.asarray([row["predicted"] for row in predictions])
    classes = report["class_order"]
    assert set(actual) == set(classes)
    assert all((row["correct"].lower() == "true") ==
               (row["actual"] == row["predicted"]) for row in predictions)
    scores = np.asarray([[float(row[f"score:{label}"]) for label in classes]
                         for row in predictions])
    assert scores.shape == (258, len(classes)) and np.isfinite(scores).all()
    top3 = np.asarray(classes)[np.argsort(-scores, axis=1, kind="stable")[:, :3]]
    np.testing.assert_array_equal(predicted, top3[:, 0])
    np.testing.assert_array_equal(
        np.asarray([[row[f"top{rank}"] for rank in (1, 2, 3)] for row in predictions]), top3,
    )
    top3_correct = np.any(top3 == actual[:, None], axis=1)
    assert all((row["top3_correct"].lower() == "true") == correct
               for row, correct in zip(predictions, top3_correct))
    np.testing.assert_allclose(
        [accuracy_score(actual, predicted),
         f1_score(actual, predicted, labels=classes, average="macro", zero_division=0),
         float(top3_correct.mean())],
        [metrics["accuracy"], metrics["macro_f1"], metrics["top3_accuracy"]],
        rtol=0, atol=1e-12,
    )
    matrix_rows = read_csv(directory / matrix_name)
    label_key = "actual" if "actual" in matrix_rows[0] else ""
    assert [row[label_key] for row in matrix_rows] == classes
    recorded_matrix = np.array([[int(row[label]) for label in classes] for row in matrix_rows])
    np.testing.assert_array_equal(recorded_matrix, confusion_matrix(actual, predicted, labels=classes))
    plotted = [metrics[metric] for metric in ("accuracy", "macro_f1", "top3_accuracy")]
    assert all(0 <= value <= 1 for value in plotted)
    return plotted


def plot_backbone_ablation():
    results = ROOT / "results/backbone_ablation"
    expected = expected_test_images()
    summary = [row for row in read_csv(results / "summary.csv") if row["study"] == "ten_breed"]
    assert len(summary) == 6
    assert len({row["input_identity_sha256"] for row in summary}) == 1
    for row in summary:
        assert int(row["test_without_fit_duplicates_n"]) == 258
        assert int(row["test_fit_duplicate_count"]) == 1
        predictions = read_csv(results / "ten_breed" / row["variant"] /
                               "test_without_fit_duplicates_predictions.csv")
        assert len(predictions) == 258
        assert [(item["path"], item["actual"]) for item in predictions] == expected
        accuracy = accuracy_score([item["actual"] for item in predictions],
                                  [item["predicted"] for item in predictions])
        np.testing.assert_allclose(accuracy, float(row["test_without_fit_duplicates_accuracy"]),
                                   rtol=0, atol=1e-12)
    random = [row for row in summary if row["model"] == "resnet18_random"]
    assert sorted(int(row["seed"]) for row in random) == [100, 101, 102]
    random_values = np.array([float(row["test_without_fit_duplicates_accuracy"]) for row in random])
    random_summary = [row for row in read_csv(results / "random_seed_summary.csv")
                      if row["study"] == "ten_breed"]
    assert len(random_summary) == 1 and int(random_summary[0]["n_seeds"]) == 3
    random_mean = float(random_summary[0]["test_without_fit_duplicates_accuracy_mean"])
    random_sd = float(random_summary[0]["test_without_fit_duplicates_accuracy_sample_sd"])
    np.testing.assert_allclose([random_mean, random_sd],
                               [random_values.mean(), random_values.std(ddof=1)], rtol=0, atol=1e-12)
    values = []
    for name in ("mobilenet_v2", "resnet18", "efficientnet_b0"):
        matches = [row for row in summary if row["model"] == name]
        assert len(matches) == 1
        values.append(float(matches[0]["test_without_fit_duplicates_accuracy"]) * 100)
    values.append(random_mean * 100)
    figure, axis = plt.subplots(figsize=(6.5, 3.6))
    positions = np.arange(4)
    bars = axis.bar(positions, values, width=0.65,
                    color=["#C48643", "#557A95", "#5D9978", "#949494"])
    axis.errorbar([3], [values[3]], yerr=[random_sd * 100], fmt="none",
                   color="#333333", capsize=4, linewidth=1)
    axis.bar_label(bars, labels=[f"{value:.2f}" for value in values], padding=5, fontsize=9)
    axis.set_xticks(positions, ["MobileNetV2", "ResNet18", "EfficientNet-B0", "Random frozen\nResNet18"])
    axis.tick_params(axis="x", labelsize=9)
    axis.set_ylabel("Accuracy (%)")
    axis.set_ylim(0, 105)
    axis.set_yticks(np.arange(0, 101, 20))
    axis.set_title("Ten-breed backbone comparison (n = 258)", fontsize=11, pad=13)
    axis.grid(axis="y", alpha=0.22, linewidth=0.7)
    axis.set_axisbelow(True)
    figure.text(0.5, 0.015, "Random control: mean ± sample SD across three seeds; not a confidence interval.",
                ha="center", fontsize=8)
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    figure.savefig(ABLATION_OUTPUT.with_suffix(".png"), dpi=300)
    figure.savefig(ABLATION_OUTPUT.with_suffix(".pdf"))
    plt.close(figure)
    caption = (
        "Figure 2. Ten-breed accuracy using frozen features and a linear SVM. "
        "The evaluation uses 258 test images after excluding one recovered test image "
        "that has identical bytes to a validation image. The random frozen ResNet18 "
        "bar shows the mean across three initialization seeds; its error bar shows "
        "sample standard deviation, not a confidence interval.\n\n"
        "Evidence: results/backbone_ablation/summary.csv and random_seed_summary.csv. "
        "The plotted accuracies were checked against the 258-image prediction files, "
        "and the random-control mean and sample SD were recomputed from all three seeds. "
        "The random network was not trained from scratch. All variants use shared "
        "preprocessing and study-specific SVM selection.\n"
    )
    ABLATION_OUTPUT.with_suffix(".txt").write_text(caption, encoding="utf-8")
    print(json.dumps({"test_images": 258, "accuracy_percent": values,
                      "random_sd_percentage_points": random_sd * 100,
                      "png": str(ABLATION_OUTPUT.with_suffix('.png'))}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only-baseline", action="store_true",
                        help="Regenerate Figure 1 only; preserve the existing 258-image Figure 2 files")
    args = parser.parse_args()
    expected = expected_test_images()
    hog = checked_metrics(ROOT / "results/hog_svm_258", "test", "test_predictions.csv",
                          "confusion_matrix.csv", expected)
    mobilenet = checked_metrics(
        ROOT / "results/backbone_ablation/ten_breed/mobilenet_v2-seed100",
        "test_without_fit_duplicates", "test_without_fit_duplicates_predictions.csv",
        "test_without_fit_duplicates_confusion_matrix.csv", expected,
    )

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    figure, axis = plt.subplots(figsize=(6.5, 3.6))
    positions = np.arange(3)
    width = 0.32
    for offset, values, color, label in (
        (-width / 2, hog, "#557A95", "HOG + linear SVM"),
        (width / 2, mobilenet, "#C48643", "Pretrained MobileNetV2 + SVM"),
    ):
        bars = axis.bar(positions + offset, values, width=width, color=color, label=label)
        axis.bar_label(bars, labels=[f"{value:.3f}" for value in values], padding=4, fontsize=9)
    axis.set_xticks(positions, ["Accuracy", "Macro-F1", "Top-3 accuracy"])
    axis.set_ylim(0, 1.08)
    axis.set_yticks(np.arange(0, 1.01, 0.2))
    axis.set_ylabel("Score (0–1)")
    axis.set_title("Ten-breed classification: same test images (n = 258)", fontsize=11, pad=13)
    axis.grid(axis="y", alpha=0.22, linewidth=0.7)
    axis.set_axisbelow(True)
    figure.legend(loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=2, frameon=False, fontsize=9)
    figure.tight_layout(rect=(0, 0.09, 1, 1))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT.with_suffix(".png"), dpi=300)
    figure.savefig(OUTPUT.with_suffix(".pdf"))
    plt.close(figure)

    caption = (
        "Figure 1. HOG + linear SVM and pretrained MobileNetV2 features + linear SVM "
        "on the same 258-image ten-breed test set. All scores use a 0–1 scale.\n\n"
        "Evidence: results/hog_svm_258/metrics.json and "
        "results/backbone_ablation/ten_breed/mobilenet_v2-seed100/metrics.json "
        "(test_without_fit_duplicates). Both methods use the same image identities "
        "after excluding a recovered test image with bytes also present in validation. "
        "Accuracy, macro-F1, top-3, and confusion matrices were independently checked "
        "against saved scores and sample-level predictions. HOG was rerun to provide "
        "complete rankings for the 258-image evaluation.\n"
    )
    OUTPUT.with_suffix(".txt").write_text(caption, encoding="utf-8")
    print(json.dumps({"test_images": len(expected), "hog_scores": hog,
                      "mobilenet_scores": mobilenet,
                      "png": str(OUTPUT.with_suffix('.png'))}, indent=2))
    if not args.only_baseline:
        plot_backbone_ablation()


if __name__ == "__main__":
    main()
