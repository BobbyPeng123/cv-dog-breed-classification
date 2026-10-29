"""Independently check scored evidence and summarize the complete backbone suite.

No source image or feature-cache bytes are read. The default summary requires
all six predeclared variants in both studies. Paired tests are exploratory,
unadjusted comparisons conditional on the fixed evaluation samples and fitted
models. Four-retriever measurements are validation results, never test results.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


REPO = Path(__file__).resolve().parents[1]
VARIANTS = (
    ("mobilenet_v2", 100), ("resnet18", 100), ("efficientnet_b0", 100),
    ("resnet18_random", 100), ("resnet18_random", 101), ("resnet18_random", 102),
)
STUDIES = {
    "ten_breed": {
        "manifest": REPO / "data/splits.csv",
        "sha256": "3caa3a3bd1a2ef7463d2ae45e5401d1be1f30510b2060c9ed98fb18eeadbfd8a",
        "path_key": "path", "evaluation": "test", "classes": 10,
        "counts": {"train": 1206, "val": 259, "test": 259},
        "c_values": [0.001, 0.01, 0.1, 1.0, 10.0],
    },
    "four_retrievers": {
        "manifest": REPO / "experiments/four_retrievers/workspace/iv_m_candidate_split_400.csv",
        "sha256": "d3893d4be1664e40929a0eef5dfcfa149e87b9a8c3acf2b042356bdb50e4bdde",
        "path_key": "source_path", "evaluation": "validation", "classes": 4,
        "counts": {"train": 256, "val": 64},
        "c_values": [0.01, 0.1, 1.0, 10.0],
    },
}
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 100


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        check(reader.fieldnames and len(reader.fieldnames) == len(set(reader.fieldnames)),
              f"Missing or duplicate CSV columns: {path}")
        rows = list(reader)
    check(all(None not in row and None not in row.values() for row in rows),
          f"Malformed CSV row: {path}")
    return reader.fieldnames, rows


def write_csv(path, rows):
    check(bool(rows), f"No rows to save: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def expect_close(actual, expected, location, tolerance=1e-10):
    check(np.isfinite(float(actual)) and abs(float(actual) - float(expected)) <= tolerance,
          f"Metric mismatch at {location}: recorded={actual}, recomputed={expected}")


def boolean(value):
    check(str(value).lower() in ("true", "false"), f"Invalid Boolean field: {value}")
    return str(value).lower() == "true"


def expected_rows(study):
    spec = STUDIES[study]
    check(hashlib.sha256(spec["manifest"].read_bytes()).hexdigest() == spec["sha256"],
          f"Pinned manifest changed: {study}")
    _, original = read_csv(spec["manifest"])
    if study == "four_retrievers":
        original = [row for row in original if row["split"] != "test"]
    rows = [{"path": row[spec["path_key"]], "breed": row["breed"],
             "split": "val" if row["split"] == "validation" else row["split"],
             "sha256": row.get("sha256")} for row in original]
    check(Counter(row["split"] for row in rows) == spec["counts"], f"Manifest counts changed: {study}")
    check(len({row["path"] for row in rows}) == len(rows), f"Duplicate manifest identities: {study}")
    classes = sorted({row["breed"] for row in rows})
    check(len(classes) == spec["classes"], f"Manifest class count changed: {study}")
    return rows, classes


def validate_inputs(directory, metadata, expected, study):
    fields, hashes = read_csv(directory / "input_hashes.csv")
    check(fields == ["path", "breed", "split", "sha256"], f"Input hash columns changed: {directory}")
    check(len(hashes) == len(expected), f"Input hash row count mismatch: {directory}")
    for recorded, wanted in zip(hashes, expected):
        for key in ("path", "breed", "split"):
            check(recorded[key] == wanted[key], f"Input identity/order mismatch: {directory}, {key}")
        check(len(recorded["sha256"]) == 64 and all(c in "0123456789abcdef" for c in recorded["sha256"]),
              f"Malformed image checksum: {directory}")
        if wanted["sha256"] is not None:
            check(recorded["sha256"] == wanted["sha256"], f"Pinned image checksum mismatch: {directory}")
    if study == "four_retrievers":
        check(len({row["sha256"] for row in hashes}) == len(hashes), f"Duplicate four-retriever input bytes: {directory}")
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    check(digest == metadata["input_identity_sha256"], f"Input identity aggregate mismatch: {directory}")
    check(metadata["input_count"] == len(expected), f"Metadata input count mismatch: {directory}")
    check(metadata["loaded_partition_counts"] == dict(Counter(row["split"] for row in expected)),
          f"Metadata loaded partitions mismatch: {directory}")
    check(metadata["test_image_bytes_read"] is (study == "ten_breed"), f"Unexpected test-read declaration: {directory}")
    if study == "four_retrievers":
        check(all(row["split"] != "test" for row in hashes), f"Test identity in four-retriever inputs: {directory}")
        check(not (directory / "test_predictions.csv").exists()
              and not (directory / "test_confusion_matrix.csv").exists(),
              f"Unexpected four-retriever test output: {directory}")
    fitted_hashes = {row["sha256"] for row in hashes if row["split"] in ("train", "val")}
    excluded_test_paths = {row["path"] for row in hashes
                           if row["split"] == "test" and row["sha256"] in fitted_hashes}
    return digest, excluded_test_paths


def audit_predictions(directory, prefix, expected, classes, reported):
    fields, rows = read_csv(directory / f"{prefix}_predictions.csv")
    wanted_split = "val" if prefix == "validation" else "test"
    wanted_rows = [row for row in expected if row["split"] == wanted_split]
    check(len(rows) == len(wanted_rows), f"Prediction count mismatch: {directory}/{prefix}")
    score_fields = [f"score:{label}" for label in classes]
    check([name for name in fields if name.startswith("score:")] == score_fields,
          f"Score class ordering mismatch: {directory}/{prefix}")
    check(len({row["path"] for row in rows}) == len(rows), f"Duplicate predictions: {directory}/{prefix}")
    scores = np.asarray([[float(row[name]) for name in score_fields] for row in rows])
    check(np.isfinite(scores).all(), f"Non-finite class scores: {directory}/{prefix}")
    ranks = np.argsort(-scores, axis=1, kind="stable")
    label_to_index = {label: index for index, label in enumerate(classes)}
    matrix = np.zeros((len(classes), len(classes)), dtype=int)
    correct = []
    top3_correct = []
    for index, (row, wanted) in enumerate(zip(rows, wanted_rows)):
        check(row["path"] == wanted["path"] and row["actual"] == wanted["breed"]
              and row["split"] == wanted["split"],
              f"Prediction identity/order/label mismatch: {directory}/{prefix}, row {index}")
        ranked = [classes[j] for j in ranks[index, :3]]
        check(row["predicted"] == ranked[0], f"Prediction disagrees with scores: {directory}/{prefix}")
        check([row[f"top{k}"] for k in (1, 2, 3)] == ranked, f"Top-3 labels disagree with scores: {directory}/{prefix}")
        success = row["actual"] == row["predicted"]
        top_success = row["actual"] in ranked
        check(boolean(row["correct"]) == success and boolean(row["top3_correct"]) == top_success,
              f"Saved correctness field mismatch: {directory}/{prefix}")
        correct.append(success)
        top3_correct.append(top_success)
        matrix[label_to_index[row["actual"]], label_to_index[row["predicted"]]] += 1
    diagonal = np.diag(matrix)
    denominator = matrix.sum(axis=0) + matrix.sum(axis=1)
    per_class_f1 = np.divide(2 * diagonal, denominator, out=np.zeros(len(classes)), where=denominator != 0)
    computed = {"n_samples": len(rows), "accuracy": float(np.mean(correct)),
                "macro_f1": float(per_class_f1.mean()), "top3_accuracy": float(np.mean(top3_correct))}
    check(reported["n_samples"] == len(rows), f"Reported evaluation count mismatch: {directory}/{prefix}")
    for name in ("accuracy", "macro_f1", "top3_accuracy"):
        expect_close(reported[name], computed[name], f"{directory}/{prefix}/{name}")
    matrix_fields, matrix_rows = read_csv(directory / f"{prefix}_confusion_matrix.csv")
    check(matrix_fields == ["actual", *classes] and [row["actual"] for row in matrix_rows] == classes,
          f"Confusion matrix labels/order mismatch: {directory}/{prefix}")
    recorded_matrix = np.asarray([[int(row[label]) for label in classes] for row in matrix_rows])
    check(np.array_equal(recorded_matrix, matrix), f"Confusion matrix counts mismatch: {directory}/{prefix}")
    return computed, rows, np.asarray(correct, dtype=bool)


def validate_secondary_predictions(filtered_rows, original_rows, directory):
    """Allow last-bit BLAS score differences while preserving discrete evidence."""
    original_by_path = {row["path"]: row for row in original_rows}
    for row in filtered_rows:
        check(row["path"] in original_by_path, f"Unknown secondary test identity: {directory}")
        original = original_by_path[row["path"]]
        discrete = {key: value for key, value in row.items() if not key.startswith("score:")}
        original_discrete = {key: value for key, value in original.items() if not key.startswith("score:")}
        check(discrete == original_discrete,
              f"Secondary test prediction fields differ from original predictions: {directory}, {row['path']}")
        score_keys = sorted(key for key in row if key.startswith("score:"))
        check(score_keys == sorted(key for key in original if key.startswith("score:")),
              f"Secondary test score columns differ: {directory}, {row['path']}")
        check(np.allclose([float(row[key]) for key in score_keys],
                          [float(original[key]) for key in score_keys], atol=1e-12, rtol=1e-12),
              f"Secondary test scores differ beyond numerical tolerance: {directory}, {row['path']}")


def validate_variant(results_root, study, name, seed, expected, classes):
    spec = STUDIES[study]
    variant = f"{name}-seed{seed}"
    directory = results_root / study / variant
    status = read_json(directory / "status.json")
    metadata = read_json(directory / "metadata.json")
    metrics = read_json(directory / "metrics.json")
    check(status["status"] == "completed" and metadata["status"] == "completed", f"Incomplete variant: {directory}")
    for record in (metadata, metrics):
        check(record["study"] == study and record["variant"] == variant, f"Variant identity mismatch: {directory}")
    check(metadata["manifest_sha256"] == spec["sha256"], f"Recorded manifest mismatch: {directory}")
    check(metrics["class_order"] == classes, f"Recorded class order mismatch: {directory}")
    check(metrics["evaluation_split"] == spec["evaluation"], f"Evaluation split mismatch: {directory}")
    check(metrics["final_fit"] == ("train + validation" if study == "ten_breed" else "train only"),
          f"Final-fit protocol mismatch: {directory}")
    model = metadata["model"]
    check(model["name"] == name and model["initialization_seed"] == seed,
          f"Model or seed mismatch: {directory}")
    check(model["frozen"] is True and model["trained_from_scratch"] is False,
          f"Unexpected CNN training: {directory}")
    check(model["preprocessing_mode"] == "common"
          and model["preprocessing_preset"] == "MobileNet_V2_Weights.IMAGENET1K_V2",
          f"Common preprocessing was not used: {directory}")
    check((model["weights"] is None) == (name == "resnet18_random"), f"Pretraining flag mismatch: {directory}")
    check(metadata["classifier"]["c_candidates"] == spec["c_values"], f"C grid mismatch: {directory}")
    identity_hash, excluded_test_paths = validate_inputs(directory, metadata, expected, study)
    _, sweep = read_csv(directory / "validation_sweep.csv")
    check([float(row["C"]) for row in sweep] == spec["c_values"], f"Validation sweep grid mismatch: {directory}")
    selected = min(sweep, key=lambda row: (-float(row["macro_f1"]), -float(row["accuracy"]), float(row["C"])))
    expect_close(metrics["selected_c"], selected["C"], f"{directory}/selected_C")
    validation, _, validation_correct = audit_predictions(directory, "validation", expected, classes, metrics["validation"])
    for key in ("accuracy", "macro_f1", "top3_accuracy"):
        expect_close(selected[key], validation[key], f"{directory}/selected_validation/{key}")
    if study == "ten_breed":
        evaluation, evaluation_rows, evaluation_correct = audit_predictions(
            directory, "test", expected, classes, metrics["test"],
        )
        filtered_expected = [row for row in expected if row["path"] not in excluded_test_paths]
        filtered_evaluation, filtered_rows, filtered_correct = audit_predictions(
            directory, "test_without_fit_duplicates", filtered_expected, classes,
            metrics["test_without_fit_duplicates"],
        )
        validate_secondary_predictions(filtered_rows, evaluation_rows, directory)
        secondary = (filtered_evaluation, filtered_rows, filtered_correct, sorted(excluded_test_paths))
    else:
        check(metrics["test"] is None, f"Unexpected test metrics: {directory}")
        evaluation = validation
        _, evaluation_rows = read_csv(directory / "validation_predictions.csv")
        evaluation_correct = validation_correct
        secondary = None
    summary = {
        "study": study, "model": name, "seed": seed, "variant": variant,
        "selected_c": metrics["selected_c"], "feature_dimension": model["feature_dimension"],
        "validation_n": validation["n_samples"], "validation_accuracy": validation["accuracy"],
        "validation_macro_f1": validation["macro_f1"], "validation_top3_accuracy": validation["top3_accuracy"],
        "evaluation_split": spec["evaluation"], "evaluation_n": evaluation["n_samples"],
        "evaluation_accuracy": evaluation["accuracy"], "evaluation_macro_f1": evaluation["macro_f1"],
        "evaluation_top3_accuracy": evaluation["top3_accuracy"],
        "test_fit_duplicate_count": len(excluded_test_paths),
        "test_without_fit_duplicates_n": secondary[0]["n_samples"] if secondary else None,
        "test_without_fit_duplicates_accuracy": secondary[0]["accuracy"] if secondary else None,
        "test_without_fit_duplicates_macro_f1": secondary[0]["macro_f1"] if secondary else None,
        "test_without_fit_duplicates_top3_accuracy": secondary[0]["top3_accuracy"] if secondary else None,
        "feature_extraction_seconds": metadata["timings_seconds"]["feature_extraction"],
        "total_seconds": metadata["timings_seconds"]["total"],
        "device": metadata["device"], "threads": metadata["torch_threads"],
        "warning_count": len(metadata["warnings"]),
        "input_identity_sha256": identity_hash,
    }
    return summary, evaluation_rows, evaluation_correct, metadata, secondary


def paired_comparison(study, candidate, reference, filtered=False):
    summary, rows, correct, _, secondary = candidate
    reference_summary, reference_rows, reference_correct, _, reference_secondary = reference
    evaluation_split = summary["evaluation_split"]
    candidate_accuracy = summary["evaluation_accuracy"]
    reference_accuracy = reference_summary["evaluation_accuracy"]
    if filtered:
        check(secondary is not None and reference_secondary is not None, "Missing secondary test evidence")
        secondary_metrics, rows, correct, excluded_paths = secondary
        reference_metrics, reference_rows, reference_correct, reference_excluded = reference_secondary
        check(excluded_paths == reference_excluded, f"Different duplicate exclusions: {study}")
        evaluation_split = "test_without_fit_duplicates"
        candidate_accuracy = secondary_metrics["accuracy"]
        reference_accuracy = reference_metrics["accuracy"]
    check([(row["path"], row["actual"]) for row in rows]
          == [(row["path"], row["actual"]) for row in reference_rows], f"Paired sample mismatch: {study}")
    candidate_only = int(np.sum(correct & ~reference_correct))
    reference_only = int(np.sum(~correct & reference_correct))
    discordant = candidate_only + reference_only
    p_value = float(binomtest(candidate_only, discordant, p=0.5, alternative="two-sided").pvalue) if discordant else 1.0
    differences = correct.astype(np.int8) - reference_correct.astype(np.int8)
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    bootstrap = np.empty(BOOTSTRAP_DRAWS)
    for start in range(0, BOOTSTRAP_DRAWS, 1000):
        count = min(1000, BOOTSTRAP_DRAWS - start)
        indices = generator.integers(0, len(differences), size=(count, len(differences)))
        bootstrap[start:start + count] = differences[indices].mean(axis=1)
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    return {
        "study": study, "evaluation_split": evaluation_split,
        "candidate": summary["variant"], "reference": reference_summary["variant"],
        "n_samples": len(rows), "candidate_accuracy": candidate_accuracy,
        "reference_accuracy": reference_accuracy,
        "accuracy_difference": float(differences.mean()),
        "bootstrap_95ci_low": float(low), "bootstrap_95ci_high": float(high),
        "candidate_only_correct": candidate_only, "reference_only_correct": reference_only,
        "both_correct": int(np.sum(correct & reference_correct)),
        "both_wrong": int(np.sum(~correct & ~reference_correct)),
        "mcnemar_exact_two_sided_p": p_value,
        "bootstrap_draws": BOOTSTRAP_DRAWS, "bootstrap_seed": BOOTSTRAP_SEED,
        "interpretation": "exploratory; unadjusted multiple comparisons; paired bootstrap conditional on fixed samples/models; four_retrievers uses selection validation; ten_breed original test contains a known fit/test duplicate, reported separately after exclusion",
    }


def random_summary(study, validated):
    records = [record[0] for record in validated if record[0]["model"] == "resnet18_random"]
    check(sorted(record["seed"] for record in records) == [100, 101, 102], f"Missing random initialization seeds: {study}")
    row = {"study": study, "model": "resnet18_random", "seeds": "100;101;102", "n_seeds": 3,
           "evaluation_split": STUDIES[study]["evaluation"]}
    for metric in ("accuracy", "macro_f1", "top3_accuracy"):
        values = np.array([record[f"evaluation_{metric}"] for record in records])
        row[f"{metric}_mean"] = float(values.mean())
        row[f"{metric}_sample_sd"] = float(values.std(ddof=1))
        if study == "ten_breed":
            filtered = np.array([record[f"test_without_fit_duplicates_{metric}"] for record in records])
            row[f"test_without_fit_duplicates_{metric}_mean"] = float(filtered.mean())
            row[f"test_without_fit_duplicates_{metric}_sample_sd"] = float(filtered.std(ddof=1))
        else:
            row[f"test_without_fit_duplicates_{metric}_mean"] = None
            row[f"test_without_fit_duplicates_{metric}_sample_sd"] = None
    row["interpretation"] = "mean +/- sample SD across frozen random initializations; not a confidence interval or split-to-split uncertainty; CNN never trained"
    return row


def save_plot(output, summary, random_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    studies = list(dict.fromkeys(row["study"] for row in summary))
    figure, axes = plt.subplots(1, len(studies), figsize=(7 * len(studies), 5), squeeze=False)
    for axis, study in zip(axes[0], studies):
        metric_key = "test_without_fit_duplicates_accuracy" if study == "ten_breed" else "evaluation_accuracy"
        values = [next(row[metric_key] for row in summary if row["study"] == study and row["model"] == name)
                  for name in ("mobilenet_v2", "resnet18", "efficientnet_b0")]
        random = next(row for row in random_rows if row["study"] == study)
        random_prefix = "test_without_fit_duplicates_" if study == "ten_breed" else ""
        values.append(random[f"{random_prefix}accuracy_mean"])
        errors = [0, 0, 0, random[f"{random_prefix}accuracy_sample_sd"]]
        axis.bar(range(4), np.array(values) * 100, yerr=np.array(errors) * 100, capsize=4,
                 color=["#4883a3", "#e49b3f", "#5c9c78", "#999999"])
        axis.set_xticks(range(4), ["MobileNetV2", "ResNet18", "EfficientNet-B0", "Random frozen\nResNet18"])
        axis.set_ylabel("Accuracy (%)")
        axis.set_ylim(0, 105)
        count = next(row["test_without_fit_duplicates_n"] for row in summary if row["study"] == study) if study == "ten_breed" else 64
        title = f"Ten breeds: test excluding fit duplicates, n={count}" if study == "ten_breed" else "Four retrievers: validation, n=64"
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
        for position, value in enumerate(values):
            axis.text(position, value * 100 + errors[position] * 100 + 1.0, f"{value * 100:.1f}", ha="center")
    figure.text(0.5, 0.01, "Random control: mean and sample SD across seeds 100/101/102; bars are not confidence intervals.", ha="center")
    figure.tight_layout(rect=[0, 0.05, 1, 1])
    figure.savefig(output / "backbone_accuracy.png", dpi=180)
    figure.savefig(output / "backbone_accuracy.pdf")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=REPO / "results/backbone_ablation")
    parser.add_argument("--output-dir", type=Path, help="Defaults to results root")
    parser.add_argument("--studies", nargs="+", choices=STUDIES, default=list(STUDIES))
    parser.add_argument("--overwrite", action="store_true", help="Replace summary artifacts only, never individual run evidence")
    parser.add_argument("--plot", action="store_true", help="Also save a PNG/PDF accuracy figure; requires matplotlib")
    args = parser.parse_args()
    check(len(args.studies) == len(set(args.studies)), "Duplicate requested studies")
    output = args.output_dir or args.results_root
    names = ["summary.csv", "paired_comparisons.csv", "random_seed_summary.csv", "validation_audit.json"]
    if args.plot:
        import matplotlib  # Fail before writing summaries if plotting is unavailable.
        names += ["backbone_accuracy.png", "backbone_accuracy.pdf"]
    if not args.overwrite:
        check(not any((output / name).exists() for name in names), "Summary outputs already exist; use --overwrite to replace summary artifacts")
    summary, paired, random_rows, audit = [], [], [], {}
    for study in args.studies:
        expected, classes = expected_rows(study)
        validated = [validate_variant(args.results_root, study, name, seed, expected, classes)
                     for name, seed in VARIANTS]
        check(len({record[0]["input_identity_sha256"] for record in validated}) == 1,
              f"Variants used different image bytes: {study}")
        check(len({record[3]["model"]["preprocessing"] for record in validated}) == 1,
              f"Variants used different transforms: {study}")
        summary.extend(record[0] for record in validated)
        reference = validated[0]
        paired.extend(paired_comparison(study, candidate, reference) for candidate in validated[1:3])
        if study == "ten_breed":
            paired.extend(paired_comparison(study, candidate, reference, filtered=True) for candidate in validated[1:3])
        random_rows.append(random_summary(study, validated))
        audit[study] = {
            "expected_variants": [f"{name}-seed{seed}" for name, seed in VARIANTS],
            "verified_variants": len(validated), "manifest_sha256": STUDIES[study]["sha256"],
            "evaluation_split": STUDIES[study]["evaluation"],
            "input_identity_sha256": reference[0]["input_identity_sha256"],
            "test_paths_excluded_as_fit_duplicates": reference[4][3] if reference[4] else [],
            "checks": ["complete status", "pinned manifest", "input identities and declared hashes",
                       "no four-retriever test inputs or outputs", "fixed common preprocessing",
                       "validation C selection", "exact prediction identities/order/labels",
                       "score-derived prediction and top3", "recomputed accuracy/macro-F1/top3",
                       "recomputed confusion matrices", "paired sample identity"],
        }
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "paired_comparisons.csv", paired)
    write_csv(output / "random_seed_summary.csv", random_rows)
    report = {
        "status": "passed", "studies": audit,
        "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED,
                      "method": "paired sample bootstrap, percentile 95% interval, conditional on fixed fitted models"},
        "statistical_caveats": ["All paired comparisons are exploratory and unadjusted for multiplicity; original and duplicate-filtered test comparisons are dependent.",
                                "The original ten-breed test contains image bytes also present in train/validation; secondary test metrics exclude all such test identities without retraining or model selection.",
                                "Four-retriever scores and comparisons use model-selection validation data.",
                                "Random-seed mean +/- sample SD is not a confidence interval.",
                                "This audit checks committed input hash records without reading image bytes or feature caches."],
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (output / "validation_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.plot:
        save_plot(output, summary, random_rows)
    print(f"Validated {len(summary)} complete runs; wrote summaries to {output}")


if __name__ == "__main__":
    main()
