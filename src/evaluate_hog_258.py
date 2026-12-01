"""Rerun the original HOG pipeline on the shared duplicate-filtered test cohort.

The saved split is never rewritten. Training and validation retain their original
members; test images whose bytes appear in the final fit are excluded before
feature extraction and evaluation. Existing HOG results remain untouched.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import PIL
import sklearn
import skimage
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

import hog as original_hog
import train_hog_svm as original_training


REPO = Path(__file__).resolve().parents[1]
BASELINE = REPO / "results/backbone_ablation/ten_breed/mobilenet_v2-seed100"
SPLIT_SHA256 = original_training.EXPECTED_SPLIT_SHA256
C_VALUES = list(original_training.DEFAULT_C_VALUES)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def metrics(actual, predicted, top3=None):
    values = {
        "n_samples": len(actual),
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(f1_score(actual, predicted, average="macro", zero_division=0)),
    }
    if top3 is not None:
        values["top3_accuracy"] = float(np.mean(np.any(top3 == np.asarray(actual)[:, None], axis=1)))
    return values


def checked_inputs(image_root: Path):
    manifest_path = REPO / "data/splits.csv"
    if sha256(manifest_path) != SPLIT_SHA256:
        raise ValueError("The frozen study manifest changed")
    manifest = pd.read_csv(manifest_path)
    reference_hashes = pd.read_csv(BASELINE / "input_hashes.csv")
    if not manifest.equals(reference_hashes[["path", "breed", "split"]]):
        raise ValueError("Input identities differ from the backbone experiment")
    root = image_root.resolve()
    for row in reference_hashes.to_dict("records"):
        path = root / row["path"]
        if not path.resolve().is_relative_to(root):
            raise ValueError("Input escapes its image root")
        if sha256(path) != row["sha256"]:
            raise ValueError(f"Image bytes changed: {row['path']}")
    fit_hashes = set(reference_hashes.loc[reference_hashes["split"].isin(["train", "val"]), "sha256"])
    excluded = (reference_hashes["split"] == "test") & reference_hashes["sha256"].isin(fit_hashes)
    rows = reference_hashes.loc[~excluded].reset_index(drop=True)
    expected = pd.read_csv(BASELINE / "test_without_fit_duplicates_predictions.csv")
    selected_test = rows.loc[rows["split"] == "test", ["path", "breed"]].reset_index(drop=True)
    expected_test = expected[["path", "actual"]].rename(columns={"actual": "breed"})
    if not selected_test.equals(expected_test) or len(selected_test) != 258:
        raise ValueError("HOG test identities do not match the existing 258-image backbone cohort")
    counts = rows["split"].value_counts().to_dict()
    if counts != {"train": 1206, "val": 259, "test": 258} or int(excluded.sum()) != 1:
        raise ValueError(f"Unexpected study partition counts: {counts}")
    return rows, reference_hashes.loc[excluded].to_dict("records")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=REPO / "data/raw/backbone_ablation/ten_breed")
    parser.add_argument("--output", type=Path, default=REPO / "results/hog_svm_258")
    parser.add_argument("--cache", type=Path, default=REPO / "data/features/hog_258")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.output.exists() or args.cache.exists():
        raise FileExistsError("Refusing to overwrite an existing result directory or feature cache")
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    rows, excluded = checked_inputs(args.images)
    print(f"Verified {len(rows)} selected image identities; test cohort is exactly 258 images", flush=True)
    args.output.mkdir(parents=True)
    args.cache.mkdir(parents=True)
    write_json(args.output / "status.json", {"status": "running", "started_utc": started_utc})
    original_hog.IMG_ROOT = args.images.resolve()
    source_identity = {
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "runner_sha256": sha256(Path(__file__)),
        "hog_source_sha256": sha256(Path(original_hog.__file__)),
        "training_source_sha256": sha256(Path(original_training.__file__)),
    }
    try:
        with warnings.catch_warnings(record=True) as captured, threadpool_limits(limits=args.threads):
            warnings.simplefilter("always")
            extraction_start = time.perf_counter()
            descriptors = []
            with ThreadPoolExecutor(max_workers=args.threads) as pool:
                for index, feature in enumerate(pool.map(original_hog.calculate_hog, rows["path"]), 1):
                    descriptors.append(feature)
                    if index % 200 == 0 or index == len(rows):
                        print(f"HOG features: {index}/{len(rows)}", flush=True)
            features = np.asarray(descriptors)
            if features.shape != (1723, 1764) or not np.isfinite(features).all():
                raise ValueError(f"Unexpected HOG features: {features.shape}")
            extraction_seconds = time.perf_counter() - extraction_start
            feature_path = args.cache / "features.npy"
            np.save(feature_path, features, allow_pickle=False)
            rows.to_csv(args.cache / "identities.csv", index=False)
            rows.to_csv(args.output / "input_hashes.csv", index=False)
            labels = rows["breed"].to_numpy(dtype=str)
            train = rows["split"].to_numpy() == "train"
            val = rows["split"].to_numpy() == "val"
            test = rows["split"].to_numpy() == "test"
            validation = []
            for c in C_VALUES:
                classifier = original_training.fit_model(features[train], labels[train], c, 100)
                score = {"C": c, **metrics(labels[val], classifier.predict(features[val]))}
                validation.append(score)
                print(f"C={c:g}: validation accuracy={score['accuracy']:.6f}, macro-F1={score['macro_f1']:.6f}", flush=True)
            chosen = min(validation, key=lambda x: (-x["macro_f1"], -x["accuracy"], x["C"]))
            model = original_training.fit_model(features[train | val], labels[train | val], chosen["C"], 100)
            scores = model.decision_function(features[test])
            predictions = model.predict(features[test])
            classes = model.classes_.tolist()
            ranks = np.argsort(-scores, axis=1, kind="stable")
            top3 = np.asarray(classes)[ranks[:, :3]]
            if not np.array_equal(predictions, top3[:, 0]):
                raise ValueError("Predictions disagree with score ranking")
            result = metrics(labels[test], predictions, top3)
            frame = rows.loc[test, ["path", "breed"]].rename(columns={"breed": "actual"}).reset_index(drop=True)
            frame["predicted"] = predictions
            frame["correct"] = frame["actual"] == frame["predicted"]
            for rank in range(3):
                frame[f"top{rank + 1}"] = top3[:, rank]
            frame["top3_correct"] = np.any(top3 == labels[test, None], axis=1)
            for index, label in enumerate(classes):
                frame[f"score:{label}"] = scores[:, index]
            frame.to_csv(args.output / "test_predictions.csv", index=False)
            matrix = confusion_matrix(labels[test], predictions, labels=classes)
            pd.DataFrame(matrix, index=classes, columns=classes).to_csv(args.output / "confusion_matrix.csv")
            pd.DataFrame(validation).to_csv(args.output / "validation.csv", index=False)
            joblib.dump(model, args.cache / "model.joblib")
            historical = pd.read_csv(REPO / "results/hog_svm/test_predictions.csv")
            historical = historical.set_index("path").loc[frame["path"]].reset_index()
            if not np.array_equal(historical["actual"], frame["actual"]):
                raise ValueError("Historical HOG labels disagree with the fixed cohort")
            historical_comparison = {
                "n_samples": len(historical),
                "prediction_disagreements": int(np.sum(historical["predicted"] != frame["predicted"])),
                "filtered_historical_metrics": metrics(historical["actual"], historical["predicted"]),
                "historical_top3_available": False,
            }
        warning_records = [{"category": warning.category.__name__, "message": str(warning.message)} for warning in captured]
        report = {
            "method": "HOG + LinearSVC",
            "split_sha256": SPLIT_SHA256,
            "seed": 100,
            "counts": {"train": int(train.sum()), "val": int(val.sum()), "test": int(test.sum())},
            "c_candidates": C_VALUES,
            "selection": "highest validation macro-F1, then accuracy, then lower C",
            "selected_c": chosen["C"],
            "final_fit": "train + validation",
            "test": result,
            "class_order": classes,
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                         "scikit_learn": sklearn.__version__, "scikit_image": skimage.__version__, "pillow": PIL.__version__},
        }
        metadata = {
            "status": "completed", "started_utc": started_utc, "completed_utc": datetime.now(timezone.utc).isoformat(),
            "manifest_path": "data/splits.csv", "manifest_sha256": SPLIT_SHA256,
            "reference_input_hashes_sha256": sha256(BASELINE / "input_hashes.csv"),
            "reference_test_predictions_sha256": sha256(BASELINE / "test_without_fit_duplicates_predictions.csv"),
            "input_hashes_sha256": sha256(args.output / "input_hashes.csv"),
            "original_manifest_count": 1724, "feature_input_count": len(rows),
            "excluded_test_images": excluded,
            "test_identity_matches_backbone_comparison": True,
            "historical_hog_comparison": historical_comparison,
            "preprocessing": "Original src/hog.py: skimage.imread; resize to128x128; convert RGB channels to grayscale after resize; HOG9 orientations,16x16 pixels/cell,2x2 cells/block, default L2-Hys; no scaler or added EXIF processing",
            "feature_dimension": 1764,
            "features_sha256": sha256(feature_path),
            "feature_cache": str(args.cache.relative_to(REPO)) if args.cache.is_relative_to(REPO) else str(args.cache),
            "code": source_identity,
            "threads": args.threads, "device": "cpu",
            "timings_seconds": {"feature_extraction": extraction_seconds, "total": time.perf_counter() - started},
            "warnings": warning_records,
            "limitations": [
                "Inputs were recovered from pinned mirrors; historical image byte identity is not proven without archived original hashes.",
                "This rerun retains the original training and validation partitions and excludes the test hash observed in final-fit images.",
                "The identical evaluation cohort does not rule out near duplicates or ImageNet pretraining overlap in the pretrained comparisons.",
                "Top-3 is freshly calculated from saved rerun scores; historical top-3 rankings were unavailable.",
            ],
        }
        write_json(args.output / "metrics.json", report)
        write_json(args.output / "metadata.json", metadata)
        write_json(args.output / "status.json", {"status": "completed", "completed_utc": metadata["completed_utc"]})
        print(json.dumps(report, indent=2), flush=True)
        print(json.dumps(historical_comparison, indent=2), flush=True)
    except BaseException as error:
        write_json(args.output / "status.json", {"status": "failed", "error_type": type(error).__name__, "error": str(error)})
        raise


if __name__ == "__main__":
    main()
