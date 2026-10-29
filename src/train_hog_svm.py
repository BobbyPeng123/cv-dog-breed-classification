"""Train and evaluate a linear SVM from the frozen ten-breed HOG cache."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.svm import LinearSVC


REPO = Path(__file__).resolve().parents[1]
EXPECTED_SPLIT_SHA256 = "3caa3a3bd1a2ef7463d2ae45e5401d1be1f30510b2060c9ed98fb18eeadbfd8a"
SPLITS = ("train", "val", "test")
DEFAULT_C_VALUES = (0.001, 0.01, 0.1, 1.0, 10.0)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_inputs(split_path: Path, feature_dir: Path):
    actual_hash = sha256(split_path)
    if actual_hash != EXPECTED_SPLIT_SHA256:
        raise ValueError(
            "Refusing to train: data/splits.csv is not the frozen ten-breed split "
            f"(expected {EXPECTED_SPLIT_SHA256}, got {actual_hash})."
        )

    manifest = pd.read_csv(split_path)
    if list(manifest.columns) != ["path", "breed", "split"]:
        raise ValueError("Split manifest columns must be: path, breed, split")
    if manifest["path"].duplicated().any():
        raise ValueError("Split manifest contains duplicate image paths")
    if set(manifest["split"]) != set(SPLITS):
        raise ValueError("Split manifest must contain train, val, and test")

    loaded = {}
    for split in SPLITS:
        rows = manifest.loc[manifest["split"] == split].reset_index(drop=True)
        features = np.load(feature_dir / f"{split}_hog.npy", allow_pickle=False)
        label_path = feature_dir / f"{split}_breeds.npy"
        try:
            labels = np.load(label_path, allow_pickle=False)
        except ValueError as error:
            # HOG caches produced before labels were saved as Unicode used an
            # object array. These files are generated locally by src/hog.py;
            # retain compatibility without requiring feature recomputation.
            if "Object arrays cannot be loaded" not in str(error):
                raise
            labels = np.load(label_path, allow_pickle=True)
        if features.ndim != 2:
            raise ValueError(f"{split}_hog.npy must be a two-dimensional array")
        if len(rows) != len(features) or len(rows) != len(labels):
            raise ValueError(
                f"{split} cache length does not match the frozen split: "
                f"manifest={len(rows)}, features={len(features)}, labels={len(labels)}"
            )
        if not np.array_equal(labels.astype(str), rows["breed"].to_numpy(dtype=str)):
            raise ValueError(f"{split} cached labels do not match split manifest order")
        if not np.isfinite(features).all():
            raise ValueError(f"{split} features contain NaN or infinity")
        loaded[split] = (rows, features, labels.astype(str))
    return manifest, loaded, actual_hash


def fit_model(x, y, c, seed):
    model = LinearSVC(C=c, dual="auto", max_iter=10000, random_state=seed)
    model.fit(x, y)
    return model


def metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=Path, default=REPO / "data" / "splits.csv")
    parser.add_argument("--features", type=Path, default=REPO / "data" / "features")
    parser.add_argument("--output", type=Path, default=REPO / "results" / "hog_svm")
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--c-values", nargs="+", type=float, default=DEFAULT_C_VALUES)
    args = parser.parse_args()

    _, data, split_hash = load_inputs(args.split, args.features)
    train_rows, x_train, y_train = data["train"]
    val_rows, x_val, y_val = data["val"]
    test_rows, x_test, y_test = data["test"]

    validation = []
    for c in args.c_values:
        model = fit_model(x_train, y_train, c, args.seed)
        result = {"C": c, **metrics(y_val, model.predict(x_val))}
        validation.append(result)
        print(f"C={c:g}: val macro-F1={result['macro_f1']:.4f}, accuracy={result['accuracy']:.4f}")

    chosen = sorted(validation, key=lambda row: (-row["macro_f1"], -row["accuracy"], row["C"]))[0]
    final_model = fit_model(
        np.concatenate([x_train, x_val]),
        np.concatenate([y_train, y_val]),
        chosen["C"],
        args.seed,
    )
    predicted = final_model.predict(x_test)
    scores = final_model.decision_function(x_test)
    class_to_index = {label: index for index, label in enumerate(final_model.classes_)}
    top3 = float(np.mean([
        class_to_index[actual] in order[:3]
        for actual, order in zip(y_test, np.argsort(-scores, axis=1))
    ]))
    test_metrics = {**metrics(y_test, predicted), "top3_accuracy": top3}

    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(validation).to_csv(args.output / "validation.csv", index=False)
    prediction_rows = test_rows[["path", "breed"]].rename(columns={"breed": "actual"})
    prediction_rows["predicted"] = predicted
    prediction_rows["correct"] = prediction_rows["actual"] == prediction_rows["predicted"]
    prediction_rows.to_csv(args.output / "test_predictions.csv", index=False, quoting=csv.QUOTE_MINIMAL)

    classes = final_model.classes_.tolist()
    matrix = confusion_matrix(y_test, predicted, labels=classes)
    pd.DataFrame(matrix, index=classes, columns=classes).to_csv(args.output / "confusion_matrix.csv")
    report = {
        "method": "HOG + LinearSVC",
        "split_sha256": split_hash,
        "seed": args.seed,
        "counts": {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows)},
        "c_candidates": args.c_values,
        "selection": "highest validation macro-F1, then accuracy, then lower C",
        "selected_c": chosen["C"],
        "final_fit": "train + validation",
        "test": test_metrics,
        "class_order": classes,
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
    }
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    joblib.dump(final_model, args.output / "model.joblib")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
