import csv
import hashlib
import io
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from skimage.feature import hog
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC

root, data = map(Path, sys.argv[1:3])

EXPECTED = (
    "d3893d4be1664e40929a0eef5dfcfa149e87"
    "b9a8c3acf2b042356bdb50e4bdde"
)

raw = (root / "iv_m_candidate_split_400.csv").read_bytes()

if hashlib.sha256(raw).hexdigest() != EXPECTED:
    raise RuntimeError("Manifest checksum differs")

rows = list(csv.DictReader(
    io.StringIO(raw.decode("utf-8-sig"))
))
labels = sorted({r["breed"] for r in rows})

if len(rows) != 400 or len(labels) != 4:
    raise RuntimeError("Unexpected dataset dimensions")

if (
    len({r["source_path"] for r in rows}) != 400
    or len({r["sha256"] for r in rows}) != 400
):
    raise RuntimeError("Duplicate source or image bytes")

for breed in labels:
    for split, target in (
        ("train", 64),
        ("validation", 16),
        ("test", 20),
    ):
        count = sum(
            r["breed"] == breed and r["split"] == split
            for r in rows
        )
        if count != target:
            raise RuntimeError("Unexpected split size")

sample = [
    r for r in rows
    if r["split"] in ("train", "validation")
]

if (
    len(sample) != 320
    or any(r["partition"] != "train" for r in sample)
):
    raise RuntimeError("Invalid train/validation partition")

H, V, y, train_mask, paths = [], [], [], [], []
hog_seconds = 0.0
color_seconds = 0.0

for index, row in enumerate(sample, 1):
    relative = Path(row["source_path"])

    if (
        relative.is_absolute()
        or ".." in relative.parts
        or len(relative.parts) < 3
        or relative.parts[0] != "train"
        or relative.parts[1] != row["breed"]
    ):
        raise RuntimeError("Invalid image path")

    path = data / relative

    if not path.is_file():
        raise RuntimeError("Missing image: " + str(relative))

    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise RuntimeError("Image checksum mismatch")

    with Image.open(path) as opened:
        if opened.format != "JPEG" or min(opened.size) < 32:
            raise RuntimeError("Invalid image")

        image = ImageOps.exif_transpose(opened).convert("RGB")

        gray = np.asarray(
            image.convert("L").resize(
                (96, 96), Image.Resampling.BILINEAR
            ),
            dtype=np.float32
        ) / 255.0

        hsv = np.asarray(
            image.convert("HSV").resize(
                (96, 96), Image.Resampling.BILINEAR
            ),
            dtype=np.uint8
        )

    start = time.perf_counter()

    H.append(hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    ).astype(np.float32))

    hog_seconds += time.perf_counter() - start

    start = time.perf_counter()

    histogram = np.concatenate([
        np.histogram(
            hsv[:, :, channel],
            bins=12,
            range=(0, 256)
        )[0]
        for channel in range(3)
    ]).astype(np.float32)

    V.append(histogram / (96 * 96))
    color_seconds += time.perf_counter() - start

    y.append(labels.index(row["breed"]))
    train_mask.append(row["split"] == "train")
    paths.append(row["source_path"])

    if index % 80 == 0:
        print(f"Verified features: {index}/320", flush=True)

H = np.asarray(H)
V = np.asarray(V)
y = np.asarray(y)
train_mask = np.asarray(train_mask)
valid_mask = ~train_mask

methods = {
    "HOG": H,
    "HSV_histogram": normalize(V),
    "HOG_plus_HSV": np.column_stack([
        normalize(H),
        normalize(V)
    ])
}

c_values = (0.01, 0.1, 1.0, 10.0)
results = []
best = {}

for name, X in methods.items():
    candidates = []

    for c in c_values:
        model = LinearSVC(
            C=c,
            dual="auto",
            tol=1e-3,
            max_iter=5000,
            random_state=566
        )

        start = time.perf_counter()
        model.fit(X[train_mask], y[train_mask])
        fit_seconds = time.perf_counter() - start

        start = time.perf_counter()
        prediction = model.predict(X[valid_mask])
        predict_seconds = time.perf_counter() - start

        accuracy = accuracy_score(
            y[valid_mask], prediction
        )

        macro_f1 = f1_score(
            y[valid_mask],
            prediction,
            average="macro",
            zero_division=0
        )

        record = (
            name, c, accuracy, macro_f1,
            fit_seconds, predict_seconds
        )

        results.append(record)
        candidates.append((record, prediction))

    chosen = min(
        candidates,
        key=lambda item: (
            -item[0][3],
            -item[0][2],
            item[0][1]
        )
    )

    best[name] = chosen
    record = chosen[0]

    print(
        f"{name}: C={record[1]}, "
        f"macro-F1={record[3]:.4f}, "
        f"accuracy={record[2]:.4f}",
        flush=True
    )

with (root / "iv_m_baseline_validation.csv").open(
    encoding="utf-8-sig", newline=""
) as stream:
    previous = {
        float(r["C"]): float(r["validation_macro_f1"])
        for r in csv.DictReader(stream)
    }

for name, c, accuracy, macro_f1, _, _ in results:
    if name == "HOG":
        if (
            c not in previous
            or abs(macro_f1 - previous[c]) > 1e-6
        ):
            raise RuntimeError(
                "Original HOG validation result not reproduced"
            )

print("Original HOG validation results: PASS")

def csv_text(headers, entries):
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(entries)
    return buffer.getvalue()

validation_csv = csv_text(
    (
        "method", "C", "validation_accuracy",
        "validation_macro_f1",
        "fit_seconds", "predict_seconds"
    ),
    results
)

validation_indices = np.flatnonzero(valid_mask)

prediction_csv = csv_text(
    (
        "source_path", "actual",
        "HOG_pred", "HSV_histogram_pred",
        "HOG_plus_HSV_pred"
    ),
    [
        (
            paths[i],
            labels[y[i]],
            *(
                labels[int(best[method][1][k])]
                for method in methods
            )
        )
        for k, i in enumerate(validation_indices)
    ]
)

lines = [
    "VALIDATION-ONLY FEATURE ABLATION",
    "No test images loaded or evaluated.",
    "Motivation: grayscale HOG discards color information.",
    "Manifest SHA256: " + EXPECTED,
    "Train: 256; validation: 64; test untouched: 80",
    "HOG: grayscale 96x96, 9 orientations, 8x8 cell, 2x2 block",
    "Color: HSV, 12 histogram bins per channel",
    "Fusion: independently L2-normalized HOG and color features",
    "Classifier: LinearSVC",
    "C candidates: 0.01, 0.1, 1, 10",
    "Selection: macro-F1, then accuracy, then smaller C",
    "Class order: " + " | ".join(labels),
    f"HOG extraction, 320 images: {hog_seconds:.3f} seconds",
    f"Color extraction, 320 images: {color_seconds:.3f} seconds",
    "Timings: single-run approximate wall clock only",
]

for name in methods:
    record, prediction = best[name]

    lines.append(
        f"{name}: C={record[1]}, "
        f"validation accuracy={record[2]:.6f}, "
        f"validation macro-F1={record[3]:.6f}, "
        f"fit seconds={record[4]:.3f}"
    )

    matrix = confusion_matrix(
        y[valid_mask],
        prediction,
        labels=list(range(4))
    )

    for matrix_row in matrix:
        lines.append(
            "  " + " ".join(map(str, matrix_row))
        )

lines.extend([
    "Exploratory validation comparison after baseline test was viewed.",
    "No new unbiased test-set performance claim.",
    "End of report."
])

report = "\n".join(lines) + "\n"

outputs = {
    "iv_m_ablation_validation.csv": validation_csv,
    "iv_m_ablation_predictions.csv": prediction_csv,
    "iv_m_ablation_report.txt": report
}

for filename in outputs:
    target = root / filename
    if target.exists():
        raise RuntimeError(
            "Output already exists; no overwrite: " + str(target)
        )

for filename, content in outputs.items():
    target = root / filename
    target.write_text(content, encoding="utf-8")
    print("Saved:", target)

print("ABLATION COMPLETE")
print(report)