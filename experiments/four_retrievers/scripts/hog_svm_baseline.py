import csv
import hashlib
import io
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
import skimage
from PIL import Image, ImageOps
from skimage.feature import hog
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    classification_report
)

root, manifest, data = map(Path, sys.argv[1:4])

audit = root / "iv_m_baseline_quality.txt"
summary = root / "iv_m_baseline_metrics.txt"
tuning = root / "iv_m_baseline_validation.csv"
predictions = root / "iv_m_baseline_predictions.csv"

if any(p.exists() for p in (summary, tuning, predictions)):
    raise RuntimeError("Training files already exist.")

raw = manifest.read_bytes()
expected = "d3893d4be1664e40929a0eef5dfcfa149e87b9a8c3acf2b042356bdb50e4bdde"

if hashlib.sha256(raw).hexdigest() != expected:
    raise RuntimeError("Candidate manifest SHA256 differs")

rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
labels = sorted({r["breed"] for r in rows})
counts = Counter((r["breed"], r["split"]) for r in rows)

if len(rows) != 400 or len(labels) != 4:
    raise RuntimeError("Candidate sample count differs")

for breed in labels:
    for split, count in (
        ("train", 64), ("validation", 16), ("test", 20)
    ):
        if counts[breed, split] != count:
            raise RuntimeError("Partition count differs")

if (
    len({r["source_path"] for r in rows}) != 400
    or len({r["sha256"] for r in rows}) != 400
    or len({r["revision"] for r in rows}) != 1
):
    raise RuntimeError("Source identities differ")

features = []
hashes = []

for index, row in enumerate(rows, 1):
    relative = Path(row["source_path"])
    partition = row["partition"]

    if (
        relative.is_absolute()
        or ".." in relative.parts
        or len(relative.parts) < 3
        or relative.parts[0] != partition
        or relative.parts[1] != row["breed"]
        or partition != (
            "test" if row["split"] == "test" else "train"
        )
    ):
        raise RuntimeError("Image path or split differs")

    file = data / relative

    if not file.is_file():
        raise RuntimeError("Image missing: " + str(relative))

    if hashlib.sha256(file.read_bytes()).hexdigest() != row["sha256"]:
        raise RuntimeError("Image checksum differs: " + str(relative))

    with Image.open(file) as image:
        if image.format != "JPEG" or min(image.size) < 32:
            raise RuntimeError("Invalid image: " + str(relative))

        gray = ImageOps.exif_transpose(image).convert("L")
        small = np.asarray(
            gray.resize((9, 8), Image.Resampling.BILINEAR)
        )
        raster = np.asarray(
            gray.resize((96, 96), Image.Resampling.BILINEAR),
            dtype=np.float32
        ) / 255.0

    hashes.append(
        sum(
            int(value) << bit
            for bit, value in enumerate(
                (small[:, 1:] > small[:, :-1]).ravel()
            )
        )
    )

    features.append(
        hog(
            raster,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys"
        ).astype(np.float32)
    )

    if index % 100 == 0:
        print(f"Features: {index}/400", flush=True)

pairs = []

for i in range(400):
    for j in range(i + 1, 400):
        if rows[i]["split"] == rows[j]["split"]:
            continue

        distance = (hashes[i] ^ hashes[j]).bit_count()

        if distance <= 2:
            pairs.append((
                rows[i]["source_path"],
                rows[j]["source_path"],
                distance
            ))

quality = (
    "Images checked: 400\n"
    "Exact SHA256 duplicates: 0\n"
    f"Cross-split dHash candidates: {len(pairs)}\n"
)

for a, b, distance in pairs:
    quality += f"{a} | {b} | {distance}\n"

if audit.exists():
    if audit.read_text(encoding="utf-8") != quality:
        raise RuntimeError("Existing quality file differs")
else:
    audit.write_text(quality, encoding="utf-8")

if pairs:
    raise RuntimeError(
        "Possible overlapping images. Inspect quality file."
    )

X = np.asarray(features, dtype=np.float32)
y = np.asarray([labels.index(r["breed"]) for r in rows])
split = np.asarray([r["split"] for r in rows])

train = split == "train"
valid = split == "validation"
test = split == "test"

results = []

for c in (0.01, 0.1, 1.0, 10.0):
    model = LinearSVC(
        C=c, dual="auto", tol=1e-3,
        max_iter=5000, random_state=566
    )
    model.fit(X[train], y[train])
    guess = model.predict(X[valid])

    accuracy = accuracy_score(y[valid], guess)
    macro_f1 = f1_score(
        y[valid], guess, average="macro", zero_division=0
    )

    results.append((c, accuracy, macro_f1))
    print(f"Validation C={c}: macro-F1={macro_f1:.4f}")

chosen = sorted(
    results, key=lambda item: (-item[2], -item[1], item[0])
)[0][0]

model = LinearSVC(
    C=chosen, dual="auto", tol=1e-3,
    max_iter=5000, random_state=566
)
model.fit(X[train | valid], y[train | valid])

actual = y[test]
pred = model.predict(X[test])
scores = model.decision_function(X[test])
ranks = np.argsort(-scores, axis=1)

top3 = np.mean([
    a in order[:3] for a, order in zip(actual, ranks)
])

def save_csv(path, columns, entries):
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(entries)
    path.write_text(buffer.getvalue(), encoding="utf-8")

save_csv(
    tuning,
    ["C", "validation_accuracy", "validation_macro_f1"],
    results
)

test_rows = [r for r in rows if r["split"] == "test"]

save_csv(
    predictions,
    ["source_path", "actual", "predicted", "correct"],
    [
        (
            row["source_path"],
            row["breed"],
            labels[int(p)],
            int(a == p)
        )
        for row, a, p in zip(test_rows, actual, pred)
    ]
)

matrix = confusion_matrix(
    actual, pred, labels=range(4)
)

details = classification_report(
    actual, pred,
    labels=range(4),
    target_names=labels,
    zero_division=0
)

report = "\n".join([
    "Dataset: third-party Stanford Dogs mirror",
    "Stanford train/test lists: not independently confirmed",
    "Revision: " + rows[0]["revision"],
    "Manifest SHA256: " + expected,
    "Partitions: train 256, validation 64, test 80",
    "HOG: grayscale 96x96, 9 bins, 8x8 cells, 2x2 blocks",
    "HOG block normalization: L2-Hys",
    "Classifier: LinearSVC",
    "C candidates: 0.01, 0.1, 1, 10",
    "Selection: validation macro-F1, accuracy, lower C",
    f"Selected C: {chosen}",
    "Final fit: train plus validation, 320 images",
    f"Test accuracy: {accuracy_score(actual, pred):.6f}",
    f"Test macro-F1: {f1_score(actual, pred, average='macro', zero_division=0):.6f}",
    f"Test top-3 (four classes): {top3:.6f}",
    "Confusion matrix class order: " + " | ".join(labels),
    *[" ".join(map(str, line)) for line in matrix],
    details,
    f"Scikit-learn: {sklearn.__version__}",
    f"Scikit-image: {skimage.__version__}",
    f"NumPy: {np.__version__}"
]) + "\n"

summary.write_text(report, encoding="utf-8")

print("BASELINE COMPLETE")
print(report)