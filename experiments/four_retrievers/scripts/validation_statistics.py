import csv
import hashlib
import io
import math
import sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1])
expected_hash = (
    "d3893d4be1664e40929a0eef5dfcfa149e87"
    "b9a8c3acf2b042356bdb50e4bdde"
)
manifest_file = root / "iv_m_candidate_split_400.csv"

if hashlib.sha256(manifest_file.read_bytes()).hexdigest() != expected_hash:
    raise RuntimeError("Dataset manifest differs")


def load(name):
    with (root / name).open(
        "r", newline="", encoding="utf-8-sig"
    ) as stream:
        records = list(csv.DictReader(stream))

    if not records or "source_path" not in records[0]:
        raise RuntimeError("Unexpected CSV: " + name)

    keyed = {row["source_path"]: row for row in records}

    if len(keyed) != len(records):
        raise RuntimeError("Duplicate paths: " + name)

    return keyed


with manifest_file.open(
    "r", newline="", encoding="utf-8-sig"
) as stream:
    manifest = list(csv.DictReader(stream))

validation = {
    r["source_path"]: r
    for r in manifest if r["split"] == "validation"
}

if len(manifest) != 400 or len(validation) != 64:
    raise RuntimeError("Unexpected dataset size")

classes = sorted({r["breed"] for r in manifest})

if (
    len(classes) != 4
    or Counter(
        r["breed"] for r in validation.values()
    ) != dict.fromkeys(classes, 16)
):
    raise RuntimeError("Unexpected class balance")

if any(
    r["partition"] != "train"
    for r in validation.values()
):
    raise RuntimeError("Validation partition mismatch")

ablation = load("iv_m_ablation_predictions.csv")
embedding = load("iv_m_pretrained_predictions.csv")
original = load("iv_m_imagenet_native_head_validation.csv")

if any(
    set(source) != set(validation)
    for source in (ablation, embedding, original)
):
    raise RuntimeError(
        "Different validation images across experiments"
    )

methods = [
    "HOG",
    "HSV",
    "HOG+HSV",
    "MobileNetV2+SVM",
    "Original head"
]
correct = {name: {} for name in methods}

for path in sorted(validation):
    true = validation[path]["breed"]
    a = ablation[path]
    b = embedding[path]
    c = original[path]

    if any(
        row["actual"] != true for row in (a, b, c)
    ):
        raise RuntimeError("Actual label mismatch: " + path)

    if c["embedding_SVM"] != b["predicted"]:
        raise RuntimeError("Embedding predictions disagree")

    if int(c["head_correct"]) != int(
        c["pretrained_head_4class"] == true
    ):
        raise RuntimeError("Head correctness mismatch")

    if int(c["SVM_correct"]) != int(
        c["embedding_SVM"] == true
    ):
        raise RuntimeError("SVM correctness mismatch")

    predictions = {
        "HOG": a["HOG_pred"],
        "HSV": a["HSV_histogram_pred"],
        "HOG+HSV": a["HOG_plus_HSV_pred"],
        "MobileNetV2+SVM": b["predicted"],
        "Original head": c["pretrained_head_4class"]
    }

    for name, prediction in predictions.items():
        if prediction not in classes:
            raise RuntimeError("Invalid prediction: " + name)

        correct[name][path] = prediction == true

expected = {
    "HOG": 21,
    "HSV": 27,
    "HOG+HSV": 26,
    "MobileNetV2+SVM": 61,
    "Original head": 62
}

if {
    name: sum(correct[name].values())
    for name in methods
} != expected:
    raise RuntimeError("Earlier experiment scores differ")


def wilson(count, total=64):
    z = 1.95996398454
    p = count / total
    den = 1 + z * z / total
    mid = (p + z * z / (2 * total)) / den
    radius = z * math.sqrt(
        p * (1 - p) / total
        + z * z / (4 * total * total)
    ) / den
    return mid - radius, mid + radius


def mcnemar(left, right):
    left_only = sum(
        correct[left][i] and not correct[right][i]
        for i in validation
    )
    right_only = sum(
        correct[right][i] and not correct[left][i]
        for i in validation
    )

    n = left_only + right_only

    if n == 0:
        p = 1.0
    else:
        tail = sum(
            math.comb(n, k)
            for k in range(min(left_only, right_only) + 1)
        )
        p = min(1.0, 2.0 * tail / (2 ** n))

    return left_only, right_only, p


comparisons = [
    ("HOG", "HSV"),
    ("HSV", "HOG+HSV"),
    ("HOG", "MobileNetV2+SVM"),
    ("MobileNetV2+SVM", "Original head")
]

lines = [
    "PAIRED VALIDATION STATISTICAL AUDIT",
    "Dataset manifest SHA256: " + expected_hash,
    "64 matched validation images; 16 per breed",
    "No network access, training, or test evaluation",
    "",
    "Accuracy and descriptive Wilson 95% intervals:"
]

for name in methods:
    n = sum(correct[name].values())
    low, high = wilson(n)
    lines.append(
        f"  {name}: {n}/64 = {n/64:.4%}; "
        f"Wilson interval [{low:.4%}, {high:.4%}]"
    )

lines.extend([
    "",
    "Paired exact McNemar comparisons "
    "(uncorrected, exploratory):"
])

comparison_rows = []

for left, right in comparisons:
    l, r, p = mcnemar(left, right)

    lines.append(
        f"  {left} vs {right}: "
        f"left-only={l}; right-only={r}; "
        f"exact p={p:.9g}"
    )

    comparison_rows.append((
        left, right, l, r, f"{p:.12g}"
    ))

lines.extend([
    "",
    "Correct predictions per breed, out of 16:"
])

class_rows = []

for breed in classes:
    counts = [
        sum(
            correct[name][path]
            for path in validation
            if validation[path]["breed"] == breed
        )
        for name in methods
    ]

    lines.append(
        "  " + breed + ": "
        + ", ".join(
            f"{methods[i]}={counts[i]}"
            for i in range(len(methods))
        )
    )

    class_rows.append((breed, *counts))

lines.extend([
    "",
    "LIMITATIONS:",
    "Exploratory validation comparisons only.",
    "The same validation set was used for model selection.",
    "Tests are uncorrected for multiple comparisons.",
    "Wilson intervals assume independent examples.",
    "Pretraining overlap is not resolved by statistics.",
    ""
])


def csv_text(header, rows):
    buffer = io.StringIO(newline="")
    writer = csv.writer(
        buffer, lineterminator="\n"
    )
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue()


outputs = {
    root / "iv_m_validation_statistical_audit.txt":
        "\n".join(lines),

    root / "iv_m_validation_paired_tests.csv":
        csv_text(
            (
                "first_method", "second_method",
                "first_only_correct",
                "second_only_correct",
                "exact_mcnemar_p"
            ),
            comparison_rows
        ),

    root / "iv_m_validation_class_breakdown.csv":
        csv_text(
            ("breed", *methods), class_rows
        )
}

for path, content in outputs.items():
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise RuntimeError(
                "Existing output differs: " + str(path)
            )

for path, content in outputs.items():
    if not path.exists():
        path.write_text(content, encoding="utf-8")

print("\n".join(lines))

for path in outputs:
    print("Verified:", path)

print("OFFLINE STATISTICAL AUDIT COMPLETE")