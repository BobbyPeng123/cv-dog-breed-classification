import csv
import hashlib
import io
import re
import sys
from collections import Counter
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps

root, data = map(Path, sys.argv[1:3])

mf = root / "iv_m_candidate_split_400.csv"
metrics = (root / "iv_m_baseline_metrics.txt").read_text(
    encoding="utf-8"
)

expected = re.search(
    r"Manifest SHA256: ([0-9a-f]{64})", metrics
)

if not expected:
    raise RuntimeError("Manifest hash absent")

if hashlib.sha256(mf.read_bytes()).hexdigest() != expected.group(1):
    raise RuntimeError("Manifest hash mismatch")

with mf.open(encoding="utf-8-sig", newline="") as f:
    manifest = list(csv.DictReader(f))

with (root / "iv_m_baseline_predictions.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    predictions = list(csv.DictReader(f))

by_path = {r["source_path"]: r for r in manifest}
labels = sorted({r["breed"] for r in manifest})
names = ["Flat-coated", "Curly-coated", "Golden", "Labrador"]

if (len(manifest), len(by_path), len(predictions), len(labels)) != (
    400, 400, 80, 4
):
    raise RuntimeError("Unexpected data dimensions")

expected_counts = Counter({
    (split, breed): count
    for breed in labels
    for split, count in (
        ("train", 64), ("validation", 16), ("test", 20)
    )
})

if Counter(
    (r["split"], r["breed"]) for r in manifest
) != expected_counts:
    raise RuntimeError("Data partition mismatch")

test_paths = {
    r["source_path"] for r in manifest
    if r["split"] == "test"
}

if {r["source_path"] for r in predictions} != test_paths:
    raise RuntimeError("Prediction paths mismatch")

cm = [[0] * 4 for _ in range(4)]

for row in predictions:
    item = by_path[row["source_path"]]

    if (
        row["actual"] != item["breed"]
        or int(row["correct"]) != int(
            row["actual"] == row["predicted"]
        )
    ):
        raise RuntimeError("Prediction label mismatch")

    a = labels.index(row["actual"])
    b = labels.index(row["predicted"])
    cm[a][b] += 1

correct = sum(cm[i][i] for i in range(4))
macro = sum(
    2 * cm[i][i] / (
        sum(cm[i]) + sum(row[i] for row in cm)
    )
    for i in range(4)
) / 4

accuracy_record = re.search(
    r"Test accuracy: ([0-9.]+)", metrics
)
f1_record = re.search(
    r"Test macro-F1: ([0-9.]+)", metrics
)

if not accuracy_record or not f1_record:
    raise RuntimeError("Recorded scores absent")

if (
    abs(correct / 80 - float(accuracy_record.group(1))) > 1e-6
    or abs(macro - float(f1_record.group(1))) > 1e-6
):
    raise RuntimeError("Recorded scores mismatch")

quality = (root / "iv_m_baseline_quality.txt").read_text(
    encoding="utf-8"
)

if (
    "Images checked: 400" not in quality
    or "Cross-split dHash candidates: 0" not in quality
):
    raise RuntimeError("Quality check record mismatch")


def font(size):
    for path in (
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def save_png(image, path):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    result = buf.getvalue()

    if path.exists():
        with Image.open(path) as previous:
            actual = previous.convert("RGB")
            expected = image.convert("RGB")
            if (
                actual.size != expected.size
                or actual.tobytes() != expected.tobytes()
            ):
                raise RuntimeError(
                    "Existing image pixels differ: " + str(path)
                )
    else:
        path.write_bytes(result)


title = font(25)
body = font(19)
small = font(15)

figure = Image.new("RGB", (790, 500), "white")
draw = ImageDraw.Draw(figure)

draw.text(
    (22, 18), "HOG + Linear SVM: Test confusion matrix",
    font=title, fill="#222222"
)
draw.text(
    (22, 56),
    "Rows: actual breed; columns: predicted breed. "
    "n=80 (20 per breed).",
    font=small, fill="#444444"
)

for j, name in enumerate(names):
    draw.text(
        (184 + j * 110, 96), name,
        font=small, fill="#222222"
    )

for i, name in enumerate(names):
    draw.text(
        (20, 175 + i * 76), name,
        font=body, fill="#222222"
    )

    for j in range(4):
        value = cm[i][j]
        shade = max(100, 245 - 12 * value)
        x, y = 180 + j * 110, 150 + i * 76

        draw.rectangle(
            (x, y, x + 104, y + 69),
            fill=(shade, shade, shade),
            outline="#bbbbbb"
        )
        draw.text(
            (x + 44, y + 24), str(value),
            font=body, fill="#111111"
        )

draw.text(
    (22, 470),
    f"Test accuracy: {correct}/80 = {correct/80:.2%}; "
    f"macro-F1 = {macro:.4f}",
    font=body, fill="#222222"
)

save_png(figure, root / "iv_m_confusion_matrix.png")

examples = []

for breed in labels:
    matching = [
        r for r in predictions if r["actual"] == breed
    ]
    positives = [
        r for r in matching if r["correct"] == "1"
    ]
    mistakes = [
        r for r in matching if r["correct"] == "0"
    ]

    if not positives or len(mistakes) < 2:
        raise RuntimeError("Insufficient examples")

    examples.extend(
        [positives[0], mistakes[0], mistakes[1]]
    )

sheet = Image.new("RGB", (972, 1150), "white")
draw = ImageDraw.Draw(sheet)

draw.text(
    (20, 14),
    "Qualitative examples from the held-out test set",
    font=title, fill="#222222"
)
draw.text(
    (20, 50),
    "First correct and first two errors per class "
    "in prediction-file order.",
    font=small, fill="#555555"
)

for number, row in enumerate(examples):
    r, c = divmod(number, 3)
    x, y = 20 + c * 318, 89 + r * 250
    file = data / row["source_path"]
    recorded_hash = by_path[row["source_path"]]["sha256"]

    if not file.is_file():
        raise RuntimeError("Missing image: " + str(file))

    if hashlib.sha256(file.read_bytes()).hexdigest() != recorded_hash:
        raise RuntimeError("Image checksum mismatch")

    with Image.open(file) as image:
        picture = ImageOps.contain(
            ImageOps.exif_transpose(image).convert("RGB"),
            (292, 179),
            Image.Resampling.LANCZOS
        )

    draw.rectangle(
        (x, y, x + 301, y + 242),
        outline="#cccccc", width=2
    )
    sheet.paste(
        picture,
        (x + (301 - picture.width) // 2,
         y + 4 + (178 - picture.height) // 2)
    )
    draw.text(
        (x + 8, y + 185),
        "True: " + names[labels.index(row["actual"])],
        font=small, fill="#222222"
    )
    draw.text(
        (x + 8, y + 207),
        "Pred: " + names[labels.index(row["predicted"])],
        font=small, fill="#222222"
    )

draw.text(
    (20, 1117),
    "Selected illustrations only; "
    "they do not estimate performance.",
    font=small, fill="#444444"
)

save_png(sheet, root / "iv_m_qualitative_examples_fixed.png")

lines = [
    "EVIDENCE REVIEW",
    "Manifest SHA256: " + expected.group(1),
    "80 predictions checked against the dataset manifest",
    f"Correct predictions: {correct}/80",
    f"Test accuracy: {correct/80:.6f}",
    f"Test macro-F1: {macro:.6f}",
    "Confusion matrix class order: " + ", ".join(names),
]

lines.extend(" ".join(map(str, row)) for row in cm)
lines.extend([
    "Qualitative examples: 12, with verified image hashes",
    "Selection: first correct and first two errors per class",
    "No further training or test-based tuning performed",
    "Source: third-party mirror; Stanford split correspondence unconfirmed",
    "Previous dHash audit threshold: <=2",
    "",
    "EXAMPLE IMAGE PATHS",
])

lines.extend(
    row["actual"] + " | " + row["predicted"]
    + " | " + row["source_path"]
    for row in examples
)

review = root / "iv_m_evidence_review.txt"
content = "\n".join(lines) + "\n"

if review.exists():
    if review.read_text(encoding="utf-8") != content:
        raise RuntimeError("Existing evidence report differs")
else:
    review.write_text(content, encoding="utf-8")

print("EVIDENCE COMPLETE")
print(f"Accuracy: {correct}/80")
print(f"Macro-F1: {macro:.6f}")

for name in (
    "iv_m_confusion_matrix.png",
    "iv_m_qualitative_examples_fixed.png",
    "iv_m_evidence_review.txt",
):
    print("Verified:", root / name)