import csv
import hashlib
import io
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

root = Path(sys.argv[1])
expected = (
    "d3893d4be1664e40929a0eef5dfcfa149e87"
    "b9a8c3acf2b042356bdb50e4bdde"
)

manifest = root / "iv_m_candidate_split_400.csv"
if hashlib.sha256(manifest.read_bytes()).hexdigest() != expected:
    raise RuntimeError("Dataset manifest changed")

def read(name):
    with (root / name).open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))

classes = read("iv_m_validation_class_breakdown.csv")
paired = read("iv_m_validation_paired_tests.csv")

methods = [
    "HOG", "HSV", "HOG+HSV",
    "MobileNetV2+SVM", "Original head"
]
short = [
    "HOG", "HSV color", "HOG + HSV",
    "MobileNetV2 + SVM", "ImageNet native head"
]

labels = [
    "n02099267-flat-coated_retriever",
    "n02099429-curly-coated_retriever",
    "n02099601-golden_retriever",
    "n02099712-Labrador_retriever"
]

if len(classes) != 4 or len(paired) != 4:
    raise RuntimeError("Missing statistical rows")

if [r["breed"] for r in classes] != labels:
    raise RuntimeError("Unexpected class order")

values = []
for row in classes:
    counts = [int(row[k]) for k in methods]
    if any(not 0 <= n <= 16 for n in counts):
        raise RuntimeError("Invalid class count")
    values.append(counts)

totals = [
    sum(row[i] for row in values)
    for i in range(5)
]

if totals != [21, 27, 26, 61, 62]:
    raise RuntimeError("Previous results do not match")

checks = {
    (r["first_method"], r["second_method"]): (
        int(r["first_only_correct"]),
        int(r["second_only_correct"])
    )
    for r in paired
}

for first, second, a, b in [
    ("HOG", "HSV", 11, 17),
    ("HOG", "MobileNetV2+SVM", 1, 41),
    ("MobileNetV2+SVM", "Original head", 0, 1)
]:
    if checks.get((first, second)) != (a, b):
        raise RuntimeError("Paired comparison mismatch")

def font(size):
    for name in (
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "DejaVuSans.ttf"
    ):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()

image = Image.new("RGB", (1220, 930), "#FFFFFF")
d = ImageDraw.Draw(image)

title = font(30)
heading = font(22)
body = font(19)
small = font(16)
tiny = font(14)

navy = "#18324D"
dark = "#2C3541"
muted = "#5D6C7B"

d.text(
    (40, 28), "Validation-only Method Comparison",
    font=title, fill=navy
)
d.text(
    (40, 72),
    "Same 64 validation images (16 per breed); "
    "exploratory results after model selection",
    font=small, fill=muted
)
d.text(
    (40, 114), "Overall correct predictions",
    font=heading, fill=navy
)

for i, (label, count) in enumerate(zip(short, totals)):
    y = 160 + i * 61
    d.text((42, y + 9), label, font=body, fill=dark)

    d.rounded_rectangle(
        (370, y, 1010, y + 37),
        radius=7, fill="#EFF3F6"
    )
    color = "#3277A8" if i < 3 else "#1C8B7D"
    d.rounded_rectangle(
        (370, y, 370 + round(640 * count / 64), y + 37),
        radius=7, fill=color
    )
    d.text(
        (1030, y + 8),
        f"{count}/64  ({100 * count / 64:.1f}%)",
        font=small, fill=dark
    )

d.line((38, 494, 1182, 494), fill="#D7E0E7", width=2)
d.text(
    (40, 512), "Per-breed correct predictions",
    font=heading, fill=navy
)
d.text(
    (40, 548),
    "Each cell shows correct images out of 16; "
    "darker cells indicate more correct predictions.",
    font=small, fill=muted
)

positions = [355, 511, 667, 823, 979]
headers = [
    "HOG", "HSV", "HOG + HSV",
    "MobileNetV2", "Native head"
]

for x, name in zip(positions, headers):
    d.text((x + 6, 594), name, font=small, fill=navy)

for i, (breed, counts) in enumerate(zip(
    ["Flat-coated", "Curly-coated", "Golden", "Labrador"],
    values
)):
    y = 625 + i * 55
    d.text((42, y + 11), breed, font=body, fill=dark)

    for j, count in enumerate(counts):
        x = positions[j]
        fill = (
            round(242 - count / 16 * 160),
            round(245 - count / 16 * 112),
            round(247 - count / 16 * 99)
        )

        d.rounded_rectangle(
            (x, y, x + 144, y + 44),
            radius=5, fill=fill
        )

        text = f"{count}/16"
        bounds = d.textbbox((0, 0), text, font=body)
        width = bounds[2] - bounds[0]
        d.text(
            (x + (144 - width) / 2, y + 9),
            text, font=body, fill="#132837"
        )

d.line((38, 864, 1182, 864), fill="#D7E0E7", width=2)
d.text(
    (40, 877),
    "Caution: all four target breeds are included "
    "in ImageNet-1K supervised pretraining.",
    font=tiny, fill="#6A4050"
)
d.text(
    (40, 900),
    "This is not an external generalization result; "
    "validation was used for model selection.",
    font=tiny, fill="#6A4050"
)

figure = root / "iv_m_validation_comparison_figure.png"
buffer = io.BytesIO()
image.save(buffer, format="PNG")
content = buffer.getvalue()

if figure.exists():
    with Image.open(figure) as previous:
        actual = previous.convert("RGB")
        if (
            actual.size != image.size
            or actual.tobytes() != image.tobytes()
        ):
            raise RuntimeError("Existing figure pixels differ")
else:
    figure.write_bytes(content)

discussion = """RESULTS DISCUSSION — VALIDATION-ONLY EXPLORATORY COMPARISON

On the same 64 validation images (16 per class), grayscale HOG correctly classified 21 images (32.81%), an HSV color histogram 27 (42.19%), and HOG+HSV fusion 26 (40.63%). Although HSV exceeded HOG by six correct predictions, the paired exact McNemar comparison was not significant (11 images correct only for HOG, 17 only for HSV; unadjusted p=0.345). The apparent improvement was concentrated in the golden retriever class (4/16 versus 14/16); it was not uniform across classes.

MobileNetV2 penultimate-layer embeddings with a linear SVM correctly classified 61/64 images (95.31%), whereas the original ImageNet-1K classifier restricted to the four corresponding breed logits classified 62/64 (96.88%). Crucially, all four target breeds are already supervised ImageNet-1K categories (indices 205–208). The high validation accuracies therefore cannot establish transfer to previously unseen classes or rule out image-level overlap. Retraining the SVM did not demonstrate an advantage over the original classifier.

The nominal paired test for HOG versus the pretrained embedding classifier yielded p < 0.001. Because model variants and regularization were selected or examined using this same validation partition, these tests are exploratory and subject to post-selection bias. Images may not be statistically independent, and pretraining data overlap remains unresolved. The baseline HOG test result (23/80 = 28.75%) belongs to a different evaluation stage and should not be directly compared with validation figures as if obtained on the same test set.

Figure: iv_m_validation_comparison_figure.png
Further action: provenance-audited external photographs and a fixed, independent evaluation protocol.
"""

textfile = root / "iv_m_validation_results_discussion.txt"

if textfile.exists():
    if textfile.read_text(encoding="utf-8") != discussion:
        raise RuntimeError("Existing discussion differs")
else:
    textfile.write_text(discussion, encoding="utf-8")

print("VALIDATION FIGURE AND REPORT TEXT VERIFIED")
print("Figure:", figure)
print("Discussion:", textfile)