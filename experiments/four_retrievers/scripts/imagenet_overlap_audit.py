import csv, hashlib, io, sys, urllib.request
from collections import Counter
from pathlib import Path
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
from sklearn.metrics import f1_score

root = Path(sys.argv[1])
data = root / "iv_m_runtime/stanford_dogs_mirror"
model = root / "iv_m_runtime/pretrained_models/mobilenetv2-12.onnx"
manifest = root / "iv_m_candidate_split_400.csv"
old = root / "iv_m_pretrained_predictions.csv"
audit = root / "iv_m_imagenet_overlap_audit.txt"
preds = root / "iv_m_imagenet_native_head_validation.csv"

expected_data = (
    "d3893d4be1664e40929a0eef5dfcfa149e87"
    "b9a8c3acf2b042356bdb50e4bdde"
)
expected_model = (
    "c0c3f76d93fa3fd6580652a45618618a220f"
    "ced18babf65774ed169de0432ad5"
)

if audit.exists() or preds.exists():
    raise RuntimeError("Audit results already exist")

if hashlib.sha256(manifest.read_bytes()).hexdigest() != expected_data:
    raise RuntimeError("Manifest changed")

if hashlib.sha256(model.read_bytes()).hexdigest() != expected_model:
    raise RuntimeError("Model changed")

with manifest.open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

with old.open(encoding="utf-8-sig", newline="") as f:
    older = list(csv.DictReader(f))

labels = sorted({r["breed"] for r in rows})
val = [r for r in rows if r["split"] == "validation"]
previous = {r["source_path"]: r for r in older}

if (
    len(rows) != 400 or len(labels) != 4
    or len(val) != 64 or len(previous) != 64
):
    raise RuntimeError("Unexpected data size")

if set(previous) != {r["source_path"] for r in val}:
    raise RuntimeError("Validation IDs differ")

if Counter(r["breed"] for r in val) != {
    x: 16 for x in labels
}:
    raise RuntimeError("Validation classes differ")

url = (
    "https://raw.githubusercontent.com/onnx/models/main/"
    "validated/vision/classification/synset.txt"
)

request = urllib.request.Request(
    url, headers={"User-Agent": "image-label-audit/1.0"}
)

with urllib.request.urlopen(request, timeout=20) as res:
    synset_bytes = res.read()

if hashlib.sha256(synset_bytes).hexdigest() != "acf75ef0abe89694b19056e0796401068b459c457baa30335f240c7692857355":
    raise RuntimeError("Synset hash mismatch")
synsets = synset_bytes.decode("utf-8-sig").splitlines()

if len(synsets) != 1000:
    raise RuntimeError("ImageNet label file has wrong length")

ids = [x.split("-", 1)[0] for x in labels]
indexes = []

for ident in ids:
    found = [
        i for i, line in enumerate(synsets)
        if line.split(" ", 1)[0] == ident
    ]
    if len(found) != 1:
        raise RuntimeError("Missing ImageNet class " + ident)
    indexes.append(found[0])

print(
    "Matched pretrained categories:",
    dict(zip(ids, indexes)),
    flush=True
)

opts = ort.SessionOptions()
opts.intra_op_num_threads = 4

session = ort.InferenceSession(
    str(model),
    sess_options=opts,
    providers=["CPUExecutionProvider"]
)

if (
    len(session.get_inputs()) != 1
    or len(session.get_outputs()) != 1
):
    raise RuntimeError("Unexpected model signature")

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

mean = np.array([.485, .456, .406], dtype=np.float32)
std = np.array([.229, .224, .225], dtype=np.float32)

def tensor(path):
    with Image.open(path) as im:
        if im.format != "JPEG" or min(im.size) < 32:
            raise RuntimeError("Invalid JPEG")

        im = ImageOps.exif_transpose(im).convert("RGB")
        factor = 256 / min(im.size)

        im = im.resize(
            (
                round(im.width * factor),
                round(im.height * factor)
            ),
            Image.Resampling.BILINEAR
        )

        x = (im.width - 224) // 2
        y = (im.height - 224) // 2

        ar = np.asarray(
            im.crop((x, y, x + 224, y + 224)),
            dtype=np.float32
        ) / 255.0

    return np.ascontiguousarray(
        ((ar - mean) / std).transpose(2, 0, 1)[None]
    )

result = []
truth = []
head = []
embedding = []
full_correct = 0

for n, row in enumerate(val, 1):
    relative = Path(row["source_path"])

    if (
        relative.is_absolute()
        or ".." in relative.parts
        or relative.parts[0] != "train"
        or relative.parts[1] != row["breed"]
        or row["partition"] != "train"
    ):
        raise RuntimeError("Unsafe path")

    path = data / relative

    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise RuntimeError("Image checksum mismatch")

    scores = np.asarray(
        session.run(
            [output_name],
            {input_name: tensor(path)}
        )[0]
    )

    if scores.shape != (1, 1000) or not np.isfinite(scores).all():
        raise RuntimeError("Invalid model output")

    actual = labels.index(row["breed"])
    direct = int(scores[0, indexes].argmax())

    earlier = previous[row["source_path"]]

    if earlier["actual"] != row["breed"]:
        raise RuntimeError("Earlier label differs")

    previous_pred = labels.index(earlier["predicted"])
    full = int(scores[0].argmax())

    full_correct += int(full == indexes[actual])

    truth.append(actual)
    head.append(direct)
    embedding.append(previous_pred)

    result.append((
        row["source_path"],
        labels[actual],
        labels[direct],
        labels[previous_pred],
        full,
        synsets[full].split(" ", 1)[0],
        int(actual == direct),
        int(actual == previous_pred)
    ))

    if n % 16 == 0:
        print(f"Checked validation: {n}/64", flush=True)

correct_head = sum(
    a == b for a, b in zip(truth, head)
)
correct_embedding = sum(
    a == b for a, b in zip(truth, embedding)
)

head_only = sum(
    t == h and t != e
    for t, h, e in zip(truth, head, embedding)
)
embedding_only = sum(
    t != h and t == e
    for t, h, e in zip(truth, head, embedding)
)

report = "\n".join([
    "PRETRAINING CLASS OVERLAP AUDIT",
    "Validation images: 64; test images accessed: 0",
    "Original model: ImageNet-1K supervised",
    "Model SHA256: " + expected_model,
    "Dataset manifest SHA256: " + expected_data,
    "Synset source: " + url,
    "Synset SHA256: " + hashlib.sha256(
        synset_bytes
    ).hexdigest(),
    "Class overlap (zero-based ImageNet index): "
        + str(dict(zip(ids, indexes))),
    f"Original head, four class scores: "
        f"{correct_head}/64 = {correct_head/64:.6f}",
    f"Original head, full 1000-class top1: "
        f"{full_correct}/64 = {full_correct/64:.6f}",
    f"Frozen embedding SVM: "
        f"{correct_embedding}/64 = {correct_embedding/64:.6f}",
    f"Original head macro-F1: "
        f"{f1_score(truth, head, average='macro'):.6f}",
    f"Embedding SVM macro-F1: "
        f"{f1_score(truth, embedding, average='macro'):.6f}",
    f"Head correct, embedding incorrect: {head_only}",
    f"Head incorrect, embedding correct: {embedding_only}",
    "Caution: same supervised pretraining classes.",
    "Possible image-level overlap remains.",
    "External generalization not established.",
    ""
])

buffer = io.StringIO(newline="")
writer = csv.writer(buffer, lineterminator="\n")
writer.writerow((
    "source_path", "actual", "pretrained_head_4class",
    "embedding_SVM", "original_top1_index",
    "original_top1_synset", "head_correct",
    "SVM_correct"
))
writer.writerows(result)

preds.write_text(buffer.getvalue(), encoding="utf-8")
audit.write_text(report, encoding="utf-8")

print(report)
print("CLASS OVERLAP AUDIT COMPLETE")