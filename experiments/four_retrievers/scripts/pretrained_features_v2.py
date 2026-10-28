import csv
import hashlib
import io
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC

root = Path(sys.argv[1])
data = root / "iv_m_runtime" / "stanford_dogs_mirror"
model_path = (
    root / "iv_m_runtime" / "pretrained_models"
    / "mobilenetv2-12.onnx"
)

outputs = [
    root / "iv_m_pretrained_validation.csv",
    root / "iv_m_pretrained_predictions.csv",
    root / "iv_m_pretrained_report.txt",
]

if any(path.exists() for path in outputs):
    raise RuntimeError("Existing results detected. No overwrite.")

manifest_sha = (
    "d3893d4be1664e40929a0eef5dfcfa149e87"
    "b9a8c3acf2b042356bdb50e4bdde"
)
model_sha = (
    "c0c3f76d93fa3fd6580652a45618618a220f"
    "ced18babf65774ed169de0432ad5"
)

raw = (root / "iv_m_candidate_split_400.csv").read_bytes()

if hashlib.sha256(raw).hexdigest() != manifest_sha:
    raise RuntimeError("Dataset version mismatch")

if hashlib.sha256(model_path.read_bytes()).hexdigest() != model_sha:
    raise RuntimeError("Pretrained weights mismatch")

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
    raise RuntimeError("Duplicate source identities")

for breed in labels:
    for split, count in (
        ("train", 64),
        ("validation", 16),
        ("test", 20),
    ):
        actual = sum(
            r["breed"] == breed and r["split"] == split
            for r in rows
        )
        if actual != count:
            raise RuntimeError("Class balance mismatch")

subset = [
    row for row in rows if row["split"] != "test"
]

if len(subset) != 320:
    raise RuntimeError("Unexpected training/validation count")

model = onnx.load(str(model_path))

producer = {
    name: node
    for node in model.graph.node
    for name in node.output
    if name
}

output_name = model.graph.output[0].name
stack = [output_name]
visited = set()
selected = None

while stack and selected is None:
    name = stack.pop()

    if name in visited:
        continue

    visited.add(name)
    node = producer.get(name)

    if node is None:
        continue

    if node.op_type in ("Gemm", "MatMul"):
        selected = (node.op_type, node.input[0])
        break

    stack.extend(
        name for name in node.input if name
    )

if selected is None:
    raise RuntimeError(
        "Classifier matrix layer not found. "
        "No substitute scores were used."
    )

operation, feature_name = selected

if feature_name == output_name:
    raise RuntimeError("Feature tensor equals classifier output")

if feature_name in {
    item.name for item in model.graph.initializer
}:
    raise RuntimeError("Selected tensor is a model weight")

# Prefer the actual intermediate tensor metadata.
try:
    inferred = onnx.shape_inference.infer_shapes(model)
except Exception as exc:
    inferred = None
    print("Shape inference unavailable:", type(exc).__name__)

valid = []

if inferred is not None:
    for index, info in enumerate(inferred.graph.value_info):
        if info.name != feature_name:
            continue
        if (
            info.type.HasField("tensor_type")
            and info.type.tensor_type.elem_type == TensorProto.FLOAT
            and info.type.tensor_type.HasField("shape")
        ):
            valid.append((index, info))

if len(valid) == 1:
    index, info = valid[0]
    inferred.graph.output.add().CopyFrom(info)
    del inferred.graph.value_info[index]
    model = inferred
    print("Feature shape: inferred from graph")

elif len(valid) > 1:
    raise RuntimeError("Ambiguous feature tensor metadata")

elif operation == "Gemm":
    # Gemm consumes a rank-two matrix.
    # The exact dimensions remain unknown here.
    model.graph.output.extend([
        helper.make_tensor_value_info(
            feature_name, TensorProto.FLOAT, [None, None]
        )
    ])
    print("Feature shape: symbolic rank-two matrix")

else:
    raise RuntimeError(
        "Feature shape could not be established safely"
    )

onnx.checker.check_model(model)

options = ort.SessionOptions()
options.intra_op_num_threads = 4

session = ort.InferenceSession(
    model.SerializeToString(),
    sess_options=options,
    providers=["CPUExecutionProvider"],
)

original = ort.InferenceSession(
    str(model_path),
    sess_options=options,
    providers=["CPUExecutionProvider"],
)

input_name = session.get_inputs()[0].name

if original.get_inputs()[0].name != input_name:
    raise RuntimeError("Model input changed")

mean = np.array(
    [0.485, 0.456, 0.406], dtype=np.float32
)
std = np.array(
    [0.229, 0.224, 0.225], dtype=np.float32
)

def prepare(path):
    with Image.open(path) as img:
        if img.format != "JPEG" or min(img.size) < 32:
            raise RuntimeError("Invalid image: " + str(path))

        img = ImageOps.exif_transpose(img).convert("RGB")
        w, h = img.size
        factor = 256 / min(w, h)

        img = img.resize(
            (round(w * factor), round(h * factor)),
            Image.Resampling.BILINEAR
        )

        left = (img.width - 224) // 2
        top = (img.height - 224) // 2
        img = img.crop((
            left, top, left + 224, top + 224
        ))

        array = np.asarray(img, dtype=np.float32) / 255.0

    return np.ascontiguousarray(
        ((array - mean) / std).transpose(2, 0, 1)[None]
    )

features = []
targets = []
train_mask = []
paths = []

preprocess_seconds = 0.0
inference_seconds = 0.0

for index, row in enumerate(subset, 1):
    relative = Path(row["source_path"])

    if (
        relative.is_absolute()
        or ".." in relative.parts
        or len(relative.parts) < 3
        or relative.parts[0] != "train"
        or relative.parts[1] != row["breed"]
        or row["partition"] != "train"
    ):
        raise RuntimeError("Unexpected image path or partition")

    image_path = data / relative

    if hashlib.sha256(
        image_path.read_bytes()
    ).hexdigest() != row["sha256"]:
        raise RuntimeError("Image checksum mismatch")

    start = time.perf_counter()
    tensor = prepare(image_path)
    preprocess_seconds += time.perf_counter() - start

    start = time.perf_counter()

    scores, vector = session.run(
        [output_name, feature_name],
        {input_name: tensor},
    )

    inference_seconds += time.perf_counter() - start

    if index == 1:
        original_scores = original.run(
            None, {input_name: tensor}
        )[0]

        if not np.allclose(
            scores, original_scores,
            atol=1e-4, rtol=1e-4
        ):
            raise RuntimeError(
                "Graph modification changed original scores"
            )

    vector = np.asarray(vector, dtype=np.float32)

    if (
        vector.ndim == 4
        and vector.shape[2:] == (1, 1)
    ):
        vector = vector.reshape(
            vector.shape[0], vector.shape[1]
        )

    if (
        vector.ndim != 2
        or vector.shape[0] != 1
        or not (128 <= vector.shape[1] <= 4096)
    ):
        raise RuntimeError(
            "Unexpected embedding shape: " + str(vector.shape)
        )

    if (
        not np.isfinite(vector).all()
        or np.std(vector) < 1e-8
    ):
        raise RuntimeError("Invalid feature values")

    features.append(vector[0])
    targets.append(labels.index(row["breed"]))
    train_mask.append(row["split"] == "train")
    paths.append(row["source_path"])

    if index % 80 == 0:
        print(
            f"Verified embeddings: {index}/320",
            flush=True,
        )

X = normalize(
    np.asarray(features, dtype=np.float32),
    norm="l2"
)
y = np.asarray(targets)
train = np.asarray(train_mask, dtype=bool)
valid = ~train

results = []

for c in (0.01, 0.1, 1.0, 10.0):
    clf = LinearSVC(
        C=c,
        dual="auto",
        tol=1e-3,
        max_iter=5000,
        random_state=42,
    )

    start = time.perf_counter()
    clf.fit(X[train], y[train])
    fit_seconds = time.perf_counter() - start

    pred = clf.predict(X[valid])
    accuracy = accuracy_score(y[valid], pred)
    macro_f1 = f1_score(
        y[valid], pred,
        average="macro", zero_division=0
    )

    results.append((
        c, accuracy, macro_f1, fit_seconds, pred
    ))

    print(
        f"Validation C={c}: "
        f"accuracy={accuracy:.4f}, "
        f"macro-F1={macro_f1:.4f}",
        flush=True,
    )

chosen = min(
    results,
    key=lambda r: (-r[2], -r[1], r[0])
)

matrix = confusion_matrix(
    y[valid], chosen[4], labels=range(4)
)

def make_csv(headers, records):
    buffer = io.StringIO(newline="")
    writer = csv.writer(
        buffer, lineterminator="\n"
    )
    writer.writerow(headers)
    writer.writerows(records)
    return buffer.getvalue()

validation_csv = make_csv(
    ["C", "validation_accuracy",
     "validation_macro_f1", "fit_seconds"],
    [r[:4] for r in results],
)

valid_indices = np.flatnonzero(valid)

predictions_csv = make_csv(
    ["source_path", "actual", "predicted"],
    [
        (
            paths[i],
            labels[y[i]],
            labels[int(chosen[4][j])]
        )
        for j, i in enumerate(valid_indices)
    ],
)

report_lines = [
    "PRETRAINED VISUAL FEATURE EXPERIMENT",
    "Evaluation: validation only",
    "No test images loaded or evaluated",
    "Pretraining: ImageNet supervised",
    "Potential pretraining overlap: requires external audit",
    "Model SHA256: " + model_sha,
    "Dataset SHA256: " + manifest_sha,
    "Classifier layer type: " + operation,
    "Penultimate tensor: " + feature_name,
    "Embedding dimensions: " + str(X.shape[1]),
    "Preprocessing: RGB, short side 256, center crop 224",
    "Normalization: ImageNet mean/std; embedding L2 norm",
    "Training: 256; validation: 64",
    f"Preprocessing seconds: {preprocess_seconds:.3f}",
    f"ONNX inference seconds: {inference_seconds:.3f}",
    "Timings: one run, not a controlled benchmark",
    f"Selected C: {chosen[0]}",
    f"Validation accuracy: {chosen[1]:.6f}",
    f"Validation macro-F1: {chosen[2]:.6f}",
    "Confusion matrix order: " + " | ".join(labels),
]

report_lines.extend(
    " ".join(map(str, row)) for row in matrix
)

report_lines.extend([
    "Comparison with earlier methods is exploratory.",
    "Independent external evaluation still required.",
    "",
])

contents = [
    validation_csv,
    predictions_csv,
    "\n".join(report_lines),
]

for path, content in zip(outputs, contents):
    path.write_text(content, encoding="utf-8")
    print("Saved:", path)

print("PRETRAINED FEATURE EXPERIMENT COMPLETE")
print("\n".join(report_lines))