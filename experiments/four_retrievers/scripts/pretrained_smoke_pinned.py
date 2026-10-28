import csv
import hashlib
import io
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image, ImageOps

root, data, output = map(Path, sys.argv[1:4])

manifest_path = root / "iv_m_candidate_split_400.csv"
expected = (
    "d3893d4be1664e40929a0eef5dfcfa149e87"
    "b9a8c3acf2b042356bdb50e4bdde"
)

raw = manifest_path.read_bytes()
if hashlib.sha256(raw).hexdigest() != expected:
    raise RuntimeError("Manifest checksum mismatch")

rows = list(csv.DictReader(
    io.StringIO(raw.decode("utf-8-sig"))
))
if len(rows) != 400:
    raise RuntimeError("Unexpected dataset size")

sample = next(r for r in rows if r["split"] == "train")
relative = Path(sample["source_path"])

if (
    relative.is_absolute()
    or ".." in relative.parts
    or relative.parts[0] != "train"
):
    raise RuntimeError("Unsafe image path")

image_path = data / relative

if not image_path.is_file():
    raise RuntimeError("Missing training image")

if hashlib.sha256(
    image_path.read_bytes()
).hexdigest() != sample["sha256"]:
    raise RuntimeError("Image hash mismatch")

model_id = "onnxmodelzoo/mobilenetv2-12"
revision = "23a2a25eaaa6fcd61865414c8a1acf13dda66b7a"
if HfApi(token=False).model_info(
    model_id, revision=revision, token=False
).sha != revision:
    raise RuntimeError("Model revision mismatch")

if not revision or len(revision) != 40:
    raise RuntimeError("Model revision unavailable")

model_dir = root / "iv_m_runtime" / "pretrained_models"
model_dir.mkdir(parents=True, exist_ok=True)

model_path = Path(hf_hub_download(
    repo_id=model_id,
    filename="mobilenetv2-12.onnx",
    revision=revision,
    local_dir=model_dir,
    token=False
))

if model_path.stat().st_size < 5000000:
    raise RuntimeError("Incomplete model download")
if hashlib.sha256(model_path.read_bytes()).hexdigest() != "c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5":
    raise RuntimeError("Model hash mismatch")

options = ort.SessionOptions()
options.intra_op_num_threads = 4

session = ort.InferenceSession(
    str(model_path),
    sess_options=options,
    providers=["CPUExecutionProvider"]
)

inputs = session.get_inputs()

if (
    len(inputs) != 1
    or inputs[0].type != "tensor(float)"
    or len(inputs[0].shape) != 4
    or inputs[0].shape[1] != 3
):
    raise RuntimeError("Unexpected model input")

for dimension in inputs[0].shape[2:]:
    if isinstance(dimension, int) and dimension != 224:
        raise RuntimeError("Unexpected spatial size")

with Image.open(image_path) as opened:
    image = ImageOps.exif_transpose(
        opened
    ).convert("RGB")

w, h = image.size
scale = 256 / min(w, h)

resized = image.resize(
    (round(w * scale), round(h * scale)),
    Image.Resampling.BILINEAR
)

left = (resized.width - 224) // 2
top = (resized.height - 224) // 2

cropped = resized.crop((
    left, top, left + 224, top + 224
))

array = np.asarray(
    cropped, dtype=np.float32
) / np.float32(255.0)

mean = np.array(
    [0.485, 0.456, 0.406], dtype=np.float32
)
std = np.array(
    [0.229, 0.224, 0.225], dtype=np.float32
)

array = (array - mean) / std
tensor = np.ascontiguousarray(
    array.transpose(2, 0, 1)[None, ...]
)

start = time.perf_counter()

outputs = session.run(
    None, {inputs[0].name: tensor}
)

elapsed = time.perf_counter() - start

if not outputs or np.asarray(outputs[0]).size != 1000:
    raise RuntimeError("Unexpected output shape")

if not np.isfinite(outputs[0]).all():
    raise RuntimeError("Invalid model output values")

content = "\n".join([
    "FROZEN MODEL FEASIBILITY CHECK",
    "Result: PASS",
    "Task: inference smoke test only",
    "Dataset images accessed: one training image",
    "Dataset manifest: " + expected,
    "Model: " + model_id,
    "Model revision: " + revision,
    "Model SHA256: " + hashlib.sha256(
        model_path.read_bytes()
    ).hexdigest(),
    "ONNX Runtime: " + ort.__version__,
    "Providers: " + str(session.get_providers()),
    "Input shape: " + str(inputs[0].shape),
    "Output shape: " + str(
        np.asarray(outputs[0]).shape
    ),
    "Sample: " + sample["source_path"],
    f"Inference seconds: {elapsed:.4f}",
    "Preprocessing: RGB, resize short side 256,",
    "center crop 224, ImageNet normalization",
    "WARNING: ImageNet pretraining overlap possible.",
    "No dog-breed accuracy was evaluated.",
    "No test images were accessed.",
    ""
])

if output.exists():
    raise RuntimeError("Output already exists")

output.write_text(content, encoding="utf-8")
print(content)