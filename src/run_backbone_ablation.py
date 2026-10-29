"""Controlled frozen-backbone comparisons on the two committed study manifests.

Defaults use one common MobileNetV2 V2 image transform for every backbone. The
four-retriever study never opens test images: its selected-C result is validation
performance and must not be described as held-out test performance. Random
ResNet18 is an untrained frozen representation, not training from scratch.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import subprocess
import time
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import PIL
import sklearn
import torch
import torchvision
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import (
    EfficientNet_B0_Weights,
    MobileNet_V2_Weights,
    ResNet18_Weights,
    efficientnet_b0,
    mobilenet_v2,
    resnet18,
)


REPO = Path(__file__).resolve().parents[1]
STUDIES = {
    "ten_breed": {
        "manifest": REPO / "data/splits.csv",
        "sha256": "3caa3a3bd1a2ef7463d2ae45e5401d1be1f30510b2060c9ed98fb18eeadbfd8a",
        "path_column": "path",
        "counts": {"train": 1206, "val": 259, "test": 259},
        "classes": 10,
        "c_values": [0.001, 0.01, 0.1, 1.0, 10.0],
        "classifier_seed": 100,
        "tol": 1e-4,
        "max_iter": 10000,
    },
    "four_retrievers": {
        "manifest": REPO / "experiments/four_retrievers/workspace/iv_m_candidate_split_400.csv",
        "sha256": "d3893d4be1664e40929a0eef5dfcfa149e87b9a8c3acf2b042356bdb50e4bdde",
        "path_column": "source_path",
        "counts": {"train": 256, "validation": 64, "test": 80},
        "classes": 4,
        "c_values": [0.01, 0.1, 1.0, 10.0],
        "classifier_seed": 42,
        "tol": 1e-3,
        "max_iter": 5000,
    },
}
MODEL_NAMES = ("mobilenet_v2", "resnet18", "efficientnet_b0", "resnet18_random")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, columns, rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_manifest(study: str, path: Path | None = None):
    """Validate all manifest identities, then return only permitted image rows."""
    spec = STUDIES[study]
    manifest = path if path is not None else spec["manifest"]
    raw = manifest.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != spec["sha256"]:
        raise ValueError(f"Manifest checksum mismatch: {manifest}: {digest}")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    path_key = spec["path_column"]
    if Counter(row["split"] for row in rows) != spec["counts"]:
        raise ValueError("Unexpected partition counts")
    classes = sorted({row["breed"] for row in rows})
    if len(classes) != spec["classes"] or len({row[path_key] for row in rows}) != len(rows):
        raise ValueError("Unexpected class count or duplicate image identities")
    for row in rows:
        relative = Path(row[path_key])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe relative image path: {relative}")
    if study == "four_retrievers":
        if len({row["sha256"] for row in rows}) != len(rows):
            raise ValueError("Duplicate image hashes in four-retriever manifest")
        counts = Counter((row["breed"], row["split"]) for row in rows)
        for label in classes:
            for split, count in (("train", 64), ("validation", 16), ("test", 20)):
                if counts[label, split] != count:
                    raise ValueError("Four-retriever class balance mismatch")
        # Filter BEFORE any image existence check, hashing, decoding, or loading.
        rows = [row for row in rows if row["split"] != "test"]
        for row in rows:
            relative = Path(row[path_key])
            if (len(relative.parts) < 3 or relative.parts[0] != "train"
                    or relative.parts[1] != row["breed"] or row["partition"] != "train"):
                raise ValueError("Unexpected four-retriever source partition")
    selected = []
    for row in rows:
        selected.append({
            "path": row[path_key], "breed": row["breed"],
            "split": "val" if row["split"] == "validation" else row["split"],
            "expected_sha256": row.get("sha256"),
        })
    return selected, classes, digest


def verify_inputs(rows, image_root: Path, allow_duplicates: bool = False):
    """Hash only the already-filtered image rows, preserving identity and order."""
    root = image_root.resolve()
    verified = []
    for row in rows:
        path = root / row["path"]
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"Image escapes the data root: {path}")
        if not path.is_file():
            raise FileNotFoundError(f"Missing image: {path}")
        digest = sha256(path)
        if row["expected_sha256"] and digest != row["expected_sha256"]:
            raise ValueError(f"Image checksum mismatch: {path}")
        verified.append({key: row[key] for key in ("path", "breed", "split")} | {"sha256": digest})
    if not allow_duplicates and len({row["sha256"] for row in verified}) != len(verified):
        raise ValueError("Duplicate image bytes in the selected input rows")
    return verified


def duplicate_groups(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["sha256"], []).append(row)
    return [
        {"sha256": digest, "rows": members}
        for digest, members in groups.items() if len(members) > 1
    ]


def test_without_fit_duplicates(rows):
    """Mask test bytes unseen in the final train+validation fit; keep row order."""
    fitted_hashes = {row["sha256"] for row in rows if row["split"] in ("train", "val")}
    return np.asarray([
        row["split"] == "test" and row["sha256"] not in fitted_hashes for row in rows
    ], dtype=bool)


class ManifestImages(Dataset):
    def __init__(self, rows, image_root: Path, transform):
        self.rows = rows
        self.image_root = image_root
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        # Hash the exact bytes being decoded, not a different filesystem read.
        raw = (self.image_root / row["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"Image changed after preflight: {row['path']}")
        with Image.open(io.BytesIO(raw)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            tensor = self.transform(image)
        return tensor, index


def state_sha256(model) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def build_model(name: str, seed: int, preprocessing: str):
    torch.manual_seed(seed)
    if name == "mobilenet_v2":
        weights = MobileNet_V2_Weights.IMAGENET1K_V2
        model, dimension, head = mobilenet_v2(weights=weights), 1280, "classifier"
    elif name == "resnet18":
        weights = ResNet18_Weights.IMAGENET1K_V1
        model, dimension, head = resnet18(weights=weights), 512, "fc"
    elif name == "efficientnet_b0":
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1
        model, dimension, head = efficientnet_b0(weights=weights), 1280, "classifier"
    elif name == "resnet18_random":
        weights = None
        model, dimension, head = resnet18(weights=None), 512, "fc"
    else:
        raise ValueError(f"Unknown model: {name}")
    if preprocessing == "common":
        preset = MobileNet_V2_Weights.IMAGENET1K_V2
    else:
        preset = weights if weights is not None else ResNet18_Weights.IMAGENET1K_V1
    transform = preset.transforms()
    weight_file_hash = None
    if weights is not None:
        weight_file = Path(torch.hub.get_dir()) / "checkpoints" / weights.url.rsplit("/", 1)[-1]
        if not weight_file.is_file():
            raise FileNotFoundError(f"Downloaded weight file unavailable for audit: {weight_file}")
        weight_file_hash = sha256(weight_file)
    full_parameter_count = sum(parameter.numel() for parameter in model.parameters())
    full_state_hash = state_sha256(model)
    setattr(model, head, nn.Identity())
    model.requires_grad_(False)
    model.eval()
    metadata = {
        "name": name,
        "architecture": "resnet18" if name == "resnet18_random" else name,
        "weights": str(weights) if weights is not None else None,
        "weights_url": weights.url if weights is not None else None,
        "weights_file_sha256": weight_file_hash,
        "full_model_state_sha256": full_state_hash,
        "initialization_seed": seed,
        "frozen": True,
        "trained_from_scratch": False,
        "feature_layer": "global average pooling output before classifier",
        "feature_dimension": dimension,
        "full_model_parameter_count": full_parameter_count,
        "extractor_parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "preprocessing_mode": preprocessing,
        "preprocessing_preset": str(preset),
        "preprocessing": repr(transform),
        "image_decode": "PIL EXIF transpose, RGB; exact decoded bytes hash-checked",
        "native_preset_override": preprocessing == "common" and name != "mobilenet_v2",
    }
    return model, transform, dimension, metadata


def extract_features(model, transform, dimension, rows, image_root, batch_size, device):
    started = time.perf_counter()
    dataset = ManifestImages(rows, image_root, transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model.to(device)
    features = np.empty((len(rows), dimension), dtype=np.float32)
    seen = np.zeros(len(rows), dtype=bool)
    with torch.inference_mode():
        for tensors, indices in loader:
            embeddings = model(tensors.to(device)).detach().cpu().numpy()
            positions = indices.numpy()
            if embeddings.shape != (len(positions), dimension) or seen[positions].any():
                raise ValueError("Feature shape or sample alignment failure")
            features[positions] = embeddings
            seen[positions] = True
            if int(seen.sum()) % (batch_size * 10) == 0 or seen.all():
                print(f"Extracted {int(seen.sum())}/{len(rows)}", flush=True)
    if not seen.all() or not np.isfinite(features).all():
        raise ValueError("Incomplete or non-finite features")
    return features, time.perf_counter() - started


def fit_classifier(study, x, y, c):
    spec = STUDIES[study]
    normalizer = StandardScaler() if study == "ten_breed" else Normalizer(norm="l2")
    model = make_pipeline(normalizer, LinearSVC(
        C=c, dual="auto", max_iter=spec["max_iter"], tol=spec["tol"],
        random_state=spec["classifier_seed"],
    ))
    started = time.perf_counter()
    model.fit(x, y)
    return model, time.perf_counter() - started


def evaluate(model, x, rows):
    """Return independently auditable predictions, scores, metrics, and matrix."""
    if len(rows) != len(x) or not rows:
        raise ValueError("Prediction rows do not match feature rows")
    classes = list(model.classes_)
    if len(classes) < 3:
        raise ValueError("Top-3 study requires at least three classes")
    scores = np.asarray(model.decision_function(x))
    predicted = model.predict(x)
    if scores.shape != (len(rows), len(classes)) or not np.isfinite(scores).all():
        raise ValueError("Invalid class score matrix")
    actual = np.asarray([row["breed"] for row in rows], dtype=str)
    ranks = np.argsort(-scores, axis=1, kind="stable")
    if not np.array_equal(predicted, np.asarray(classes)[ranks[:, 0]]):
        raise ValueError("Predictions disagree with score ranking")
    top3 = np.asarray(classes)[ranks[:, :3]]
    output_rows = []
    for index, row in enumerate(rows):
        prediction = {
            "path": row["path"], "split": row["split"],
            "actual": row["breed"], "predicted": str(predicted[index]),
            "correct": bool(predicted[index] == actual[index]),
            "top1": str(top3[index, 0]), "top2": str(top3[index, 1]),
            "top3": str(top3[index, 2]),
            "top3_correct": bool(actual[index] in top3[index]),
        }
        prediction.update({f"score:{label}": float(scores[index, j]) for j, label in enumerate(classes)})
        output_rows.append(prediction)
    metrics = {
        "n_samples": len(rows),
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(f1_score(actual, predicted, labels=classes, average="macro", zero_division=0)),
        "top3_accuracy": float(np.mean(np.any(top3 == actual[:, None], axis=1))),
    }
    matrix = confusion_matrix(actual, predicted, labels=classes)
    return metrics, output_rows, matrix, classes


def save_evaluation(output, prefix, evaluation):
    metrics, rows, matrix, classes = evaluation
    write_csv(output / f"{prefix}_predictions.csv", list(rows[0]), rows)
    write_csv(output / f"{prefix}_confusion_matrix.csv", ["actual", *classes], [
        {"actual": label, **{name: int(value) for name, value in zip(classes, matrix[index])}}
        for index, label in enumerate(classes)
    ])
    return metrics


def code_identity():
    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=REPO, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_status_porcelain": git("status", "--porcelain"),
        "runner_sha256": sha256(Path(__file__)),
    }


def variant_name(name, seed, preprocessing):
    return f"{name}-seed{seed}" + ("-native" if preprocessing == "native" else "")


def run_variant(args, rows, manifest_hash, name, inputs_hash, source_identity):
    spec = STUDIES[args.study]
    variant = variant_name(name, args.seed, args.preprocessing)
    output = args.output_root / args.study / variant
    cache = args.cache_root / args.study / variant
    if output.exists() or cache.exists():
        raise FileExistsError(f"No overwrite or implicit cache reuse: {output} / {cache}")
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    output.mkdir(parents=True, exist_ok=False)
    cache.mkdir(parents=True, exist_ok=False)
    write_json(output / "status.json", {"status": "running", "started_utc": started_utc})
    captured = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model, transform, dimension, model_metadata = build_model(name, args.seed, args.preprocessing)
            features, extraction_seconds = extract_features(
                model, transform, dimension, rows, args.images, args.batch_size, args.device,
            )
            del model
            feature_file = cache / "features.npy"
            np.save(feature_file, features, allow_pickle=False)
            write_csv(cache / "identities.csv", ["path", "breed", "split", "sha256"], rows)
            write_csv(output / "input_hashes.csv", ["path", "breed", "split", "sha256"], rows)
            cache_identity = {
                "model": model_metadata, "manifest_sha256": manifest_hash,
                "input_identity_sha256": inputs_hash, "code": source_identity,
                "features_sha256": sha256(feature_file), "feature_shape": list(features.shape),
                "identities_sha256": sha256(cache / "identities.csv"),
            }
            write_json(cache / "metadata.json", cache_identity)
            labels = np.asarray([row["breed"] for row in rows], dtype=str)
            partitions = np.asarray([row["split"] for row in rows])
            train = partitions == "train"
            validation = partitions == "val"
            validation_rows = [row for row in rows if row["split"] == "val"]
            sweep, candidates = [], []
            for c in spec["c_values"]:
                classifier, fit_seconds = fit_classifier(args.study, features[train], labels[train], c)
                evaluation = evaluate(classifier, features[validation], validation_rows)
                sweep.append({"C": c, **evaluation[0], "fit_seconds": fit_seconds})
                candidates.append((classifier, evaluation))
                print(f"{variant}: C={c:g} validation macro-F1={evaluation[0]['macro_f1']:.6f}", flush=True)
            selected_index = min(range(len(sweep)), key=lambda index: (
                -sweep[index]["macro_f1"], -sweep[index]["accuracy"], sweep[index]["C"],
            ))
            selected = sweep[selected_index]
            classifier, val_evaluation = candidates[selected_index]
            write_csv(output / "validation_sweep.csv", list(sweep[0]), sweep)
            validation_metrics = save_evaluation(output, "validation", val_evaluation)
            test_metrics = None
            deduplicated_test_metrics = None
            final_fit_seconds = None
            if args.study == "ten_breed":
                test = partitions == "test"
                final_classifier, final_fit_seconds = fit_classifier(
                    args.study, features[train | validation], labels[train | validation], selected["C"],
                )
                test_rows = [row for row in rows if row["split"] == "test"]
                test_metrics = save_evaluation(
                    output, "test", evaluate(final_classifier, features[test], test_rows),
                )
                clean_test = test_without_fit_duplicates(rows)
                clean_test_rows = [row for row, include in zip(rows, clean_test) if include]
                deduplicated_test_metrics = save_evaluation(
                    output, "test_without_fit_duplicates",
                    evaluate(final_classifier, features[clean_test], clean_test_rows),
                )
            captured = [{"category": w.category.__name__, "message": str(w.message)} for w in caught]
        limitations = [
            "Stanford Dogs is derived from ImageNet; pretrained evaluation is not established to be image-disjoint from pretraining.",
            "These frozen-backbone experiments do not train or fine-tune CNN weights.",
            "Validation selects C; selected validation performance is not an unbiased test estimate.",
            "Extraction timing includes decoding and hashing and is not a controlled speed benchmark.",
            "Backbone dimensions, capacities, and pretraining recipes differ; the comparison does not isolate architecture alone.",
        ]
        if args.preprocessing == "common":
            limitations.append("All backbones use MobileNetV2 V2 resize232/bilinear/crop224/ImageNet normalization; this overrides ResNet18 and EfficientNet-B0 native presets.")
        if args.study == "four_retrievers":
            limitations.extend([
                "Test image bytes were not checked, hashed, decoded, or evaluated; test remains untouched by this runner.",
                "This torchvision baseline differs from the historical ONNX checkpoint and resize256 preprocessing; compare new backbones to the new torchvision MobileNetV2 anchor.",
            ])
        else:
            limitations.append("Existing test results were visible before this extension. Keep the candidate list fixed; do not select backbones or settings by these new test outcomes.")
            if duplicate_groups(rows):
                limitations.append("The fixed manifest contains identical image bytes across validation and test. The original test score includes a fit/evaluation duplicate; test_without_fit_duplicates excludes test hashes seen during the final train+validation fit. This is exact-byte sensitivity analysis, not a proof of freedom from near-duplicate or pretraining overlap.")
        if name == "resnet18_random":
            limitations.append("Random control is frozen randomly initialized features, not a trained-from-scratch network. Variation across initialization seeds is not full dataset uncertainty.")
        metrics = {
            "study": args.study, "variant": variant, "selected_c": selected["C"],
            "selection": "highest validation macro-F1, then accuracy, then lower C",
            "final_fit": "train + validation" if args.study == "ten_breed" else "train only",
            "evaluation_split": "test" if args.study == "ten_breed" else "validation",
            "class_order": val_evaluation[3], "validation": validation_metrics,
            "test": test_metrics,
            "test_without_fit_duplicates": deduplicated_test_metrics,
        }
        metadata = {
            "status": "completed", "study": args.study, "variant": variant,
            "started_utc": started_utc, "completed_utc": datetime.now(timezone.utc).isoformat(),
            "manifest_path": str(spec["manifest"].relative_to(REPO)), "manifest_sha256": manifest_hash,
            "input_identity_sha256": inputs_hash, "input_count": len(rows),
            "loaded_partition_counts": dict(Counter(row["split"] for row in rows)),
            "test_image_bytes_read": args.study == "ten_breed",
            "allow_duplicate_images": args.allow_duplicate_images,
            "duplicate_image_groups": duplicate_groups(rows),
            "image_root": str(args.images.resolve()),
            "model": model_metadata, "code": source_identity,
            "versions": {"python": platform.python_version(), "torch": torch.__version__,
                         "torchvision": torchvision.__version__, "numpy": np.__version__,
                         "scikit_learn": sklearn.__version__, "pillow": PIL.__version__},
            "requested_device": args.requested_device, "device": args.device,
            "device_name": torch.cuda.get_device_name() if args.device == "cuda" else platform.processor(),
            "torch_threads": args.threads, "batch_size": args.batch_size,
            "classifier": {
                "type": "LinearSVC", "normalization": "StandardScaler" if args.study == "ten_breed" else "L2 Normalizer",
                "c_candidates": spec["c_values"], "seed": spec["classifier_seed"],
                "tol": spec["tol"], "max_iter": spec["max_iter"], "dual": "auto",
            },
            "cache": {"directory": str(cache), "features_sha256": cache_identity["features_sha256"]},
            "timings_seconds": {"feature_extraction": extraction_seconds,
                                "final_classifier_fit": final_fit_seconds,
                                "total": time.perf_counter() - started},
            "warnings": captured, "limitations": limitations,
        }
        write_json(output / "metrics.json", metrics)
        write_json(output / "metadata.json", metadata)
        write_json(output / "status.json", {"status": "completed", "completed_utc": metadata["completed_utc"]})
        print(json.dumps(metrics, indent=2), flush=True)
        if captured:
            print(f"Recorded {len(captured)} warnings in {output / 'metadata.json'}", flush=True)
    except BaseException as exc:
        write_json(output / "status.json", {
            "status": "failed", "error_type": type(exc).__name__, "error": str(exc),
            "started_utc": started_utc, "failed_utc": datetime.now(timezone.utc).isoformat(),
            "warnings": captured,
        })
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=STUDIES, required=True)
    parser.add_argument("--images", "--image-root", dest="images", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--seed", type=int, default=100, help="CNN initialization seed; classifier seed remains fixed per study")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps", "auto"))
    parser.add_argument("--preprocessing", choices=("common", "native"), default="common")
    parser.add_argument("--allow-duplicate-images", action="store_true",
                        help="Explicitly audit ten-breed duplicates while preserving the fixed manifest; also report test metrics excluding fit-image hashes")
    parser.add_argument("--output-root", type=Path, default=REPO / "results/backbone_ablation")
    parser.add_argument("--cache-root", type=Path, default=REPO / "data/features/backbone_ablation")
    args = parser.parse_args()
    if args.threads < 1 or args.batch_size < 1 or args.seed < 0:
        parser.error("Threads and batch size must be positive; seed must be nonnegative")
    if len(args.models) != len(set(args.models)):
        parser.error("Duplicate model variants are not allowed")
    if args.allow_duplicate_images and args.study != "ten_breed":
        parser.error("Duplicate audit opt-in is restricted to the fixed ten-breed reproduction")
    args.requested_device = args.device
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable in this PyTorch environment")
    for name in args.models:
        variant = variant_name(name, args.seed, args.preprocessing)
        for root in (args.output_root, args.cache_root):
            if (root / args.study / variant).exists():
                raise FileExistsError(f"No overwrite or implicit cache reuse: {root / args.study / variant}")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    rows, _, manifest_hash = load_manifest(args.study)
    rows = verify_inputs(rows, args.images, allow_duplicates=args.allow_duplicate_images)
    inputs_hash = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    source_identity = code_identity()
    print(f"Verified {len(rows)} image identities; study={args.study}; models={args.models}", flush=True)
    with threadpool_limits(limits=args.threads):
        for name in args.models:
            run_variant(args, rows, manifest_hash, name, inputs_hash, source_identity)


if __name__ == "__main__":
    main()
