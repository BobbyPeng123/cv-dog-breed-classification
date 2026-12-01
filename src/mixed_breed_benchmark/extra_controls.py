"""Optional Qwen and EfficientNet fine-tuning controls."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .data import normalize_label
from .metrics import score_rankings
from .vlm_fusion import _prepare_samples, _records


def parse_breed_output(text: str, class_names: Sequence[str], class_indices: Sequence[int]) -> list[int]:
    """Parse up to three unique breed names in their output order."""
    normalized = text.lower()
    matches = []
    for name, index in zip(class_names, class_indices):
        position = normalized.find(name.lower())
        if position >= 0:
            matches.append((position, index))
    output = []
    for _, index in sorted(matches):
        if index not in output:
            output.append(index)
        if len(output) == 3:
            break
    return output


def mixup_batch(inputs, labels, class_count: int, coefficient: float, permutation):
    """Create a deterministic mixed-image batch and soft multi-label targets."""
    import torch

    one_hot = torch.zeros(inputs.shape[0], class_count, device=inputs.device)
    one_hot.scatter_(1, labels.unsqueeze(1), 1.0)
    mixed_inputs = coefficient * inputs + (1 - coefficient) * inputs[permutation]
    mixed_targets = coefficient * one_hot + (1 - coefficient) * one_hot[permutation]
    return mixed_inputs, mixed_targets


def run_qwen(rows, image_root, settings, aliases, device, max_samples):
    """Run the optional Qwen image-to-text control."""
    import torch
    from PIL import Image, ImageOps
    from transformers import AutoModelForImageTextToText, AutoProcessor

    class_map, indices, names, samples, excluded, parents = _prepare_samples(
        rows, image_root, aliases, max_samples
    )
    model_id = settings["model"]
    processor = AutoProcessor.from_pretrained(model_id)
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
    prompt = (
        "This image shows a dog from a mixed-breed source category. Select only from "
        f"this breed list: {', '.join(names)}. Output exactly three likely breed names "
        "separated by commas, ordered from most to least likely."
    )
    rankings = []
    raw_outputs = []
    with torch.inference_mode():
        for sample in samples:
            with Image.open(sample["image_path"]) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                image.thumbnail((384, 384))
            messages = [{"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt").to(device)
            output_ids = model.generate(
                **inputs,
                max_new_tokens=int(settings["max_new_tokens"]),
                do_sample=False,
            )
            generated = output_ids[:, inputs.input_ids.shape[1]:]
            answer = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
            ranking = parse_breed_output(answer, names, indices)
            if len(ranking) < 3:
                ranking.extend([-1] * (3 - len(ranking)))
            rankings.append(ranking)
            raw_outputs.append(answer)
    metrics, details = score_rankings(rankings, parents)
    predictions = _records("qwen", model_id, samples, rankings, {**class_map, -1: "unparsed"}, details)
    for record, raw_output in zip(predictions, raw_outputs):
        record["raw_output"] = raw_output
    return {
        "sample_count": len(samples),
        "excluded_count": len(excluded),
        "class_order_24": names,
        "methods": {model_id: metrics},
    }, predictions


def _purebred_samples(image_root: Path, class_names: list[str]):
    class_positions = {normalize_label(name): position for position, name in enumerate(class_names)}
    samples = []
    for folder in sorted(image_root.glob("*")):
        if not folder.is_dir():
            continue
        folder_name = normalize_label(folder.name.split("-", 1)[-1])
        if folder_name not in class_positions:
            continue
        for image_path in sorted(folder.glob("*.jpg")):
            samples.append((image_path, class_positions[folder_name]))
    return samples


def run_finetune(
    rows,
    image_root,
    stanford_root,
    settings,
    aliases,
    device,
    max_samples,
    smoke: bool,
):
    """Run optional EfficientNet CE and Mixup+BCE controls."""
    import torch
    from PIL import Image, ImageOps
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
    from torchvision import models, transforms

    class_map, indices, names, samples, excluded, parents = _prepare_samples(
        rows, image_root, aliases, max_samples
    )
    training_samples = _purebred_samples(stanford_root, names)
    if len({label for _, label in training_samples}) != len(names):
        raise ValueError("Stanford Dogs directory does not cover every benchmark parent class")

    training_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    evaluation_transform = models.EfficientNet_B0_Weights.IMAGENET1K_V1.transforms()

    class ImageDataset(Dataset):
        def __init__(self, items, transform):
            self.items = items
            self.transform = transform

        def __len__(self):
            return len(self.items)

        def __getitem__(self, index):
            image_path, label = self.items[index]
            with Image.open(image_path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                return self.transform(image), label

    loader = DataLoader(
        ImageDataset(training_samples, training_transform),
        batch_size=int(settings["batch_size"]),
        shuffle=True,
        num_workers=0,
    )
    methods = {}
    predictions = []
    max_steps = int(settings["smoke_steps"]) if smoke else None
    for training_mode in ("ce", "mixup_bce"):
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(names))
        model.to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(settings["learning_rate"]),
            weight_decay=float(settings["weight_decay"]),
        )
        ce_loss = nn.CrossEntropyLoss()
        bce_loss = nn.BCEWithLogitsLoss()
        step = 0
        model.train()
        for _ in range(1 if smoke else int(settings["epochs"])):
            for inputs, labels in loader:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                autocast = torch.autocast(device_type="cuda") if device == "cuda" else nullcontext()
                with autocast:
                    if training_mode == "ce":
                        loss = ce_loss(model(inputs), labels)
                    else:
                        permutation = torch.randperm(inputs.shape[0], device=device)
                        mixed, targets = mixup_batch(inputs, labels, len(names), 0.5, permutation)
                        loss = bce_loss(model(mixed), targets)
                loss.backward()
                optimizer.step()
                step += 1
                if max_steps is not None and step >= max_steps:
                    break
            if max_steps is not None and step >= max_steps:
                break

        rankings = []
        model.eval()
        with torch.inference_mode():
            for sample in samples:
                with Image.open(sample["image_path"]) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
                    logits = model(evaluation_transform(image).unsqueeze(0).to(device))[0]
                positions = torch.topk(logits, k=3).indices.cpu().tolist()
                rankings.append([indices[position] for position in positions])
        method_metrics, details = score_rankings(rankings, parents)
        methods[training_mode] = {**method_metrics, "training_steps": step}
        predictions.extend(_records("finetune", training_mode, samples, rankings, class_map, details))
        del model

    return {
        "sample_count": len(samples),
        "excluded_count": len(excluded),
        "class_order_24": names,
        "methods": methods,
        "smoke_training": smoke,
    }, predictions
