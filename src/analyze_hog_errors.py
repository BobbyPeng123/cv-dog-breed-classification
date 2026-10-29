"""Build a local, full-test-set visual audit for the HOG/SVM baseline."""

from __future__ import annotations

import argparse
import html
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
from PIL import Image, ImageOps


REPO = Path(__file__).resolve().parents[1]
DEFAULT_IMAGES = REPO.parent / "images" / "Images"


def image_statistics(path: Path) -> dict:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        width, height = image.size
        pixels = np.asarray(image, dtype=np.float32) / 255.0

    luminance = (
        0.2126 * pixels[:, :, 0]
        + 0.7152 * pixels[:, :, 1]
        + 0.0722 * pixels[:, :, 2]
    )
    maximum = pixels.max(axis=2)
    minimum = pixels.min(axis=2)
    saturation = np.divide(
        maximum - minimum,
        maximum,
        out=np.zeros_like(maximum),
        where=maximum > 0,
    )
    return {
        "width": width,
        "height": height,
        "aspect_ratio": width / height,
        "brightness_mean": float(luminance.mean()),
        "contrast_std": float(luminance.std()),
        "saturation_mean": float(saturation.mean()),
    }


def relative_image_url(report: Path, image: Path) -> str:
    relative = os.path.relpath(image, report.parent)
    return quote(Path(relative).as_posix(), safe="/._-")


def render_html(rows: pd.DataFrame, summary: dict, report_path: Path, image_root: Path):
    errors = rows.loc[~rows["correct"]].copy()
    groups = defaultdict(list)
    for row in errors.to_dict("records"):
        groups[(row["actual"], row["predicted"])].append(row)

    sections = []
    for (actual, predicted), entries in sorted(
        groups.items(), key=lambda item: (-len(item[1]), item[0])
    ):
        cards = []
        for row in entries:
            image_path = image_root / row["path"]
            url = relative_image_url(report_path, image_path)
            cards.append(
                "<article class='card'>"
                f"<a href='{url}'><img loading='lazy' src='{url}' "
                f"alt='{html.escape(row['path'])}'></a>"
                f"<div><code>{html.escape(row['path'])}</code></div>"
                f"<div>brightness {row['brightness_mean']:.3f}; "
                f"contrast {row['contrast_std']:.3f}; "
                f"saturation {row['saturation_mean']:.3f}</div>"
                "</article>"
            )
        sections.append(
            f"<section><h2>{html.escape(actual)} → {html.escape(predicted)} "
            f"({len(entries)})</h2><div class='grid'>{''.join(cards)}</div></section>"
        )

    confusion_rows = "".join(
        f"<tr><td>{html.escape(item['actual'])}</td>"
        f"<td>{html.escape(item['predicted'])}</td><td>{item['count']}</td></tr>"
        for item in summary["directed_confusions"]
    )
    class_rows = "".join(
        f"<tr><td>{html.escape(label)}</td><td>{values['correct']}</td>"
        f"<td>{values['total']}</td><td>{values['recall']:.3f}</td></tr>"
        for label, values in summary["per_class"].items()
    )
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ten-breed HOG/SVM error audit</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 2rem; color: #202124; }}
table {{ border-collapse: collapse; margin-bottom: 2rem; }}
th, td {{ border: 1px solid #bbb; padding: .35rem .6rem; text-align: left; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr)); gap: 1rem; }}
.card {{ border: 1px solid #ccc; border-radius: 8px; padding: .6rem; overflow-wrap: anywhere; }}
.card img {{ width: 100%; height: 170px; object-fit: contain; background: #eee; }}
code {{ font-size: .75rem; }}
</style></head><body>
<h1>Ten-breed HOG/SVM error audit</h1>
<p>All {summary['total']} held-out test images were measured; all {summary['errors']} errors are shown below.
Image statistics summarize brightness, contrast, and saturation for visual review.</p>
<h2>Per-class recall</h2>
<table><thead><tr><th>Actual class</th><th>Correct</th><th>Total</th><th>Recall</th></tr></thead>
<tbody>{class_rows}</tbody></table>
<h2>Directed confusions</h2>
<table><thead><tr><th>Actual</th><th>Predicted</th><th>Count</th></tr></thead>
<tbody>{confusion_rows}</tbody></table>
<h1>All misclassified images, grouped by actual → predicted</h1>
{''.join(sections)}
</body></html>"""
    report_path.write_text(document, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--predictions",
        type=Path,
        default=REPO / "results" / "hog_svm" / "test_predictions.csv",
    )
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument(
        "--output", type=Path, default=REPO / "results" / "hog_svm" / "error_analysis"
    )
    args = parser.parse_args()

    predictions = pd.read_csv(args.predictions)
    expected_columns = ["path", "actual", "predicted", "correct"]
    if list(predictions.columns) != expected_columns:
        raise ValueError(f"Prediction columns must be: {', '.join(expected_columns)}")
    if predictions["path"].duplicated().any():
        raise ValueError("Predictions contain duplicate image paths")

    records = []
    for index, row in enumerate(predictions.to_dict("records"), 1):
        image_path = args.images / row["path"]
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")
        records.append({**row, **image_statistics(image_path)})
        if index % 50 == 0:
            print(f"Images measured: {index}/{len(predictions)}", flush=True)

    audit = pd.DataFrame(records)
    by_class = {}
    for label, group in audit.groupby("actual", sort=True):
        correct = int(group["correct"].sum())
        by_class[label] = {
            "correct": correct,
            "total": len(group),
            "recall": correct / len(group),
        }

    confusion = Counter(
        (row.actual, row.predicted)
        for row in audit.itertuples()
        if not row.correct
    )
    summary = {
        "total": len(audit),
        "correct": int(audit["correct"].sum()),
        "errors": int((~audit["correct"]).sum()),
        "per_class": by_class,
        "directed_confusions": [
            {"actual": actual, "predicted": predicted, "count": count}
            for (actual, predicted), count in confusion.most_common()
        ],
        "descriptive_image_statistics": {
            outcome: {
                column: float(group[column].mean())
                for column in ("brightness_mean", "contrast_std", "saturation_mean")
            }
            for outcome, group in audit.groupby(audit["correct"].map({True: "correct", False: "error"}))
        },
    }

    args.output.mkdir(parents=True, exist_ok=True)
    audit.to_csv(args.output / "all_test_images.csv", index=False)
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    report_path = args.output / "errors.html"
    render_html(audit, summary, report_path, args.images)
    print(f"Wrote {args.output / 'all_test_images.csv'}")
    print(f"Wrote {args.output / 'summary.json'}")
    print(f"Open {report_path}")


if __name__ == "__main__":
    main()
