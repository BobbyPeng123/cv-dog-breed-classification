"""Recover exact ten-breed identities absent from the primary pinned mirror.

Only rows with no primary source mapping are fetched. Existing images are never
replaced unless their bytes already match the pinned fallback mirror. This does
not establish identity with the historical team's un-hashed original images.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import io
import json
import time
import urllib.request
from pathlib import Path

from PIL import Image


REPO = Path(__file__).resolve().parents[1]
SOURCE_REPO = "ksaml/Stanford_dogs"
SOURCE_REVISION = "ba7ca26018707ce23888317f1e312a02882307e2"
EXPECTED_MANIFEST = "3caa3a3bd1a2ef7463d2ae45e5401d1be1f30510b2060c9ed98fb18eeadbfd8a"


def read_url(url: str) -> bytes:
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=45) as response:
                return response.read()
        except Exception:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)
    raise AssertionError("Unreachable")


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary-provenance", type=Path,
                        default=REPO / "results/backbone_ablation/data_provenance.csv")
    parser.add_argument("--images", type=Path,
                        default=REPO / "data/raw/backbone_ablation/ten_breed")
    parser.add_argument("--output", type=Path,
                        default=REPO / "results/backbone_ablation")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    manifest_bytes = (REPO / "data/splits.csv").read_bytes()
    if digest(manifest_bytes) != EXPECTED_MANIFEST:
        raise ValueError("Unexpected ten-breed split; refusing changed identities")
    manifest = {row["path"]: row for row in
                csv.DictReader(io.StringIO(manifest_bytes.decode("utf-8")))}
    with args.primary_provenance.open(newline="") as handle:
        primary = [r for r in csv.DictReader(handle) if r["dataset"] == "ten_breed"]
    missing = [r for r in primary if not r["source_path"]]
    if not missing:
        raise ValueError("No primary-mirror mapping failures to recover")
    folders = sorted({Path(r["manifest_path"]).parts[0] for r in missing})
    entries = {}
    for folder in folders:
        url = (f"https://huggingface.co/api/datasets/{SOURCE_REPO}/tree/"
               f"{SOURCE_REVISION}/Images/{folder}?recursive=true&limit=1000")
        tree = json.loads(read_url(url))
        if len(tree) >= 1000:
            raise ValueError("Unexpected paginated tree; refusing incomplete metadata")
        entries.update({row["path"]: row for row in tree if row["type"] == "file"})

    overlaps = []
    for row in primary:
        entry = entries.get("Images/" + row["manifest_path"])
        if row["source_path"] and entry and row["expected_sha256"]:
            actual = entry.get("lfs", {}).get("oid")
            if not actual:
                raise ValueError("Fallback metadata lacks LFS SHA256")
            overlaps.append({"manifest_path": row["manifest_path"],
                             "primary_sha256": row["expected_sha256"],
                             "fallback_sha256": actual,
                             "equal": row["expected_sha256"] == actual})

    def fetch(row: dict) -> dict:
        relative = row["manifest_path"]
        parts = Path(relative).parts
        if relative not in manifest or len(parts) != 2 or ".." in parts:
            raise ValueError("Invalid manifest identity")
        entry = entries.get("Images/" + relative)
        if entry is None or not entry.get("lfs", {}).get("oid"):
            raise ValueError("Fallback does not contain a hash-verified exact identity: " + relative)
        expected = entry["lfs"]["oid"]
        url = (f"https://huggingface.co/datasets/{SOURCE_REPO}/resolve/"
               f"{SOURCE_REVISION}/{entry['path']}")
        destination = args.images / relative
        if destination.exists():
            content = destination.read_bytes()
            status = "reused_verified"
        else:
            content = read_url(url)
            status = "downloaded"
        if digest(content) != expected or len(content) != entry["size"]:
            raise ValueError("Image hash/size mismatch: " + relative)
        with Image.open(io.BytesIO(content)) as image:
            image.verify()
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(destination.suffix + ".part")
            temporary.write_bytes(content)
            temporary.replace(destination)
        return {"dataset": "ten_breed", "split": manifest[relative]["split"],
                "breed": manifest[relative]["breed"], "manifest_path": relative,
                "source_repository": SOURCE_REPO, "source_revision": SOURCE_REVISION,
                "source_path": entry["path"], "source_url": url,
                "sha256": expected, "expected_hash_basis": "pinned_fallback_mirror_LFS_SHA256",
                "size_bytes": len(content), "status": status}

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, row in enumerate(pool.map(fetch, missing), 1):
            results.append(row)
            if index % 24 == 0 or index == len(missing):
                print(f"Fallback image recovery: {index}/{len(missing)}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "alternate_data_provenance.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    report = {
        "source_repository": SOURCE_REPO,
        "source_revision": SOURCE_REVISION,
        "manifest_sha256": EXPECTED_MANIFEST,
        "recovered_exact_manifest_identities": len(results),
        "overlap_hashes_compared": len(overlaps),
        "overlap_hashes_identical": sum(r["equal"] for r in overlaps),
        "overlap_hash_mismatches": [r for r in overlaps if not r["equal"]],
        "note": "Both sources are third-party mirrors. The historical ten-breed run has no original image hashes; exact identity to its bytes cannot be established.",
    }
    (args.output / "alternate_data_provenance.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
