#!/usr/bin/env python3
"""Fetch exact existing ablation images from a pinned Stanford Dogs mirror.

The ten-breed manifest has no original image hashes. Matching a unique filename
and breed and verifying the pinned mirror's LFS hash does not prove byte identity
with the images used for the archived experiment. Four-retriever images do have
archived hashes, which this script requires. Four-retriever test-only images are
never requested; images shared with the ten-breed experiment may still be fetched
for that experiment's existing partition.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from PIL import Image


REPO = "maurice-fp/stanford-dogs"
REVISION = "ee102b9a35f00829e65bdad7cda8adcfa185b400"
FOUR_MANIFEST_SHA256 = "d3893d4be1664e40929a0eef5dfcfa149e87b9a8c3acf2b042356bdb50e4bdde"
USER_AGENT = "cv-dog-breed-classification-reproducible-fetch/1.0"
PROVENANCE_FIELDS = (
    "dataset", "split", "breed", "manifest_path", "local_relative_path",
    "source_path", "source_revision", "sha256", "expected_sha256",
    "expected_hash_basis", "size_bytes", "status", "error",
)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe_relative(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if not value or path.is_absolute() or ".." in path.parts or "\\" in value:
        raise ValueError(f"Unsafe relative path: {value!r}")
    return path


def request(url: str, attempts: int, timeout: float):
    last = None
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            return urllib.request.urlopen(req, timeout=timeout)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 401, 403, 404):
                break
            if attempt + 1 < attempts:
                time.sleep(min(2 ** attempt, 4))
    raise RuntimeError(f"Request failed for {url}: {last}") from last


def list_images(folder: str, attempts: int, timeout: float) -> list[dict]:
    encoded = urllib.parse.quote(folder, safe="/")
    url = (f"https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}/"
           f"{encoded}?recursive=true&expand=false&limit=1000")
    files = []
    seen = set()
    while url:
        if url in seen:
            raise RuntimeError("Repeated pagination URL")
        seen.add(url)
        try:
            with request(url, attempts, timeout) as response:
                payload = json.load(response)
                links = response.headers.get("Link", "")
        except RuntimeError as exc:
            if isinstance(exc.__cause__, urllib.error.HTTPError) and exc.__cause__.code == 404:
                print(f"Pinned mirror folder absent: {folder}", flush=True)
                return []  # Missing requested identities become explicit failed rows.
            raise
        if not isinstance(payload, list):
            raise RuntimeError(f"Unexpected tree response for {folder}")
        files.extend(item for item in payload if item.get("type") == "file"
                     and item.get("path", "").lower().endswith((".jpg", ".jpeg")))
        match = re.search(r'<([^>]+)>;\s*rel="next"', links)
        url = match.group(1) if match else None
        if url and not url.startswith("https://huggingface.co/api/datasets/"):
            raise RuntimeError("Unexpected pagination host")
    return files


def verify(path: Path, expected: str, size: int | None = None) -> tuple[str, int]:
    actual_size = path.stat().st_size
    if size is not None and actual_size != size:
        raise ValueError(f"Image size mismatch: {path}")
    sha256 = digest(path)
    if sha256 != expected:
        raise ValueError(f"Image checksum mismatch: {path}")
    with Image.open(path) as image:
        if image.format != "JPEG" or min(image.size) < 32:
            raise ValueError(f"Unexpected image format or dimensions: {path}")
        image.verify()
    return sha256, actual_size


def atomic_copy(source: Path, target: Path):
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".download-", dir=target.parent)
    os.close(fd)
    temporary = Path(temporary)
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".audit-", dir=path.parent)
    os.close(fd)
    temporary = Path(temporary)
    try:
        temporary.write_text(text, encoding="utf-8", newline="\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def fetch_source(source_path: str, records: list[dict], root: Path,
                 attempts: int, timeout: float) -> dict:
    hashes = {r["expected_sha256"] for r in records}
    if len(hashes) != 1:
        raise ValueError(f"Conflicting expected hashes for {source_path}")
    expected = hashes.pop()
    targets = [root / r["local_relative_path"] for r in records]
    sizes = {r["source_size"] for r in records if r.get("source_size") is not None}
    if len(sizes) > 1:
        raise ValueError(f"Conflicting expected sizes for {source_path}")
    expected_size = next(iter(sizes), None)
    existing = None
    for target in targets:
        if target.is_file():
            try:
                sha256, size = verify(target, expected, expected_size)
                existing = target
                break
            except (OSError, ValueError):
                pass  # A fresh atomic download will replace an invalid file.
    downloaded = existing is None
    if downloaded:
        target = targets[0]
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".download-", dir=target.parent)
        os.close(fd)
        temporary = Path(temporary)
        url = (f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/"
               + urllib.parse.quote(source_path, safe="/"))
        try:
            last = None
            for attempt in range(attempts):
                try:
                    with request(url, 1, timeout) as response, temporary.open("wb") as stream:
                        shutil.copyfileobj(response, stream)
                    sha256, size = verify(temporary, expected, expected_size)
                    last = None
                    break
                except (OSError, ValueError, RuntimeError) as exc:
                    last = exc
                    if attempt + 1 < attempts:
                        time.sleep(min(2 ** attempt, 4))
            if last is not None:
                raise last
            os.replace(temporary, target)
            existing = target
        finally:
            temporary.unlink(missing_ok=True)
    for target in targets:
        if target == existing:
            continue
        try:
            verify(target, expected, expected_size)
        except (OSError, ValueError):
            atomic_copy(existing, target)
            verify(target, expected, expected_size)
    return {"sha256": sha256, "size_bytes": size,
            "status": "downloaded" if downloaded else "reused", "error": ""}


def save_audit(root: Path, records: list[dict], summary: dict):
    output = root / "results/backbone_ablation"
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=PROVENANCE_FIELDS, lineterminator="\n",
                            extrasaction="ignore")
    writer.writeheader()
    writer.writerows(records)
    atomic_text(output / "data_provenance.csv", buf.getvalue())
    summary["counts_by_dataset_and_status"] = {
        dataset: dict(Counter(r["status"] for r in records if r["dataset"] == dataset))
        for dataset in sorted({r["dataset"] for r in records})
    }
    summary["updated_utc"] = datetime.now(timezone.utc).isoformat()
    atomic_text(output / "data_provenance.json", json.dumps(summary, indent=2) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--dataset", choices=("both", "ten_breed", "four_retrievers"), default="both")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=45)
    args = parser.parse_args()
    if not 1 <= args.workers <= 4 or args.attempts < 1 or args.timeout <= 0:
        parser.error("Use 1-4 workers, at least one attempt, and a positive timeout")
    root = args.repo_root.resolve()
    records = []
    summary = {
        "source_repository": REPO, "source_revision": REVISION,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "requested_dataset": args.dataset, "network_workers": args.workers,
        "manifest_sha256": {},
        "caveats": [
            "Ten-breed manifest contains no original image hashes. Unique breed+filename mapping and pinned mirror hashes verify mirror identity, not byte identity with the archived ten-breed experiment.",
            "Four-retriever train/validation images are verified against their archived SHA256 hashes. Four-retriever test-only images are not requested.",
            "The studies share image filenames across different partitions. Ten-breed downloads can include files designated four-retriever test; no four-retriever test evaluation is performed here.",
            "The third-party mirror has not been independently reconciled with the official Stanford image archive or split lists.",
        ],
        "complete": False,
    }

    if args.dataset in ("both", "ten_breed"):
        manifest = root / "data/splits.csv"
        summary["manifest_sha256"]["ten_breed"] = digest(manifest)
        with manifest.open(newline="", encoding="utf-8-sig") as stream:
            ten = list(csv.DictReader(stream))
        if len({row["path"] for row in ten}) != len(ten):
            raise ValueError("Duplicate ten-breed manifest paths")
        breeds = sorted({safe_relative(row["path"]).parts[0] for row in ten})
        print(f"Resolving pinned mirror metadata for {len(breeds)} breeds", flush=True)
        tree = []
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(list_images, f"{partition}/{breed}", args.attempts,
                                       args.timeout): (partition, breed)
                       for breed in breeds for partition in ("train", "test")}
            for future in as_completed(futures):
                tree.extend(future.result())
        by_identity = defaultdict(list)
        for item in tree:
            relative = safe_relative(item["path"])
            by_identity[(relative.parts[1], relative.name)].append(item)
        for row in ten:
            path = safe_relative(row["path"])
            candidates = by_identity[(path.parts[0], path.name)]
            record = dict(dataset="ten_breed", split=row["split"], breed=row["breed"],
                          manifest_path=row["path"], local_relative_path=f"data/raw/backbone_ablation/ten_breed/{path}",
                          source_revision=REVISION, status="pending", error="", sha256="", size_bytes="",
                          expected_hash_basis="pinned_mirror_LFS_SHA256; original_image_hash_unavailable")
            if len(candidates) != 1:
                record.update(status="failed", error=f"Expected one pinned mirror source, found {len(candidates)}", source_path="", expected_sha256="")
            else:
                item = candidates[0]
                expected = item.get("lfs", {}).get("oid", "")
                if not re.fullmatch(r"[0-9a-f]{64}", expected):
                    record.update(status="failed", error="Missing pinned mirror LFS SHA256")
                record.update(source_path=item["path"], expected_sha256=expected, source_size=item["size"])
            records.append(record)

    if args.dataset in ("both", "four_retrievers"):
        manifest = root / "experiments/four_retrievers/workspace/iv_m_candidate_split_400.csv"
        summary["manifest_sha256"]["four_retrievers"] = digest(manifest)
        if summary["manifest_sha256"]["four_retrievers"] != FOUR_MANIFEST_SHA256:
            raise ValueError("Four-retriever manifest hash differs from archived protocol")
        with manifest.open(newline="", encoding="utf-8-sig") as stream:
            four = list(csv.DictReader(stream))
        for row in four:
            if row["split"] not in ("train", "validation"):
                continue
            path = safe_relative(row["source_path"])
            if row["revision"] != REVISION or row["partition"] != "train" or path.parts[0] != "train":
                raise ValueError("Four-retriever source revision or partition mismatch")
            records.append(dict(dataset="four_retrievers", split=row["split"], breed=row["breed"],
                                manifest_path=row["source_path"], local_relative_path=f"data/raw/backbone_ablation/four_retrievers/{path}",
                                source_path=row["source_path"], source_revision=REVISION,
                                expected_sha256=row["sha256"], expected_hash_basis="archived_manifest_SHA256",
                                status="pending", error="", sha256="", size_bytes=""))

    jobs = defaultdict(list)
    for record in records:
        if record["status"] == "pending":
            jobs[record["source_path"]].append(record)
    summary["requested_manifest_rows"] = len(records)
    summary["unique_source_files"] = len(jobs)
    save_audit(root, records, summary)
    print(f"Requested {len(records)} manifest rows, {len(jobs)} unique sources, "
          f"{sum(r['status'] == 'failed' for r in records)} mapping failures", flush=True)
    completed = 0
    # Finish the smaller validation-only study first on a fresh acquisition.
    ordered_jobs = sorted(jobs.items(), key=lambda item: not any(
        record["dataset"] == "four_retrievers" for record in item[1]
    ))
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(fetch_source, source, grouped, root, args.attempts,
                                   args.timeout): grouped for source, grouped in ordered_jobs}
        for future in as_completed(futures):
            grouped = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
                print(f"FAILED {grouped[0]['source_path']}: {exc}", flush=True)
            for record in grouped:
                record.update(result)
            completed += 1
            if completed % 50 == 0 or completed == len(jobs):
                failures = sum(r["status"] == "failed" for r in records)
                print(f"Sources completed: {completed}/{len(jobs)}; failed manifest rows: {failures}", flush=True)
                save_audit(root, records, summary)
    summary["complete"] = all(r["status"] in ("downloaded", "reused") for r in records)
    summary["finished_utc"] = datetime.now(timezone.utc).isoformat()
    save_audit(root, records, summary)
    print(json.dumps(summary["counts_by_dataset_and_status"], indent=2), flush=True)
    if not summary["complete"]:
        print("Acquisition incomplete. No manifest rows were silently dropped; inspect data_provenance.csv.", file=sys.stderr)
        return 1
    print("All requested images verified. Provenance saved under results/backbone_ablation/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
