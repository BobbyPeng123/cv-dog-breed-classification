#!/usr/bin/env python3
"""Acquire the fixed backbone-ablation inputs, or verify them entirely offline.

The primary mirror's documented missing ten-breed identities may be recovered
from the pinned alternate mirror. Network errors, checksum failures, ambiguous
identity matches, changed manifests, and incomplete provenance are never treated
as recoverable primary mapping failures. Verification reports duplicate images
without modifying either split or dropping any image.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[1]
TEN_SHA256 = "3caa3a3bd1a2ef7463d2ae45e5401d1be1f30510b2060c9ed98fb18eeadbfd8a"
FOUR_SHA256 = "d3893d4be1664e40929a0eef5dfcfa149e87b9a8c3acf2b042356bdb50e4bdde"
PRIMARY_REPOSITORY = "maurice-fp/stanford-dogs"
PRIMARY_REVISION = "ee102b9a35f00829e65bdad7cda8adcfa185b400"
ALTERNATE_REPOSITORY = "ksaml/Stanford_dogs"
ALTERNATE_REVISION = "ba7ca26018707ce23888317f1e312a02882307e2"
MISSING_MAPPING_ERROR = "Expected one pinned mirror source, found 0"
SUCCESS = {"downloaded", "reused"}


def require(condition: bool, message: str):
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def relative(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    require(bool(value) and not path.is_absolute() and ".." not in path.parts
            and "\\" not in value, f"Unsafe relative path: {value!r}")
    return path


def expected_inputs(root: Path) -> tuple[dict, dict]:
    paths = {
        "ten_breed": root / "data/splits.csv",
        "four_retrievers": root / "experiments/four_retrievers/workspace/iv_m_candidate_split_400.csv",
    }
    required_hashes = {"ten_breed": TEN_SHA256, "four_retrievers": FOUR_SHA256}
    actual_hashes = {name: sha256(path) for name, path in paths.items()}
    require(actual_hashes == required_hashes, "Source split manifest SHA256 differs from the fixed protocol")
    ten = read_csv(paths["ten_breed"])
    four = read_csv(paths["four_retrievers"])
    require(len(ten) == 1724 and len(four) == 400, "Unexpected original manifest dimensions")
    expected = {}
    for dataset, rows, identity_field in (
        ("ten_breed", ten, "path"),
        ("four_retrievers", [r for r in four if r["split"] in ("train", "validation")], "source_path"),
    ):
        for row in rows:
            identity = str(relative(row[identity_field]))
            key = (dataset, identity)
            require(key not in expected, f"Repeated manifest identity: {key}")
            expected[key] = {
                "dataset": dataset, "manifest_path": identity,
                "split": row["split"], "breed": row["breed"],
                "local_relative_path": f"data/raw/backbone_ablation/{dataset}/{identity}",
                "archived_sha256": row.get("sha256"),
            }
    require(Counter(key[0] for key in expected) == {"ten_breed": 1724, "four_retrievers": 320},
            "Unexpected required image count")
    return expected, actual_hashes


def check_primary(root: Path, expected: dict) -> tuple[dict, set, dict]:
    folder = root / "results/backbone_ablation"
    meta = json.loads((folder / "data_provenance.json").read_text())
    require(meta.get("source_repository") == PRIMARY_REPOSITORY
            and meta.get("source_revision") == PRIMARY_REVISION, "Primary source is not pinned as expected")
    require(meta.get("manifest_sha256") == {"ten_breed": TEN_SHA256, "four_retrievers": FOUR_SHA256},
            "Primary provenance refers to different manifests")
    primary = {}
    missing = set()
    for row in read_csv(folder / "data_provenance.csv"):
        key = (row["dataset"], row["manifest_path"])
        require(key in expected and key not in primary, f"Unexpected or repeated primary identity: {key}")
        entry = expected[key]
        require(all(row[field] == entry[field] for field in ("split", "breed", "local_relative_path")),
                f"Primary identity metadata mismatch: {key}")
        require(row["source_revision"] == PRIMARY_REVISION, f"Primary revision mismatch: {key}")
        if row["status"] == "failed":
            require(key[0] == "ten_breed" and row["error"] == MISSING_MAPPING_ERROR
                    and not row["source_path"] and not row["expected_sha256"] and not row["sha256"],
                    f"Primary failure is not an unambiguous absent ten-breed mapping: {key}: {row['error']}")
            missing.add(key)
        else:
            require(row["status"] in SUCCESS and not row["error"], f"Incomplete or failed primary input: {key}")
            require(re.fullmatch(r"[0-9a-f]{64}", row["sha256"]) is not None
                    and row["sha256"] == row["expected_sha256"], f"Invalid primary digest: {key}")
            source = relative(row["source_path"])
            identity = relative(key[1])
            require(source.name == identity.name, f"Primary filename mismatch: {key}")
            if key[0] == "four_retrievers":
                require(str(source) == key[1] and row["sha256"] == entry["archived_sha256"],
                        f"Four-retriever archived image identity mismatch: {key}")
            else:
                require(len(source.parts) >= 3 and source.parts[0] in ("train", "test")
                        and source.parts[1] == identity.parts[0], f"Primary breed identity mismatch: {key}")
        primary[key] = row
    require(set(primary) == set(expected), "Primary provenance does not cover every required manifest identity")
    require(meta.get("complete") is (not missing), "Primary completion metadata disagrees with its records")
    return primary, missing, meta


def check_alternate(root: Path, missing: set, expected: dict) -> dict:
    if not missing:
        return {}
    folder = root / "results/backbone_ablation"
    meta = json.loads((folder / "alternate_data_provenance.json").read_text())
    require(meta.get("source_repository") == ALTERNATE_REPOSITORY
            and meta.get("source_revision") == ALTERNATE_REVISION
            and meta.get("manifest_sha256") == TEN_SHA256, "Alternate source or manifest is not pinned as expected")
    require(meta.get("overlap_hash_mismatches") == []
            and meta.get("overlap_hashes_identical") == meta.get("overlap_hashes_compared"),
            "Cross-mirror hash verification failed")
    alternate = {}
    for row in read_csv(folder / "alternate_data_provenance.csv"):
        key = (row["dataset"], row["manifest_path"])
        require(key in missing and key not in alternate, f"Unexpected or repeated alternate identity: {key}")
        require(row["split"] == expected[key]["split"] and row["breed"] == expected[key]["breed"],
                f"Alternate identity metadata mismatch: {key}")
        require(row["source_repository"] == ALTERNATE_REPOSITORY
                and row["source_revision"] == ALTERNATE_REVISION
                and row["source_path"] == "Images/" + key[1], f"Alternate source identity mismatch: {key}")
        require(row["status"] in ("downloaded", "reused_verified")
                and re.fullmatch(r"[0-9a-f]{64}", row["sha256"]) is not None,
                f"Alternate input is not hash-verified: {key}")
        alternate[key] = row
    require(set(alternate) == missing, "Alternate provenance does not exactly cover primary missing identities")
    require(meta.get("recovered_exact_manifest_identities") == len(alternate),
            "Alternate completion metadata disagrees with its records")
    return alternate


def verify(root: Path) -> dict:
    expected, manifest_hashes = expected_inputs(root)
    primary, missing, _ = check_primary(root, expected)
    alternate = check_alternate(root, missing, expected)
    groups = {name: defaultdict(list) for name in ("ten_breed", "four_retrievers")}
    verified_counts = Counter()
    for key, entry in expected.items():
        evidence = alternate[key] if key in missing else primary[key]
        path = root / entry["local_relative_path"]
        require(path.is_file(), f"Required image is missing: {path}")
        actual = sha256(path)
        require(actual == evidence["sha256"], f"Image hash differs from provenance: {path}")
        require(path.stat().st_size == int(evidence["size_bytes"]), f"Image size differs from provenance: {path}")
        if key[0] == "four_retrievers":
            require(actual == entry["archived_sha256"], f"Image differs from archived four-retriever manifest: {path}")
        groups[key[0]][actual].append({field: entry[field] for field in ("manifest_path", "breed", "split")})
        verified_counts[key[0]] += 1
    duplicate_groups = {
        dataset: [{"sha256": digest, "cross_split": len({r["split"] for r in rows}) > 1,
                   "rows": rows}
                  for digest, rows in sorted(by_hash.items()) if len(rows) > 1]
        for dataset, by_hash in groups.items()
    }
    provenance_files = ["data_provenance.csv", "data_provenance.json"]
    if missing:
        provenance_files += ["alternate_data_provenance.csv", "alternate_data_provenance.json"]
    folder = root / "results/backbone_ablation"
    return {
        "complete": True, "scope": "Input identity and byte integrity; no model training or evaluation",
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": manifest_hashes,
        "provenance_sha256": {name: sha256(folder / name) for name in provenance_files},
        "verified_counts": dict(verified_counts), "verified_total": sum(verified_counts.values()),
        "primary_verified_count": len(expected) - len(missing),
        "alternate_verified_count": len(missing),
        "primary_missing_records_retained": len(missing),
        "unique_image_hashes": {dataset: len(by_hash) for dataset, by_hash in groups.items()},
        "duplicate_hash_groups": duplicate_groups,
        "cross_study_shared_hash_count": len(set(groups["ten_breed"]) & set(groups["four_retrievers"])),
        "images_dropped": 0,
        "caveats": [
            "The ten-breed manifest has no archived image hashes; mirror provenance does not prove byte identity with the historical team's inputs.",
            "Four-retriever train/validation images match archived hashes. Four-retriever test-only files were not required; overlapping files may exist in the ten-breed inputs.",
            "Duplicate hashes are reported without dropping images or changing partitions. A cross-split duplicate requires explicit handling in evaluation, independently of successful acquisition.",
            "The studies share images across different partitions and are not independent external evaluations.",
        ],
    }


def atomic_report(path: Path, report: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".verification-", dir=path.parent)
    os.close(fd)
    temporary = Path(temporary)
    try:
        temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="No network or downloads; verify local files and provenance only")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    args = parser.parse_args()
    output = ROOT / "results/backbone_ablation/data_verification.json"
    try:
        expected, _ = expected_inputs(ROOT)
        if not args.verify_only:
            # A metadata/network exception may leave an earlier audit in place.
            # Never let that old audit excuse the new subprocess's exit code.
            audit_paths = [ROOT / "results/backbone_ablation" / name
                           for name in ("data_provenance.csv", "data_provenance.json")]
            before = {path: path.stat().st_mtime_ns if path.exists() else None
                      for path in audit_paths}
            command = [sys.executable, str(ROOT / "scripts/fetch_ablation_images.py"),
                       "--dataset", "both", "--workers", str(args.workers)]
            completed = subprocess.run(command, cwd=ROOT, check=False)
            require(completed.returncode in (0, 1), f"Primary downloader failed with exit {completed.returncode}")
            require(all(path.exists() and path.stat().st_mtime_ns != before[path]
                        for path in audit_paths), "Primary downloader did not produce fresh provenance; refusing stale failure records")
            _, missing, primary_meta = check_primary(ROOT, expected)
            require(bool(primary_meta.get("finished_utc")), "Primary downloader did not finish its acquisition audit")
            require((completed.returncode == 1) == bool(missing),
                    "Primary downloader exit status does not match permitted mapping failures")
            if missing:
                subprocess.run([sys.executable, str(ROOT / "scripts/fetch_ablation_missing.py"),
                                "--workers", str(args.workers)], cwd=ROOT, check=True)
        report = verify(ROOT)
        atomic_report(output, report)
        print(json.dumps({key: report[key] for key in (
            "complete", "verified_counts", "verified_total", "unique_image_hashes",
            "duplicate_hash_groups", "cross_study_shared_hash_count", "images_dropped")}, indent=2))
        print(f"Saved verification: {output}")
        return 0
    except (ValueError, OSError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        atomic_report(output, {"complete": False, "verified_utc": datetime.now(timezone.utc).isoformat(),
                               "error": f"{type(exc).__name__}: {exc}", "verify_only": args.verify_only})
        print(f"Data preparation/verification failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
