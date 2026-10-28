import csv
import hashlib
import io
import random
import sys
from pathlib import Path

from huggingface_hub import HfApi, RepoFile, hf_hub_download
from huggingface_hub.errors import RemoteEntryNotFoundError
from PIL import Image

REPO = "maurice-fp/stanford-dogs"
REV = "ee102b9a35f00829e65bdad7cda8adcfa185b400"
BREEDS = (
    "n02099267-flat-coated_retriever",
    "n02099429-curly-coated_retriever",
    "n02099601-golden_retriever",
    "n02099712-Labrador_retriever",
)


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def save_checked(path, content):
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise RuntimeError("Existing file differs: " + str(path))
    else:
        path.write_text(content, encoding="utf-8", newline="\n")


def csv_output(fields, rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer, fieldnames=fields, lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def main(data, work):
    api = HfApi(token=False)
    info = api.dataset_info(
        REPO, revision=REV, token=False
    )
    if info.sha != REV:
        raise RuntimeError("Revision mismatch")

    selected = []
    skipped = []
    hashes = set()

    for breed in BREEDS:
        for partition, target in (("train", 80), ("test", 20)):
            folder = f"{partition}/{breed}"
            candidates = sorted(
                item.path
                for item in api.list_repo_tree(
                    REPO,
                    path_in_repo=folder,
                    repo_type="dataset",
                    revision=REV,
                    recursive=True,
                    token=False,
                )
                if isinstance(item, RepoFile)
                and item.path.startswith(folder + "/")
                and item.path.lower().endswith((".jpg", ".jpeg"))
            )

            seed = int.from_bytes(
                hashlib.sha256(
                    f"566:{breed}:{partition}".encode()
                ).digest()[:8], "big"
            )
            random.Random(seed).shuffle(candidates)

            accepted = 0
            missing = 0

            for name in candidates:
                if accepted == target:
                    break

                path = data / name

                if not path.is_file():
                    try:
                        path = Path(hf_hub_download(
                            repo_id=REPO,
                            filename=name,
                            repo_type="dataset",
                            revision=REV,
                            local_dir=data,
                            token=False,
                        ))
                    except RemoteEntryNotFoundError:
                        missing += 1
                        skipped.append({
                            "path": name,
                            "reason": "HTTP 404",
                        })
                        print("Unavailable:", name, flush=True)
                        if missing > 10:
                            raise RuntimeError(
                                "Excessive missing files: " + folder
                            )
                        continue

                with Image.open(path) as image:
                    if image.format != "JPEG" or min(image.size) < 32:
                        raise RuntimeError("Invalid image: " + name)
                    image.verify()

                digest = checksum(path)

                if digest in hashes:
                    skipped.append({
                        "path": name,
                        "reason": "Duplicate bytes",
                    })
                    continue

                hashes.add(digest)

                split = (
                    "test" if partition == "test"
                    else "train" if accepted < 64
                    else "validation"
                )

                selected.append({
                    "split": split,
                    "breed": breed,
                    "source_path": name,
                    "sha256": digest,
                    "revision": REV,
                    "partition": partition,
                })
                accepted += 1

                if len(selected) % 32 == 0:
                    print(
                        f"Validated: {len(selected)}/400",
                        flush=True
                    )

            if accepted != target:
                raise RuntimeError(
                    "Insufficient verified images: " + folder
                )

            print(
                f"{breed} {partition}: "
                f"{accepted} verified, {missing} unavailable",
                flush=True,
            )

    if len(selected) != 400 or len(hashes) != 400:
        raise RuntimeError("Final sample check failed")

    fields = [
        "split", "breed", "source_path",
        "sha256", "revision", "partition"
    ]
    manifest = csv_output(fields, selected)
    if hashlib.sha256(manifest.encode("utf-8")).hexdigest() != (
        "d3893d4be1664e40929a0eef5dfcfa149e87"
        "b9a8c3acf2b042356bdb50e4bdde"
    ):
        raise RuntimeError(
            "Recreated manifest differs; no results saved"
        )
    audit = csv_output(["path", "reason"], skipped)

    counts = {
        split: sum(row["split"] == split for row in selected)
        for split in ("train", "validation", "test")
    }

    if counts != {
        "train": 256, "validation": 64, "test": 80
    }:
        raise RuntimeError("Partition size mismatch")

    summary = (
        f"Repository: https://huggingface.co/datasets/{REPO}\n"
        f"Revision: {REV}\n"
        "Partition source: third-party mirror\n"
        "Stanford split lists: not independently confirmed\n"
        "Seed: 566\n"
        f"Training images: {counts['train']}\n"
        f"Validation images: {counts['validation']}\n"
        f"Test images: {counts['test']}\n"
        f"Skipped entries: {len(skipped)}\n"
        f"Manifest SHA256: "
        f"{hashlib.sha256(manifest.encode()).hexdigest()}\n"
        "Model training: not performed\n"
    )

    save_checked(work / "iv_m_candidate_split_400.csv", manifest)
    save_checked(work / "iv_m_unavailable_400.csv", audit)
    save_checked(work / "iv_m_dataset_report_400.txt", summary)

    print("DATASET CHECK COMPLETE")
    print(summary)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))