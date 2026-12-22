"""Fetch a bounded, reproducible TinyStories sample without downloading the entire corpus."""
import argparse
import hashlib
import json
from pathlib import Path

DATASET = "roneneldan/TinyStories"
LICENSE = "CDLA-Sharing-1.0"


def collect(rows, count, seen):
    """Normalize each story to one line and reject exact duplicates across splits."""
    documents = []
    for row in rows:
        text = " ".join(row["text"].split())
        if not text or text in seen:
            continue
        seen.add(text)
        documents.append(text)
        if len(documents) == count:
            return documents
    raise ValueError(f"Dataset exhausted: got {len(documents)} of {count} unique documents")


def write_splits(train_rows, validation_rows, output, train_count, validation_count, revision):
    seen = set()
    # Preserve the publisher's official validation split and keep it out of training.
    validation = collect(validation_rows, validation_count, seen)
    train = collect(train_rows, train_count, seen)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"dataset": DATASET, "source": f"https://huggingface.co/datasets/{DATASET}",
                "license": LICENSE, "revision": revision, "selection": "first unique records in official splits",
                "normalization": "collapse whitespace; exact deduplicate across selected splits", "files": {}}
    for name, docs in [("train", train), ("validation", validation)]:
        contents = ("\n".join(docs) + "\n").encode("utf-8")
        file = output / f"{name}.txt"
        file.write_bytes(contents)
        manifest["files"][file.name] = {"documents": len(docs), "bytes": len(contents),
                                         "sha256": hashlib.sha256(contents).hexdigest()}
    (output / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--train", type=int, default=2000)
    parser.add_argument("--validation", type=int, default=200)
    parser.add_argument("--revision", default="main", help="Hugging Face source revision; resolved to a commit")
    args = parser.parse_args()
    if args.train < 10 or args.validation < 1:
        parser.error("At least 10 training and 1 validation documents are required")
    from datasets import load_dataset
    from huggingface_hub import HfApi
    revision = HfApi().dataset_info(DATASET, revision=args.revision).sha
    if not revision:
        raise RuntimeError("Unable to resolve dataset revision")
    train = load_dataset(DATASET, split="train", streaming=True, revision=revision)
    val = load_dataset(DATASET, split="validation", streaming=True, revision=revision)
    write_splits(train, val, args.output, args.train, args.validation, revision)


if __name__ == "__main__":
    main()
