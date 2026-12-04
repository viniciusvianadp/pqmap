#!/usr/bin/env python3
"""Tokenize only the frozen train and validation splits for reanalysis v2.

The blind-test split is deliberately not read or tokenized by this utility.
Output datasets follow the column schema consumed by ``Training.data``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def tokenizer_fingerprint(path: Path) -> dict[str, str]:
    files = {}
    for item in sorted(path.iterdir()):
        if item.is_file() and item.name not in {"tokenizer.json"}:
            # Hash all small tokenizer/config assets; tokenizer.json can be
            # large, but hashing it is still useful and fast enough here.
            files[item.name] = digest(item)
    return files


def tokenize_split(rows: list[dict[str, Any]], endpoint_by_id: dict[str, dict[str, Any]],
                   tokenizer: Any, max_length: int, batch_size: int):
    from datasets import Dataset

    records: list[dict[str, Any]] = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        codes = []
        for pair in batch:
            try:
                left = endpoint_by_id[str(pair["left_endpoint_id"])]
                right = endpoint_by_id[str(pair["right_endpoint_id"])]
            except KeyError as exc:
                raise ValueError(f"Pair references an unknown endpoint: {exc}") from exc
            code_left = str(left.get("decompiled_code") or "").strip()
            code_right = str(right.get("decompiled_code") or "").strip()
            if not code_left or not code_right:
                raise ValueError(f"Empty pseudocode in pair at row {start}")
            codes.extend((code_left, code_right))

        encoded = tokenizer(codes, padding="max_length", truncation=True,
                            max_length=max_length)
        for offset, pair in enumerate(batch):
            i, j = offset * 2, offset * 2 + 1
            records.append({
                "input_ids1": encoded["input_ids"][i],
                "attention_mask1": encoded["attention_mask"][i],
                "input_ids2": encoded["input_ids"][j],
                "attention_mask2": encoded["attention_mask"][j],
                "score": float(pair["label"]),
                "left_endpoint_id": str(pair["left_endpoint_id"]),
                "right_endpoint_id": str(pair["right_endpoint_id"]),
                "canonical_id": str(pair.get("canonical_id") or ""),
                "family": str(pair["family"]),
                "component": str(pair.get("component") or ""),
                "reason": str(pair.get("reason") or ""),
            })
        print(f"Tokenized {min(start + len(batch), len(rows))}/{len(rows)} pairs", flush=True)
    return Dataset.from_list(records)


def run(args: argparse.Namespace) -> None:
    source = args.dataset.resolve()
    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {output}")
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Verify the source files against the frozen pair-set manifest.
    endpoint_path = source / "endpoints.jsonl"
    if digest(endpoint_path) != manifest["endpoint_catalog_sha256"]:
        raise SystemExit("Endpoint catalog hash mismatch; refusing to tokenize")
    split_rows: dict[str, list[dict[str, Any]]] = {}
    for split in ("train", "validation"):
        pair_path = source / f"{split}_pairs.jsonl"
        expected = manifest["splits"][split]["pair_jsonl_sha256"]
        if digest(pair_path) != expected:
            raise SystemExit(f"{split} pair hash mismatch; refusing to tokenize")
        split_rows[split] = read_jsonl(pair_path)

    endpoints = read_jsonl(endpoint_path)
    endpoint_by_id = {str(row["endpoint_id"]): row for row in endpoints}
    if len(endpoint_by_id) != len(endpoints):
        raise SystemExit("Duplicate endpoint IDs in frozen endpoint catalog")

    from transformers import AutoTokenizer
    tokenizer_path = args.tokenizer.resolve()
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            str(tokenizer_path), trust_remote_code=True, local_files_only=True,
            fix_mistral_regex=True,
        )
    except TypeError:
        tokenizer = AutoTokenizer.from_pretrained(
            str(tokenizer_path), trust_remote_code=True, local_files_only=True,
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as tmp:
        stage = Path(tmp) / "tokenized"
        stage.mkdir()
        split_manifest: dict[str, Any] = {}
        for split in ("train", "validation"):
            dataset = tokenize_split(split_rows[split], endpoint_by_id, tokenizer,
                                     args.max_length, args.tokenize_batch_size)
            destination = stage / split
            dataset.save_to_disk(str(destination))
            split_manifest[split] = {
                "pairs": len(split_rows[split]),
                "positives": sum(int(row["label"]) == 1 for row in split_rows[split]),
                "negatives": sum(int(row["label"]) == 0 for row in split_rows[split]),
                "columns": dataset.column_names,
                "saved_dataset": split,
            }

        result = {
            "source_dataset": str(source),
            "source_manifest_sha256": digest(manifest_path),
            "source_endpoint_catalog_sha256": digest(endpoint_path),
            "source_pair_sha256": {
                split: digest(source / f"{split}_pairs.jsonl")
                for split in ("train", "validation")
            },
            "blind_test_policy": "blind_test_pairs.jsonl was not read or tokenized",
            "tokenizer_path": str(tokenizer_path),
            "tokenizer_file_sha256": tokenizer_fingerprint(tokenizer_path),
            "max_length": args.max_length,
            "tokenize_batch_size": args.tokenize_batch_size,
            "splits": split_manifest,
        }
        (stage / "manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    print(json.dumps(result, indent=2))
    print(f"Tokenized train and validation saved to: {output}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Frozen pairs-priority-v2 directory")
    parser.add_argument("tokenizer", type=Path, help="Local tokenizer directory")
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--tokenize-batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.max_length < 1 or args.tokenize_batch_size < 1:
        parser.error("max length and tokenization batch size must be positive")
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
