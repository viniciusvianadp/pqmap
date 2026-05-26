from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


NONCRYPTO_LIBRARIES = {"zlib", "sqlite", "cjson", "libpng", "libxml2", "libexpat"}

CLASSICAL_PATTERNS = {
    "rsa": re.compile(r"(^|[^a-z0-9])rsa([^a-z0-9]|$)", re.IGNORECASE),
    "dsa": re.compile(r"(^|[^a-z0-9])dsa([^a-z0-9]|$)", re.IGNORECASE),
    "dh": re.compile(r"(^|[^a-z0-9])dh([^a-z0-9]|$)|diffie|ffdh", re.IGNORECASE),
    "ecdsa": re.compile(r"ecdsa", re.IGNORECASE),
    "ecdh": re.compile(r"ecdh", re.IGNORECASE),
    "eddsa": re.compile(r"eddsa|ed25519|ed448", re.IGNORECASE),
}

PQC_KEM_PATTERN = re.compile(r"ml_?kem|kyber|oqs_kem|bike|hqc|frodo|ntru", re.IGNORECASE)
PQC_SIG_PATTERN = re.compile(
    r"ml_?dsa|dilithium|sphincs|slh|oqs_sig|falcon|fn_?dsa|mayo|cross|sigs?",
    re.IGNORECASE,
)

LOW_VALUE_PATTERN = re.compile(
    r"(^|_)(free|cleanup|clear|destroy|init|new|set|get|dup|copy|print|ctrl|method|data)(_expert)?($|_)",
    re.IGNORECASE,
)

GENERIC_OQS_API_PATTERN = re.compile(
    r"^OQS_(KEM|SIG|SIG_STFL)_(keypair|encaps|decaps|sign|verify|sign_with_ctx_str|verify_with_ctx_str)$",
    re.IGNORECASE,
)


def load_metadata(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def classify(meta: dict[str, Any], include_low_value: bool) -> tuple[str | None, str | None]:
    library = str(meta.get("library") or "").lower()
    name = str(meta.get("name") or "")
    canonical_id = str(meta.get("canonical_id") or "")
    text = f"{canonical_id} {name}"

    if not include_low_value and LOW_VALUE_PATTERN.search(name):
        return None, None

    if GENERIC_OQS_API_PATTERN.search(name):
        return None, None

    if library in NONCRYPTO_LIBRARIES:
        return "noncrypto", library

    if PQC_KEM_PATTERN.search(text):
        return "pqc_kem", "pqc_kem_regex"

    if PQC_SIG_PATTERN.search(text):
        return "pqc_signature", "pqc_signature_regex"

    for subtype, pattern in CLASSICAL_PATTERNS.items():
        if pattern.search(text):
            return "classical_pq_vulnerable", subtype

    return None, None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build seed PQ category labels from metadata JSONL.")
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--output", default="labels/pq_categories_seed.json")
    parser.add_argument("--details-output", default="labels/pq_categories_seed_details.jsonl")
    parser.add_argument("--include-low-value", action="store_true", help="Include init/free/get/set helper functions")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_metadata(Path(args.metadata))
    labels: dict[str, str] = {}
    details = []
    conflicts: dict[str, set[str]] = defaultdict(set)

    for meta in rows:
        canonical_id = str(meta.get("canonical_id") or "")
        if not canonical_id:
            continue
        category, reason = classify(meta, include_low_value=args.include_low_value)
        if not category:
            continue
        existing = labels.get(canonical_id)
        if existing and existing != category:
            conflicts[canonical_id].update([existing, category])
            continue
        labels[canonical_id] = category
        details.append(
            {
                "canonical_id": canonical_id,
                "category": category,
                "reason": reason,
                "library": meta.get("library"),
                "name": meta.get("name"),
                "idx": meta.get("idx"),
            }
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        json.dump(dict(sorted(labels.items())), f, indent=2)

    details_output = Path(args.details_output)
    details_output.parent.mkdir(parents=True, exist_ok=True)
    with details_output.open("w", encoding="utf-8") as f:
        for item in details:
            f.write(json.dumps(item) + "\n")

    print(f"Read metadata rows: {len(rows)}")
    print(f"Wrote category labels: {len(labels)} -> {output}")
    print(f"Wrote details: {len(details)} -> {details_output}")
    print("Categories:")
    for category, count in Counter(labels.values()).most_common():
        print(f"  {category}: {count}")
    if conflicts:
        print(f"Conflicts skipped: {len(conflicts)}")


if __name__ == "__main__":
    main()
