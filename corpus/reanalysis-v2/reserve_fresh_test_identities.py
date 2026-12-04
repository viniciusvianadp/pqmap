"""Reserve identities for fresh query evaluation against the existing gallery."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAIR = ROOT / "pairs-priority-v2"
FRESH = ROOT / "ghidra-analysis-fresh-test"
SEED = "20261129"
QUOTA = 66


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    endpoints = {row["endpoint_id"]: row for row in read_jsonl(PAIR / "endpoints.jsonl")}
    historical = {}
    for split in ("train", "validation", "blind_test"):
        historical[split] = {
            endpoints[row[side]]["canonical_id"]
            for row in read_jsonl(PAIR / f"{split}_pairs.jsonl")
            for side in ("left_endpoint_id", "right_endpoint_id")
        }
    by_binary = defaultdict(set)
    for row in endpoints.values():
        by_binary[row["binary_sha256"]].add(row["canonical_id"])
    training = defaultdict(list)
    gallery = {}
    with (PAIR / "build-group-split-manifest.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["role"] in ("train", "train_and_gallery"):
                training[row["component"]].append(by_binary[row["binary_sha256"]])
            if row["role"] == "train_and_gallery":
                gallery[row["component"]] = row["binary_sha256"]
    fresh = defaultdict(dict)
    with (FRESH / "address-resolved-endpoints-v2.csv").open() as stream:
        for row in csv.DictReader(stream):
            fresh[row["component"]][row["canonical_id"]] = row["binary_sha256"]

    reservations = []
    for component, gallery_hash in sorted(gallery.items()):
        shared_train = set.intersection(*training[component])
        candidates = (fresh[component].keys() & by_binary[gallery_hash]) - historical["validation"]
        ranked = sorted(candidates, key=lambda identity: (
            identity in shared_train,
            hashlib.sha256(f"{SEED}:{identity}".encode()).hexdigest(),
            identity,
        ))
        selected = ranked[:QUOTA]
        if len(selected) != QUOTA:
            raise SystemExit(f"{component}: only {len(selected)} eligible test identities")
        remaining = shared_train - historical["validation"] - set(selected)
        print(component, "reserved", len(selected), "remaining training identities", len(remaining),
              "historical v2 overlap", sum(any(identity in s for s in historical.values()) for identity in selected))
        for identity in selected:
            reservations.append({
                "component": component, "canonical_id": identity,
                "query_binary_sha256": fresh[component][identity],
                "gallery_binary_sha256": gallery_hash,
                **{f"in_v2_{split}": identity in ids for split, ids in historical.items()},
            })
    path = FRESH / "fresh-test-identity-reservation.csv"
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(reservations[0]))
        writer.writeheader()
        writer.writerows(reservations)
    print(hashlib.sha256(path.read_bytes()).hexdigest(), path)


if __name__ == "__main__":
    main()
