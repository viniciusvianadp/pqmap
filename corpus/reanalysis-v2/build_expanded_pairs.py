"""Build the expanded run from the frozen validation and fresh test reservation."""
import csv
import hashlib
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from DatasetBuilder.build_pairs import anonymize_identifiers

OLD = ROOT / "pairs-priority-v2"
FRESH = ROOT / "ghidra-analysis-fresh-test"
OUT = ROOT / "pairs-expanded-v3"
SEED = "20261129"
TRAIN_CAP = 500


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def order(*values):
    return hashlib.sha256(":".join((SEED, *values)).encode()).hexdigest()


def build_pairs(left, right, identities, split):
    pairs = []
    for identity in identities:
        query = left[identity]
        negatives = [candidate for name, candidate in right.items()
                     if name in identities and name != identity
                     and candidate["hashopcodes"] != query["hashopcodes"]]
        near = [candidate for candidate in negatives
                if abs(candidate["size"] - query["size"]) <= max(query["size"], 1) / 4]
        if not negatives:
            raise ValueError(f"No eligible negative for {split}/{identity}")
        negative = min(near or negatives,
                       key=lambda row: order(split, identity, row["endpoint_id"]))
        for label, ref in ((1, right[identity]), (0, negative)):
            pairs.append(dict(left_endpoint_id=query["endpoint_id"],
                              right_endpoint_id=ref["endpoint_id"], label=label,
                              canonical_id=identity if label else "",
                              family=query["family"], component=query["component"],
                              reason="shared_symbol" if label else "different_symbol_same_component"))
    return pairs


def main():
    if OUT.exists():
        raise SystemExit(f"Output already exists: {OUT}")
    old_catalog = OLD / "endpoints.jsonl"
    validation_path = OLD / "validation_pairs.jsonl"
    groups_path = OLD / "build-group-split-manifest.csv"
    inventory = FRESH / "address-resolved-endpoints-v2.csv"
    reservation = FRESH / "fresh-test-identity-reservation.csv"
    manifest_path = FRESH / "analysis-manifest-v2.csv"
    exports = {row["binary_sha256"]: Path(row["output_json"]).resolve().relative_to(ROOT).as_posix()
               for row in rows(manifest_path)}
    endpoints = jsonl(old_catalog)
    for row in rows(inventory):
        identity = row["canonical_id"]
        address = row["ghidra_address"]
        binary = row["binary_sha256"]
        row.update(endpoint_id=hashlib.sha256(f"{binary}:{address}:{identity}".encode()).hexdigest()[:24],
                   address=address, name=row["symbol_name"], size=int(row["size"]),
                   bb_num=int(row["bb_num"]), export=exports[binary],
                   decompiled_code=anonymize_identifiers(row["decompiled_code"], "function_names"))
        endpoints.append(row)
    lookup = {row["endpoint_id"]: row for row in endpoints}
    by_binary = defaultdict(dict)
    for row in endpoints:
        by_binary[row["binary_sha256"]][row["canonical_id"]] = row

    splits = {"train": [], "validation": jsonl(validation_path), "blind_test": []}
    reserved = defaultdict(set)
    query_hashes = defaultdict(set)
    gallery = {}
    training = {}
    for row in rows(reservation):
        component = row["component"]
        reserved[component].add(row["canonical_id"])
        query_hashes[component].add(row["query_binary_sha256"])
        gallery[component] = row["gallery_binary_sha256"]
    for row in rows(groups_path):
        if row["role"] == "train":
            training[row["component"]] = row["binary_sha256"]

    def identities(pairs):
        return {lookup[row[side]]["canonical_id"] for row in pairs
                for side in ("left_endpoint_id", "right_endpoint_id")}

    validation_ids = identities(splits["validation"])
    for component, gallery_hash in sorted(gallery.items()):
        ref = by_binary[gallery_hash]
        other = by_binary[training[component]]
        query_hash, = query_hashes[component]
        query = by_binary[query_hash]
        available = (other.keys() & ref.keys()) - reserved[component] - validation_ids
        selected = set(sorted(available, key=lambda name: (order("train", name), name))[:TRAIN_CAP])
        splits["train"].extend(build_pairs(other, ref, selected, "train"))
        splits["blind_test"].extend(build_pairs(query, ref, reserved[component], "blind_test"))
        print(component, len(selected) * 2, len(reserved[component]) * 2)

    seen = set()
    for split, pairs in splits.items():
        ids = identities(pairs)
        if seen & ids:
            raise ValueError(f"Identity overlap in {split}")
        seen |= ids
        keys = {(r["left_endpoint_id"], r["right_endpoint_id"]) for r in pairs}
        if len(keys) != len(pairs):
            raise ValueError(f"Duplicate pairs in {split}")
        if split != "validation":
            pairs.sort(key=lambda r: order(split, r["left_endpoint_id"], r["right_endpoint_id"]))

    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        stage = Path(temp) / OUT.name
        stage.mkdir()
        catalog = stage / "endpoints.jsonl"
        with catalog.open("w") as stream:
            for row in sorted(endpoints, key=lambda r: r["endpoint_id"]):
                stream.write(json.dumps(row) + "\n")
        manifest = dict(seed=SEED, train_positive_cap_per_component=TRAIN_CAP,
                        endpoint_catalog_sha256=digest(catalog), splits={},
                        input_sha256={str(p.relative_to(ROOT)): digest(p) for p in
                                      (old_catalog, validation_path, groups_path, inventory, reservation, manifest_path)},
                        builder_sha256=digest(Path(__file__)))
        for split, pairs in splits.items():
            path = stage / f"{split}_pairs.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in pairs))
            manifest["splits"][split] = dict(pairs=len(pairs), positives=sum(row["label"] for row in pairs),
                                             pair_jsonl_sha256=digest(path))
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(OUT)
    print({split: len(pairs) for split, pairs in splits.items()})


if __name__ == "__main__":
    main()
