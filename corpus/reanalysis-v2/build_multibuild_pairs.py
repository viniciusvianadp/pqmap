"""Count or build balanced training pairs across distinct training binaries."""
import argparse
import csv
import hashlib
import itertools
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OLD = ROOT / "pairs-priority-v2"
SOURCE = ROOT / "pairs-expanded-v3"
SEED = "20261129"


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra-catalog", type=Path, action="append", default=[],
                        help="Normalized endpoint JSONL for approved new training builds")
    parser.add_argument("--include-v2-test-builds", action="store_true",
                        help="Use historical v2 test binaries for training in the new experiment")
    parser.add_argument("--output", type=Path, help="Write a new dataset if target is met")
    parser.add_argument("--min-train-pairs", type=int, default=16000)
    parser.add_argument("--cap-positives-per-component", type=int)
    args = parser.parse_args()
    source = SOURCE / "endpoints.jsonl"
    endpoints = jsonl(source)
    lookup = {row["endpoint_id"]: row for row in endpoints}
    held_out = {}
    for split in ("validation", "blind_test"):
        held_out[split] = SOURCE / f"{split}_pairs.jsonl"
    reserved_ids = set()
    query_hashes = set()
    for path in held_out.values():
        for pair in jsonl(path):
            left = lookup[pair["left_endpoint_id"]]
            right = lookup[pair["right_endpoint_id"]]
            query_hashes.add(left["binary_sha256"])
            reserved_ids.update((left["canonical_id"], right["canonical_id"]))

    groups = OLD / "build-group-split-manifest.csv"
    training_roles = {"train", "train_and_gallery"}
    if args.include_v2_test_builds:
        training_roles.add("blind_test_query")
    approved = {row["binary_sha256"] for row in rows(groups)
                if row["role"] in training_roles}
    historical_hashes = {row["binary_sha256"] for row in endpoints}
    if args.extra_catalog:
        v1_catalog = ROOT.parent / "reanalysis-v1/pairs-v1/endpoints.jsonl"
        historical_hashes.update(row["binary_sha256"] for row in jsonl(v1_catalog))
    for path in args.extra_catalog:
        extra = jsonl(path)
        hashes = {row["binary_sha256"] for row in extra}
        if hashes & (historical_hashes | approved):
            raise SystemExit(f"Extra catalog reuses a known binary: {path}")
        approved.update(hashes)
        endpoints.extend(extra)
    if approved & query_hashes:
        raise SystemExit("Held-out query binary assigned to training")
    if len({row["endpoint_id"] for row in endpoints}) != len(endpoints):
        raise SystemExit("Duplicate endpoint IDs")

    builds = defaultdict(lambda: defaultdict(dict))
    for row in endpoints:
        if row["binary_sha256"] in approved and row["canonical_id"] not in reserved_ids:
            build = builds[row["component"]][row["binary_sha256"]]
            if row["canonical_id"] in build:
                raise SystemExit("Duplicate canonical identity in a training binary")
            build[row["canonical_id"]] = row
    train = []
    total = 0
    for component, component_builds in sorted(builds.items()):
        units = []
        for a, b in itertools.combinations(sorted(component_builds), 2):
            left, right = component_builds[a], component_builds[b]
            common = left.keys() & right.keys()
            if len(common) < 2:
                continue
            # A pair unit keeps its positive and its negative together.
            for identity in sorted(common):
                if any(name != identity and right[name]["hashopcodes"] != left[identity]["hashopcodes"]
                       for name in common):
                    units.append((a, b, identity))
        units.sort(key=lambda unit: (order("multibuild", *unit), unit))
        if args.cap_positives_per_component is not None:
            units = units[:args.cap_positives_per_component]
        total += 2 * len(units)
        print(component, "builds", len(component_builds), "identities",
              len({identity for _, _, identity in units}), "pairs", 2 * len(units))
        if args.output:
            selected = defaultdict(set)
            for a, b, identity in units:
                selected[a, b].add(identity)
            for (a, b), identities in sorted(selected.items()):
                left, right = component_builds[a], component_builds[b]
                common = left.keys() & right.keys()
                eligible = {name for name in common
                            if any(other != name and right[other]["hashopcodes"] != left[name]["hashopcodes"]
                                   for other in common)}
                selected_ids = {left[name]["endpoint_id"] for name in identities}
                train.extend(pair for pair in build_pairs(left, right, eligible, "train")
                             if pair["left_endpoint_id"] in selected_ids)
    print(f"Total training pairs: {total} (target: {args.min_train_pairs})")
    if not args.output:
        return
    if len(train) < args.min_train_pairs:
        raise SystemExit(f"Generated {len(train)} pairs, below target {args.min_train_pairs}")
    if args.output.exists():
        raise SystemExit(f"Output already exists: {args.output}")
    train.sort(key=lambda row: order("shuffle", row["left_endpoint_id"], row["right_endpoint_id"]))
    if len({(r["left_endpoint_id"], r["right_endpoint_id"]) for r in train}) != len(train):
        raise SystemExit("Duplicate training pairs")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp)
        catalog = stage / "endpoints.jsonl"
        catalog.write_text("".join(json.dumps(row) + "\n" for row in endpoints))
        manifest = {
            "endpoint_catalog_sha256": digest(catalog),
            "training_pairs_by_component": dict(Counter(row["component"] for row in train)),
            "inputs": {str(p): digest(p) for p in (source, groups, *held_out.values(), *args.extra_catalog)},
            "builder_sha256": digest(Path(__file__)),
            "cap_positives_per_component": args.cap_positives_per_component,
            "training_build_roles": sorted(training_roles),
            "training_binary_sha256": sorted(approved),
            "splits": {},
        }
        for split, path in {"train": None, **held_out}.items():
            out = stage / f"{split}_pairs.jsonl"
            out.write_bytes(path.read_bytes() if path else
                            "".join(json.dumps(row) + "\n" for row in train).encode())
            pairs = jsonl(out)
            manifest["splits"][split] = {"pairs": len(pairs), "positives": sum(r["label"] for r in pairs),
                                          "pair_jsonl_sha256": digest(out)}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(args.output)


if __name__ == "__main__":
    main()
