"""Replace v4 pairs with matched cross-architecture pairs at fixed split sizes."""
import csv
import hashlib
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from build_cross_arch_mbedtls import ROOT, catalog, digest, jsonl
from build_cross_arch_v5_test import FAMILIES

V4 = ROOT / "pairs-multibuild-v4"
TEST = ROOT / "cross-arch-v5-test-candidates"
OUTPUT = ROOT / "pairs-cross-arch-v5"


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def pair_ids(row):
    return row["left_endpoint_id"], row["right_endpoint_id"]


def bucket(row):
    return row["component"], row["label"]


def stable_key(row):
    return hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()


def new_pairs(endpoints, reserved, held_out, inputs):
    by_location = {(e["binary_sha256"], e["canonical_id"], e["address"]): e
                   for e in endpoints.values()}
    for family, (component, _, pattern) in FAMILIES.items():
        root = ROOT / f"cross-arch-{family}"
        builds = {"amd64": [], "arm64": []}
        packages = root / "packages.tsv"
        inputs[packages] = digest(packages)
        with packages.open() as stream:
            for package in csv.DictReader(stream, delimiter="\t"):
                binary = root / package["binary"]
                binary_hash = digest(binary)
                if binary_hash != package["binary_sha256"]:
                    raise ValueError(f"Binary checksum mismatch: {binary}")
                if binary_hash in held_out:
                    raise ValueError(f"Held-out binary in training inputs: {binary}")
                build, arch = binary.parent.name.rsplit("_", 1)
                export = root / "exports" / f"{binary.parent.name}.json"
                inputs[export] = digest(export)
                functions = catalog(binary, export, binary_hash, binary.parent.name,
                                    family, component, pattern)
                builds[arch].append((build, functions))

        for _, amd64 in builds["amd64"]:
            for _, arm64 in builds["arm64"]:
                shared = sorted((amd64.keys() & arm64.keys()) - reserved)
                if len(shared) < 2:
                    raise ValueError(f"Insufficient shared identities in {family}")
                for i, identity in enumerate(shared):
                    for label, target in ((1, identity), (0, shared[(i + 1) % len(shared)])):
                        pair = []
                        for endpoint in (amd64[identity], arm64[target]):
                            location = (endpoint["binary_sha256"], endpoint["canonical_id"], endpoint["address"])
                            chosen = by_location.setdefault(location, endpoint)
                            endpoints.setdefault(chosen["endpoint_id"], chosen)
                            pair.append(chosen["endpoint_id"])
                        yield dict(left_endpoint_id=pair[0], right_endpoint_id=pair[1],
                                   label=label, canonical_id=identity if label else "",
                                   family=family, component=component,
                                   reason="cross_arch_shared_symbol" if label else "cross_arch_different_symbol")


def main():
    if OUTPUT.exists():
        raise SystemExit(f"Refusing to overwrite {OUTPUT}")
    v4_manifest_path = V4 / "manifest.json"
    v4_manifest = json.loads(v4_manifest_path.read_text())
    catalog_path = V4 / "endpoints.jsonl"
    if digest(catalog_path) != v4_manifest["endpoint_catalog_sha256"]:
        raise ValueError("v4 endpoint catalog checksum mismatch")
    endpoints = {e["endpoint_id"]: e for e in rows(catalog_path)}
    split_paths = {s: V4 / f"{s}_pairs.jsonl" for s in ("train", "validation", "blind_test")}
    for split, path in split_paths.items():
        if digest(path) != v4_manifest["splits"][split]["pair_jsonl_sha256"]:
            raise ValueError(f"v4 {split} checksum mismatch")
    reservation = TEST / "reserved-identities.json"
    reserved = set(json.loads(reservation.read_text()))
    for split in ("validation", "blind_test"):
        reserved.update(endpoints[eid]["canonical_id"] for p in rows(split_paths[split]) for eid in pair_ids(p))
    package_list = TEST / "packages.tsv"
    with package_list.open() as stream:
        held_out = {r["binary_sha256"] for r in csv.DictReader(stream, delimiter="\t")}
    inputs = {p: digest(p) for p in (v4_manifest_path, catalog_path, reservation, package_list,
                                    *split_paths.values(), Path(__file__).resolve(),
                                    ROOT / "build_cross_arch_mbedtls.py")}
    replacements = list(new_pairs(endpoints, reserved, held_out, inputs))
    quota = Counter(map(bucket, replacements))
    original = rows(split_paths["train"])
    removed = Counter()
    kept = []
    for row in sorted(original, key=stable_key):
        key = bucket(row)
        if removed[key] < quota[key]:
            removed[key] += 1
        else:
            kept.append(row)
    train = sorted([*kept, *replacements], key=stable_key)
    if removed != quota or Counter(map(bucket, train)) != Counter(map(bucket, original)):
        raise ValueError("Component and label counts differ from v4")
    physical_pairs = set()
    for row in train:
        left, right = (endpoints[eid] for eid in pair_ids(row))
        physical = tuple(sorted((ep["binary_sha256"], ep["address"]) for ep in (left, right)))
        if physical in physical_pairs:
            raise ValueError(f"Duplicate physical pair: {physical}")
        physical_pairs.add(physical)
        for ep in (left, right):
            if ep["canonical_id"] in reserved or ep["binary_sha256"] in held_out:
                raise ValueError(f"Held-out endpoint in training: {ep['endpoint_id']}")
        if int(left["canonical_id"] == right["canonical_id"]) != row["label"]:
            raise ValueError(f"Invalid pair label: {pair_ids(row)}")

    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".v5-") as temporary:
        stage = Path(temporary) / OUTPUT.name
        stage.mkdir()
        jsonl(stage / "endpoints.jsonl", endpoints.values())
        jsonl(stage / "train_pairs.jsonl", train)
        for split in ("validation", "blind_test"):
            shutil.copyfile(split_paths[split], stage / f"{split}_pairs.jsonl")
        manifest = dict(
            endpoint_catalog_sha256=digest(stage / "endpoints.jsonl"),
            inputs={str(p.relative_to(ROOT)): h for p, h in inputs.items()},
            cross_architecture_pairs=len(replacements),
            retained_v4_pairs=len(kept),
            cross_architecture_pairs_by_component=dict(Counter(p["component"] for p in replacements)),
            excluded_identity_count=len(reserved),
            held_out_query_binary_sha256=sorted(held_out),
            splits={
                split: dict(pairs=v4_manifest["splits"][split]["pairs"],
                            positives=v4_manifest["splits"][split]["positives"],
                            pair_jsonl_sha256=digest(stage / f"{split}_pairs.jsonl"))
                for split in split_paths
            },
        )
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(OUTPUT)
    print(f"{len(train)} training pairs, {len(kept)} retained and {len(replacements)} cross-architecture")


if __name__ == "__main__":
    main()
