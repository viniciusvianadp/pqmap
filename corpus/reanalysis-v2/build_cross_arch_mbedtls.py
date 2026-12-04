"""Build matched Mbed TLS pair and retrieval datasets from local Ghidra exports."""
import csv
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from DatasetBuilder.build_pairs import anonymize_identifiers

PILOT = ROOT / "cross-arch-mbedtls"
REFERENCE = "libmbedcrypto16_3.6.6-0.1~deb13u1_amd64"
CONDITIONS = {
    "amd64-cross-version": "libmbedcrypto16_3.6.7-3_amd64",
    "arm64-cross-version": "libmbedcrypto16_3.6.7-3_arm64",
    "arm64-same-version": "libmbedcrypto16_3.6.6-0.1~deb13u1_arm64",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def catalog(binary, export, binary_hash, build, family, component, symbol_pattern):
    symbols = {}
    addresses = Counter()
    for line in subprocess.check_output(["readelf", "--dyn-syms", "--wide", binary], text=True).splitlines():
        fields = line.split()
        if len(fields) < 8 or fields[3] != "FUNC" or fields[6] == "UND":
            continue
        name = fields[7].split("@")[0]
        if re.fullmatch(symbol_pattern, name):
            address = int(fields[1], 16)
            symbols.setdefault(name, set()).add(address)
            addresses[address] += 1
    functions = json.loads(export.read_text())
    names = Counter(row["name"] for row in functions.values())
    endpoints = {}
    for address, row in sorted(functions.items()):
        name = row["name"]
        values = symbols.get(name, set())
        if names[name] != 1 or len(values) != 1 or addresses[next(iter(values))] != 1:
            continue
        code = row.get("decompiled_code", "").strip()
        if not code:
            continue
        identity = f"{component}:{name}"
        endpoints[identity] = dict(
            endpoint_id=hashlib.sha256(f"{binary_hash}:{address}".encode()).hexdigest()[:24],
            canonical_id=identity, name=name, binary_sha256=binary_hash, component=component,
            family=family, distribution="debian", release=build, address=address,
            decompiled_code=anonymize_identifiers(code, "function_names"),
        )
    return endpoints


def build_pilot(pilot, reference, conditions, family, component, symbol_pattern):
    v4 = ROOT / "pairs-multibuild-v4"
    endpoint_identities = {
        row["endpoint_id"]: row["canonical_id"]
        for row in map(json.loads, (v4 / "endpoints.jsonl").read_text().splitlines())
    }
    seen = {
        endpoint_identities[pair[f"{side}_endpoint_id"]]
        for pair in map(json.loads, (v4 / "train_pairs.jsonl").read_text().splitlines())
        for side in ("left", "right")
    }
    training_hashes = set(json.loads((v4 / "manifest.json").read_text())["training_binary_sha256"])
    builds = {}
    binary_hashes = {}
    exports = {}
    with (pilot / "packages.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            binary = pilot / row["binary"]
            build = binary.parent.name
            archive = pilot / "packages" / f"{build}.deb"
            export = pilot / "exports" / f"{build}.json"
            if digest(binary) != row["binary_sha256"] or digest(archive) != row["archive_sha256"]:
                raise ValueError(f"Input checksum mismatch for {build}")
            binary_hashes[build] = row["binary_sha256"]
            exports[build] = digest(export)
            builds[build] = catalog(binary, export, row["binary_sha256"], build, family, component, symbol_pattern)
    if any(binary_hashes[build] in training_hashes for build in conditions.values()):
        raise ValueError("A query binary occurs in the v4 training builds")
    gallery = builds[reference]
    shared = set.intersection(*(set(builds[key]) for key in (reference, *conditions.values())))
    identities = sorted(shared - seen)
    if len(identities) < 2:
        raise ValueError(f"Only {len(identities)} unseen shared identities")
    print(f"{len(shared)} shared identities, {len(identities)} unseen in v4 training, {len(gallery)} gallery functions")
    for condition, build in conditions.items():
        queries = builds[build]
        output = pilot / condition
        output.mkdir(exist_ok=True)
        endpoints = [*gallery.values(), *(queries[i] for i in identities)]
        functions = {row["endpoint_id"]: {"decompiled_code": row["decompiled_code"]} for row in endpoints}
        retrieval, classification = [], []
        for index, identity in enumerate(identities):
            query = queries[identity]
            for label, target_identity in ((1, identity), (0, identities[(index + 1) % len(identities)])):
                target = gallery[target_identity]
                reason = "shared_symbol" if label else "different_symbol_same_component"
                classification.append(dict(label=label, reason=reason, **{
                    side: dict(id=ep["canonical_id"], export="functions.json", address=ep["endpoint_id"])
                    for side, ep in (("left", query), ("right", target))
                }))
                if label:
                    retrieval.append(dict(label=1, canonical_id=identity, family=family,
                                          left_endpoint_id=query["endpoint_id"], right_endpoint_id=target["endpoint_id"]))
        jsonl(output / "endpoints.jsonl", endpoints)
        jsonl(output / "eval_pairs.jsonl", retrieval)
        (output / "functions.json").write_text(json.dumps(functions))
        (output / "eval.json").write_text(json.dumps(classification))
    manifest = dict(reference=reference, conditions=conditions, shared_identities=len(shared),
                    queries=len(identities), gallery_size=len(gallery), v4_unseen_identity_policy="exclude both training pair endpoints",
                    reference_binary_seen_in_v4=binary_hashes[reference] in training_hashes,
                    v4_training_pairs_sha256=digest(v4 / "train_pairs.jsonl"), export_sha256=exports,
                    output_sha256={f"{condition}/{path.name}": digest(path)
                                   for condition in conditions for path in sorted((pilot / condition).glob("*"))
                                   if path.is_file()})
    (pilot / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    build_pilot(PILOT, REFERENCE, CONDITIONS, "mbedtls", "libmbedcrypto", r"mbedtls_\w+")
