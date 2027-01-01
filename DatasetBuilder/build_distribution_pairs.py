#!/usr/bin/env python3
"""Build a version-held-out pair corpus from the distribution reanalysis outputs.

Positive identities use exact, unique ELF dynamic function symbols matched to
unique Ghidra function records. The resulting labels are high-confidence symbol
identity labels; they are not a claim of source-level equivalence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from . import build_pairs as common


HOLDOUT_RELEASES = {
    "libgcrypt": ("debian", "forky"),
    "liboqs": ("fedora", "44"),
    "libsodium": ("debian", "forky"),
    "mbedtls": ("debian", "bookworm"),
    "nettle": ("debian", "bookworm"),
    "wolfssl": ("debian", "sid"),
}

REFERENCE_RELEASES = {
    "libgcrypt": ("debian", "trixie"),
    "liboqs": ("fedora", "43"),
    "libsodium": ("debian", "trixie"),
    "mbedtls": ("ubuntu", "22.04"),
    "nettle": ("debian", "bullseye"),
    "wolfssl": ("debian", "bookworm"),
}


def family_component(package: str) -> tuple[str, str]:
    if package.startswith("libgcrypt"):
        return "libgcrypt", "libgcrypt"
    if package.startswith("liboqs"):
        return "liboqs", "liboqs"
    if package.startswith("libsodium"):
        return "libsodium", "libsodium"
    if package.startswith("libmbedcrypto"):
        return "mbedtls", "libmbedcrypto"
    if package.startswith("libmbedtls"):
        return "mbedtls", "libmbedtls"
    if package.startswith("libmbedx509"):
        return "mbedtls", "libmbedx509"
    if package.startswith("libhogweed"):
        return "nettle", "libhogweed"
    if package.startswith("libnettle"):
        return "nettle", "libnettle"
    if package.startswith("libwolfssl"):
        return "wolfssl", "wolfssl"
    raise ValueError(f"Unrecognized package family: {package}")


def elf_function_symbols(readelf: str, binary: Path) -> set[str]:
    result = subprocess.run(
        [readelf, "--dyn-syms", "--wide", str(binary)],
        check=True,
        capture_output=True,
        text=True,
    )
    symbols: set[str] = set()
    row_re = re.compile(
        r"^\s*\d+:\s+[0-9a-fA-F]+\s+\d+\s+(?:FUNC|IFUNC)\s+"
        r"(?:GLOBAL|WEAK)\s+(?:DEFAULT|PROTECTED)\s+(\S+)\s+(\S+)"
    )
    for line in result.stdout.splitlines():
        match = row_re.match(line)
        if match and match.group(1) != "UND":
            name = match.group(2).split("@", 1)[0]
            if name:
                symbols.add(name)
    return symbols


def stable_seed(seed: int, key: str) -> int:
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def read_manifest(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or []), list(reader)


def load_artifacts(rows: list[dict[str, str]], root: Path, readelf: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    artifacts: list[dict[str, Any]] = []
    coverage: list[dict[str, Any]] = []
    seen_binary_hashes: set[str] = set()

    for row in rows:
        if row.get("status") != "ghidra_complete":
            continue
        binary_hash = row.get("binary_sha256", "")
        if not binary_hash:
            raise ValueError(f"No binary SHA-256 for {row['historical_export']}")
        if binary_hash in seen_binary_hashes:
            coverage.append({
                "historical_export": row["historical_export"],
                "distribution": row["distribution"], "release": row["release"],
                "package_version_release": row["package_version_release"],
                "target_arch": row["target_arch"], "package_name": row["package_name"],
                "binary_sha256": binary_hash, "duplicate_binary": "true",
                "dynamic_function_symbols": 0, "ghidra_unique_named_functions": 0,
                "matched_export_records": 0, "eligible_functions": 0,
            })
            continue
        seen_binary_hashes.add(binary_hash)

        binary = (root / row["binary_path"]).resolve()
        pseudo_path = (root / row["pseudo_output_path"]).resolve()
        if not binary.is_file() or not pseudo_path.is_file():
            raise FileNotFoundError(f"Missing binary or Ghidra output: {binary} / {pseudo_path}")

        data = json.loads(pseudo_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Expected address-keyed JSON object: {pseudo_path}")
        name_counts = Counter(str(item.get("name") or "") for item in data.values() if isinstance(item, dict))
        exports = elf_function_symbols(readelf, binary)
        unique_named = {name for name, count in name_counts.items() if name and count == 1}
        matched = exports & unique_named
        family, component = family_component(row["package_name"])

        functions: dict[str, dict[str, Any]] = {}
        eligible_names = 0
        for address, raw in data.items():
            if not isinstance(raw, dict):
                continue
            name = str(raw.get("name") or "")
            if name not in matched:
                continue
            code = str(raw.get("decompiled_code") or "").strip()
            size = int(raw.get("size") or 0)
            basic_blocks = int(raw.get("bb_num") or 0)
            if not code or size < 20 or basic_blocks < 2:
                continue
            if not common.is_trusted_symbol_name(name, drop_common_imports=True):
                continue
            if common.is_runtime_name(name) or name in common.COMMON_IMPORTED_NAMES:
                continue
            eligible_names += 1
            functions[name] = {
                "canonical_id": f"{component}:{name}",
                "name": name,
                # Pair-evaluator exports are address-keyed, so preserve both the
                # JSON key and Ghidra's display address.
                "address": str(address),
                "start_effective_addr": str(raw.get("start_effective_addr") or address),
                "size": size,
                "bb_num": basic_blocks,
                "hashopcodes": str(raw.get("hashopcodes") or ""),
                "decompiled_code": common.anonymize_identifiers(code, "function_names"),
            }

        version_group = (
            row["distribution"], row["release"], row["package_version_release"]
        )
        artifact = {
            "family": family,
            "component": component,
            "version_group": version_group,
            "distribution": row["distribution"],
            "release": row["release"],
            "target_arch": row["target_arch"],
            "package_name": row["package_name"],
            "package_version_release": row["package_version_release"],
            "package_sha256": row["package_sha256"],
            "binary_sha256": binary_hash,
            "historical_export": row["historical_export"],
            "pseudo_path": pseudo_path.relative_to(root).as_posix(),
            "functions": functions,
        }
        artifacts.append(artifact)
        coverage.append({
            "historical_export": row["historical_export"],
            "distribution": row["distribution"], "release": row["release"],
            "package_version_release": row["package_version_release"],
            "target_arch": row["target_arch"], "package_name": row["package_name"],
            "binary_sha256": binary_hash, "duplicate_binary": "false",
            "dynamic_function_symbols": len(exports),
            "ghidra_unique_named_functions": len(unique_named),
            "matched_export_records": len(matched), "eligible_functions": eligible_names,
        })

    return artifacts, coverage


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="reanalysis-v1.csv")
    parser.add_argument("output_dir", type=Path, help="New output directory")
    parser.add_argument("--readelf", default=shutil.which("readelf"), help="readelf executable")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-fraction", type=float, default=0.3,
                        help="Fraction of held-out shared identities reserved for evaluation")
    parser.add_argument("--max-positive-pairs-per-identity", type=int, default=4)
    parser.add_argument("--negative-ratio", type=int, default=2)
    args = parser.parse_args()
    if not args.readelf:
        raise SystemExit("readelf is required (provided by binutils)")
    if not 0 < args.eval_fraction < 1:
        raise SystemExit("--eval-fraction must be between 0 and 1")
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise SystemExit(f"Output directory already exists: {output_dir}")

    manifest = args.manifest.resolve()
    root = manifest.parent.parent.parent
    _columns, rows = read_manifest(manifest)
    artifacts, coverage = load_artifacts(rows, root, args.readelf)
    if not artifacts:
        raise SystemExit("No completed unique binaries found")

    by_component: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    endpoints: dict[str, dict[str, Any]] = {}
    endpoint_by_artifact_name: dict[tuple[int, str], str] = {}
    for artifact_index, artifact in enumerate(artifacts):
        by_component[(artifact["family"], artifact["component"])].append(artifact)
        for name, function in artifact["functions"].items():
            endpoint_id = hashlib.sha256(
                f"{artifact['binary_sha256']}:{function['start_effective_addr']}:{name}".encode()
            ).hexdigest()[:24]
            endpoint_by_artifact_name[(artifact_index, name)] = endpoint_id
            endpoints[endpoint_id] = {
                **function,
                "endpoint_id": endpoint_id,
                "family": artifact["family"],
                "component": artifact["component"],
                "distribution": artifact["distribution"],
                "release": artifact["release"],
                "target_arch": artifact["target_arch"],
                "package_name": artifact["package_name"],
                "package_version_release": artifact["package_version_release"],
                "package_sha256": artifact["package_sha256"],
                "binary_sha256": artifact["binary_sha256"],
                "pseudo_path": artifact["pseudo_path"],
                "identity_source": "exact_unique_elf_dynamic_function_symbol",
            }

    eval_identities: dict[tuple[str, str], set[str]] = defaultdict(set)
    test_plans: dict[tuple[str, str], dict[str, Any]] = {}
    identity_rows: list[dict[str, Any]] = []
    for component_key, comp_artifacts in sorted(by_component.items()):
        family, component = component_key
        heldout_dist, heldout_release = HOLDOUT_RELEASES[family]
        heldout = [a for a in comp_artifacts
                   if a["distribution"] == heldout_dist and a["release"] == heldout_release]
        reference = [a for a in comp_artifacts if a not in heldout]
        if not heldout:
            raise ValueError(f"No designated held-out release for {family}/{component}")

        ref_dist, ref_release = REFERENCE_RELEASES[family]
        designated_reference = [a for a in reference
                                if a["distribution"] == ref_dist and a["release"] == ref_release]
        if not designated_reference:
            raise ValueError(f"No designated reference release for {family}/{component}")

        candidate_ids: set[str] = set()
        reference_artifacts: dict[str, dict[str, Any]] = {}
        for test_artifact in heldout:
            for ref_artifact in designated_reference:
                if family == "liboqs" and test_artifact["target_arch"] != ref_artifact["target_arch"]:
                    continue
                shared = set(test_artifact["functions"]) & set(ref_artifact["functions"])
                for name in shared:
                    candidate_ids.add(name)
                    reference_artifacts.setdefault(name, ref_artifact)
        ids = sorted(candidate_ids)
        if ids:
            rng = random.Random(stable_seed(args.seed, f"eval:{family}:{component}"))
            n_eval = max(1, round(len(ids) * args.eval_fraction))
            eval_ids = set(rng.sample(ids, min(n_eval, len(ids))))
        else:
            eval_ids = set()
        eval_identities[component_key] = eval_ids
        test_plans[component_key] = {
            "heldout": heldout,
            "reference": reference,
            "designated_reference": designated_reference,
            "reference_artifacts": reference_artifacts,
            "eligible_eval_ids": candidate_ids,
        }

        all_names = sorted({name for a in comp_artifacts for name in a["functions"]})
        for name in all_names:
            in_heldout = sum(name in a["functions"] for a in heldout)
            in_reference = sum(name in a["functions"] for a in reference)
            matching_train_build_pairs = sum(
                name in a["functions"] and name in b["functions"]
                and a["version_group"] != b["version_group"]
                and not (family == "liboqs" and a["target_arch"] != b["target_arch"])
                for i, a in enumerate(reference) for b in reference[i + 1:]
            )
            identity_rows.append({
                "family": family, "component": component,
                "canonical_id": f"{component}:{name}",
                "heldout_artifact_count": in_heldout,
                "reference_artifact_count": in_reference,
                "train_artifact_pair_count": matching_train_build_pairs,
                "heldout_match_candidate": int(name in candidate_ids),
                "reserved_for_eval": int(name in eval_ids),
            })

    # Construct cross-version positive candidates using only non-held-out builds.
    positive_candidates: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for component_key, comp_artifacts in by_component.items():
        family, component = component_key
        heldout = set(id(a) for a in test_plans[component_key]["heldout"])
        train_artifacts = [a for a in comp_artifacts if id(a) not in heldout]
        name_to_locations: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
        for artifact in train_artifacts:
            artifact_index = artifacts.index(artifact)
            for name, function in artifact["functions"].items():
                name_to_locations[name].append((artifact_index, function))
        for name, locations in name_to_locations.items():
            candidate_pairs = []
            for i, (ai, _fa) in enumerate(locations):
                a = artifacts[ai]
                for bi, _fb in locations[i + 1:]:
                    b = artifacts[bi]
                    if a["version_group"] == b["version_group"]:
                        continue
                    if family == "liboqs" and a["target_arch"] != b["target_arch"]:
                        continue
                    left_id = endpoint_by_artifact_name[(ai, name)]
                    right_id = endpoint_by_artifact_name[(bi, name)]
                    candidate_pairs.append((left_id, right_id, f"{component}:{name}"))
            if candidate_pairs:
                rng = random.Random(stable_seed(args.seed, f"train:{family}:{component}:{name}"))
                rng.shuffle(candidate_pairs)
                positive_candidates[family].extend(
                    candidate_pairs[:args.max_positive_pairs_per_identity]
                )

    # A version-held-out test must not reuse a canonical identity seen in train.
    for component_key, eval_ids in eval_identities.items():
        family, component = component_key
        positive_candidates[family] = [
            pair for pair in positive_candidates[family]
            if pair[2] not in {f"{component}:{name}" for name in eval_ids}
        ]

    # Mbed TLS has only two package versions, so it has no independent training
    # version pair after holding one version out. Keep it as external evaluation.
    train_families = sorted(family for family in positive_candidates if family != "mbedtls")
    if not train_families or any(not positive_candidates[family] for family in train_families):
        raise SystemExit("At least one train family has no cross-version positive pairs")
    balanced_positive_count = min(len(positive_candidates[family]) for family in train_families)
    if balanced_positive_count == 0:
        raise SystemExit("Could not build a balanced positive training set")

    train_positives: list[dict[str, Any]] = []
    for family in train_families:
        candidates = list(positive_candidates[family])
        rng = random.Random(stable_seed(args.seed, f"balance:{family}"))
        rng.shuffle(candidates)
        for left_id, right_id, canonical_id in candidates[:balanced_positive_count]:
            train_positives.append({
                "left_endpoint_id": left_id, "right_endpoint_id": right_id,
                "label": 1, "canonical_id": canonical_id,
                "family": family, "reason": "same_unique_exported_symbol_across_builds",
            })

    eval_positives: list[dict[str, Any]] = []
    for component_key, plan in sorted(test_plans.items()):
        family, component = component_key
        heldout = plan["heldout"]
        for name in sorted(eval_identities[component_key]):
            refs = [a for a in plan["designated_reference"]
                    if name in a["functions"]]
            for test_artifact in heldout:
                if name not in test_artifact["functions"]:
                    continue
                ref_options = [a for a in refs
                               if family != "liboqs" or a["target_arch"] == test_artifact["target_arch"]]
                if not ref_options:
                    continue
                ref_options.sort(key=lambda a: (a["package_version_release"], a["binary_sha256"]))
                ref_artifact = ref_options[0]
                left_id = endpoint_by_artifact_name[(artifacts.index(test_artifact), name)]
                right_id = endpoint_by_artifact_name[(artifacts.index(ref_artifact), name)]
                eval_positives.append({
                    "left_endpoint_id": left_id, "right_endpoint_id": right_id,
                    "label": 1, "canonical_id": f"{component}:{name}",
                    "family": family, "reason": "heldout_version_same_unique_exported_symbol",
                })

    eval_positive_counts = Counter(pair["family"] for pair in eval_positives)
    if not eval_positive_counts:
        raise SystemExit("No held-out positive evaluation pairs were generated")
    balanced_eval_positive_count = min(eval_positive_counts.values())
    balanced_eval_positives: list[dict[str, Any]] = []
    for family in sorted(eval_positive_counts):
        candidates = [pair for pair in eval_positives if pair["family"] == family]
        rng = random.Random(stable_seed(args.seed, f"eval-balance:{family}"))
        rng.shuffle(candidates)
        balanced_eval_positives.extend(candidates[:balanced_eval_positive_count])
    eval_positives = balanced_eval_positives

    def negative_for(positive: dict[str, Any], split: str, index: int) -> dict[str, Any] | None:
        left = endpoints[positive["left_endpoint_id"]]
        right = endpoints[positive["right_endpoint_id"]]
        ref_artifact = next(a for a in artifacts if a["binary_sha256"] == right["binary_sha256"])
        pool = [f for name, f in ref_artifact["functions"].items()
                if name != right["name"] and name != left["name"]
                and f.get("hashopcodes") != left.get("hashopcodes")]
        if not pool:
            return None
        hard = [f for f in pool if abs(f["size"] - left["size"]) / max(left["size"], 1) <= 0.25]
        candidates = hard or pool
        rng = random.Random(stable_seed(args.seed, f"negative:{split}:{index}:{left['endpoint_id']}"))
        candidate = rng.choice(candidates)
        endpoint_id = endpoint_by_artifact_name[(artifacts.index(ref_artifact), candidate["name"])]
        return {
            "left_endpoint_id": positive["left_endpoint_id"],
            "right_endpoint_id": endpoint_id,
            "label": 0,
            "canonical_id": "",
            "family": positive["family"],
            "reason": "different_unique_exported_symbol_same_component",
        }

    train_pairs = list(train_positives)
    for index, pair in enumerate(train_positives):
        for n in range(args.negative_ratio):
            negative = negative_for(pair, "train", index * args.negative_ratio + n)
            if negative:
                train_pairs.append(negative)
    eval_pairs = list(eval_positives)
    for index, pair in enumerate(eval_positives):
        for n in range(args.negative_ratio):
            negative = negative_for(pair, "eval", index * args.negative_ratio + n)
            if negative:
                eval_pairs.append(negative)

    # Ensure all pair identities are disjoint between train and eval.
    train_ids = {p["canonical_id"] for p in train_pairs if p["label"] == 1}
    eval_ids = {p["canonical_id"] for p in eval_pairs if p["label"] == 1}
    overlap = train_ids & eval_ids
    if overlap:
        raise AssertionError(f"Train/eval identity leakage: {sorted(overlap)[:5]}")

    output_dir.mkdir(parents=True)
    write_jsonl(output_dir / "endpoints.jsonl", sorted(endpoints.values(), key=lambda x: x["endpoint_id"]))
    write_jsonl(output_dir / "train_pairs.jsonl", train_pairs)
    write_jsonl(output_dir / "eval_pairs.jsonl", eval_pairs)

    def evaluator_pair(pair: dict[str, Any]) -> dict[str, Any]:
        left = endpoints[pair["left_endpoint_id"]]
        right = endpoints[pair["right_endpoint_id"]]

        def evaluator_endpoint(endpoint: dict[str, Any]) -> dict[str, str]:
            absolute_export = (root / endpoint["pseudo_path"]).resolve()
            export_root = (manifest.parent / "outputs").resolve()
            return {
                "id": endpoint["canonical_id"],
                "export": absolute_export.relative_to(export_root).as_posix(),
                "address": endpoint["address"],
            }

        return {
            "label": int(pair["label"]),
            "left": evaluator_endpoint(left),
            "right": evaluator_endpoint(right),
            "reason": pair["reason"],
        }

    (output_dir / "train.json").write_text(
        json.dumps([evaluator_pair(pair) for pair in train_pairs], indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "eval.json").write_text(
        json.dumps([evaluator_pair(pair) for pair in eval_pairs], indent=2) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "artifact_coverage.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(coverage[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(coverage)
    with (output_dir / "identity_coverage.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(identity_rows[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(identity_rows)

    counts = {
        "artifacts": len(artifacts),
        "duplicate_binary_rows": sum(row["duplicate_binary"] == "true" for row in coverage),
        "eligible_endpoints": len(endpoints),
        "train_pairs": len(train_pairs),
        "eval_pairs": len(eval_pairs),
        "train_positive": sum(p["label"] == 1 for p in train_pairs),
        "train_negative": sum(p["label"] == 0 for p in train_pairs),
        "eval_positive": sum(p["label"] == 1 for p in eval_pairs),
        "eval_negative": sum(p["label"] == 0 for p in eval_pairs),
        "train_positive_per_family": dict(Counter(p["family"] for p in train_pairs if p["label"] == 1)),
        "eval_positive_per_family": dict(Counter(p["family"] for p in eval_pairs if p["label"] == 1)),
        "train_eval_identity_overlap": sorted(overlap),
        "train_family_balance_positive_count": balanced_positive_count,
        "eval_family_balance_positive_count": balanced_eval_positive_count,
        "eval_fraction": args.eval_fraction,
        "seed": args.seed,
        "negative_ratio": args.negative_ratio,
        "max_positive_pairs_per_identity": args.max_positive_pairs_per_identity,
        "identity_policy": "exact unique ELF dynamic FUNC/IFUNC symbol mapped to one unique Ghidra record",
        "training_split": "latest selected distribution release excluded; eval identities excluded from training",
        "evaluator_pair_files": {
            "calibration": "train.json",
            "evaluation": "eval.json",
            "export_root": "corpus/reanalysis-v1/outputs",
            "address_format": "address-key from pseudo JSON",
        },
        "holdout_releases": {key: list(value) for key, value in HOLDOUT_RELEASES.items()},
        "reference_releases": {key: list(value) for key, value in REFERENCE_RELEASES.items()},
        "training_families": train_families,
        "evaluation_only_family_note": "Mbed TLS has two package versions only; its held-out release is evaluated externally and is not used for training.",
        "filters": {
            "nonempty_decompilation": True, "min_size": 20, "min_basic_blocks": 2,
            "unique_name_within_binary": True, "trusted_exported_symbol": True,
            "common_imports_and_runtime_symbols_removed": True,
            "negative_same_opcode_hash_excluded": True,
            "function_name_anonymization": "function_names",
        },
        "inputs": [{
            "historical_export": row["historical_export"],
            "binary_sha256": row["binary_sha256"],
            "package_sha256": row["package_sha256"],
        } for row in rows if row.get("status") == "ghidra_complete"],
    }
    (output_dir / "manifest.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(counts, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
