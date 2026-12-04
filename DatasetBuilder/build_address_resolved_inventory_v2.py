#!/usr/bin/env python3
"""Build v2 endpoint inventory and cross-version identity availability."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    from . import build_pairs as common
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from DatasetBuilder import build_pairs as common


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def component_for(row: dict[str, str], binary: str) -> str:
    name = Path(binary).name
    if row["family"] == "openssl":
        if name.startswith("libcrypto"):
            return "libcrypto"
        if name.startswith("libssl"):
            return "libssl"
        raise ValueError(f"Cannot identify OpenSSL component from {name}")
    package = row["package_name"]
    for prefix in ("libmbedcrypto", "libmbedtls", "libmbedx509", "libhogweed", "libnettle"):
        if package.startswith(prefix):
            return prefix
    raise ValueError(f"Cannot identify component for {package} / {name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis_manifest", type=Path)
    parser.add_argument("address_details", type=Path)
    parser.add_argument("endpoint_csv", type=Path)
    parser.add_argument("availability_csv", type=Path)
    args = parser.parse_args()

    analysis_rows = {str(Path(r["output_json"]).resolve()): r for r in read_csv(args.analysis_manifest)
                     if r.get("status") == "completed"}
    detail_rows = read_csv(args.address_details)
    pseudo_cache: dict[str, dict[str, Any]] = {}
    endpoints: list[dict[str, Any]] = []
    # Candidate release build -> canonical identity set. Hash keys protect
    # against accidental duplicate representations of an identical binary.
    builds: dict[tuple[str, str, str, str, str], dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    seen_endpoint_keys: set[tuple[str, str, str]] = set()

    for row in detail_rows:
        if row["address_audit_status"] not in {
            "unique_name_address_agrees", "address_resolves_duplicate_name"
        } or int(row["same_name_address_match_count"]) != 1:
            continue
        manifest = analysis_rows.get(str(Path(row["pseudo_output"]).resolve()))
        if not manifest:
            raise ValueError(f"No completed analysis manifest row for {row['source_candidate_ids']}")
        pseudo_path = str(Path(row["pseudo_output"]).resolve())
        data = pseudo_cache.get(pseudo_path)
        if data is None:
            data = json.loads(Path(pseudo_path).read_text(encoding="utf-8"))
            pseudo_cache[pseudo_path] = data
        addr = row["same_name_matching_addresses"].split(";")[0]
        record = data.get(addr)
        if not isinstance(record, dict):
            raise ValueError(f"Resolved Ghidra record not found at {addr}: {pseudo_path}")
        symbol_name = row["symbol_name"]
        code = str(record.get("decompiled_code") or "").strip()
        size = int(record.get("size") or 0)
        blocks = int(record.get("bb_num") or 0)
        if not (code and size >= 20 and blocks >= 2
                and common.is_trusted_symbol_name(symbol_name, drop_common_imports=True)
                and not common.is_runtime_name(symbol_name)
                and symbol_name not in common.COMMON_IMPORTED_NAMES):
            continue

        binary_name = Path(manifest["input_binary"]).name
        component = component_for(row, binary_name)
        endpoint_key = (row["binary_sha256"], component, symbol_name)
        if endpoint_key in seen_endpoint_keys:
            continue
        seen_endpoint_keys.add(endpoint_key)
        canonical_id = f"{component}:{symbol_name}"
        endpoint = {
            "source_candidate_ids": row["source_candidate_ids"],
            "family": row["family"], "component": component,
            "distribution": row["distribution"], "release": row["release"],
            "target_arch": row["target_arch"], "package_name": row["package_name"],
            "package_version_release": row["package_version_release"],
            "binary_sha256": row["binary_sha256"], "input_build_id": manifest["input_build_id"],
            "symbol_name": symbol_name, "canonical_id": canonical_id,
            "elf_symbol_value": row["symbol_value"], "ghidra_address": addr,
            "size": size, "bb_num": blocks,
            "hashopcodes": str(record.get("hashopcodes") or ""),
            "decompiled_code": code,
        }
        endpoints.append(endpoint)
        build_key = (row["family"], component, row["distribution"], row["target_arch"], row["binary_sha256"])
        builds[build_key][row["package_version_release"]].add(canonical_id)

    # Group package binaries by release identity; a release group may contain
    # one binary per component, so pair statistics are computed per component.
    by_component: dict[tuple[str, str, str, str], dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for (family, component, distro, arch, binary_hash), versions in builds.items():
        for version, ids in versions.items():
            by_component[(family, component, distro, arch)][version].update(ids)

    availability: list[dict[str, Any]] = []
    for (family, component, distro, arch), version_sets in sorted(by_component.items()):
        versions = sorted(version_sets)
        for i, left_version in enumerate(versions):
            for right_version in versions[i + 1:]:
                left, right = version_sets[left_version], version_sets[right_version]
                common_ids = left & right
                availability.append({
                    "family": family, "component": component, "distribution": distro,
                    "target_arch": arch, "build_a": left_version, "build_b": right_version,
                    "eligible_ids_a": len(left), "eligible_ids_b": len(right),
                    "shared_positive_identities": len(common_ids),
                    "possible_cross_version_negative_pairs": len(left) * len(right) - len(common_ids),
                    "shared_identity_examples": ";".join(sorted(common_ids)[:20]),
                })

    endpoint_cols = ["source_candidate_ids", "family", "component", "distribution", "release", "target_arch",
                     "package_name", "package_version_release", "binary_sha256", "input_build_id", "symbol_name",
                     "canonical_id", "elf_symbol_value", "ghidra_address", "size", "bb_num", "hashopcodes",
                     "decompiled_code"]
    availability_cols = ["family", "component", "distribution", "target_arch", "build_a", "build_b",
                         "eligible_ids_a", "eligible_ids_b", "shared_positive_identities",
                         "possible_cross_version_negative_pairs", "shared_identity_examples"]
    write_csv(args.endpoint_csv, endpoints, endpoint_cols)
    write_csv(args.availability_csv, availability, availability_cols)
    print(f"Address-resolved eligible endpoints: {len(endpoints)}")
    print(f"Component/version pairs with two builds: {len(availability)}")
    print(f"Endpoint inventory: {args.endpoint_csv}")
    print(f"Pair availability: {args.availability_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
