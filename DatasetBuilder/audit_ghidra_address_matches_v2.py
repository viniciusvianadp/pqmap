#!/usr/bin/env python3
"""Check whether ELF symbol virtual addresses disambiguate Ghidra name matches."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def as_int(value: Any) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(text, 16)
    except ValueError:
        return None


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mapping_csv", type=Path, help="symbol-mapping-v2.csv")
    parser.add_argument("details_csv", type=Path)
    parser.add_argument("summary_csv", type=Path)
    parser.add_argument("--ghidra-image-base", type=lambda value: int(value, 0), default=0x100000,
                        help="Ghidra ELF image base; v2 imports use 0x100000")
    args = parser.parse_args()

    details: list[dict[str, Any]] = []
    cache: dict[str, tuple[dict[str, list[tuple[str, dict[str, Any]]]], dict[int, list[tuple[str, dict[str, Any]]]]]] = {}
    for row in read_csv(args.mapping_csv):
        pseudo_path = str(Path(row["pseudo_output"]).resolve())
        if pseudo_path not in cache:
            data = json.loads(Path(pseudo_path).read_text(encoding="utf-8"))
            by_name: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
            by_addr: dict[int, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
            for key, rec in data.items():
                if not isinstance(rec, dict):
                    continue
                key_addr = as_int(key)
                start_addr = as_int(rec.get("start_effective_addr"))
                item = (str(key), rec)
                name = str(rec.get("name") or "")
                if name:
                    by_name[name].append(item)
                # The JSON key is the Ghidra entry point; retain effective
                # starts as an additional lookup for exports that encode them.
                for addr in {key_addr, start_addr} - {None}:
                    by_addr[addr].append(item)
            cache[pseudo_path] = (by_name, by_addr)
        by_name, by_addr = cache[pseudo_path]
        name = row["symbol_name"]
        symbol_value = as_int(row["symbol_value"])
        ghidra_value = symbol_value + args.ghidra_image_base if symbol_value is not None else None
        named = by_name.get(name, [])
        address_candidates = by_addr.get(ghidra_value, []) if ghidra_value is not None else []
        # A record can be indexed by both its key and effective start; dedupe.
        address_candidates = list({addr: rec for addr, rec in address_candidates}.items())
        named_address_matches = [(addr, rec) for addr, rec in named
                                 if ghidra_value is not None and
                                 ghidra_value in {as_int(addr), as_int(rec.get("start_effective_addr"))}]
        if len(named) > 1 and len(named_address_matches) == 1:
            status = "address_resolves_duplicate_name"
        elif len(named) > 1 and len(named_address_matches) > 1:
            status = "duplicate_name_still_ambiguous_at_address"
        elif len(named) > 1:
            status = "duplicate_name_address_mismatch"
        elif len(named) == 1 and len(named_address_matches) == 1:
            status = "unique_name_address_agrees"
        elif len(named) == 1:
            status = "unique_name_address_mismatch"
        elif address_candidates:
            status = "address_maps_to_different_name"
        else:
            status = "no_record_at_symbol_address"
        details.append({
            **{k: row.get(k, "") for k in ("source_candidate_ids", "family", "component", "distribution",
                                               "release", "target_arch", "package_name", "package_version_release",
                                               "binary_sha256", "symbol_name_raw", "symbol_name", "symbol_value",
                                               "symbol_type", "mapping_status")},
            "pseudo_output": pseudo_path,
            "ghidra_image_base": hex(args.ghidra_image_base),
            "ghidra_address_expected": hex(ghidra_value) if ghidra_value is not None else "",
            "same_name_record_count": len(named),
            "same_name_address_match_count": len(named_address_matches),
            "same_name_matching_addresses": ";".join(addr for addr, _ in named_address_matches),
            "records_at_symbol_address": len(address_candidates),
            "address_record_names": ";".join(sorted({str(rec.get("name") or "") for _, rec in address_candidates})),
            "address_record_addresses": ";".join(addr for addr, _ in address_candidates),
            "address_audit_status": status,
        })

    counts = Counter(row["address_audit_status"] for row in details)
    summary: list[dict[str, Any]] = [{"scope": "all", "status": key, "symbols": value}
                                    for key, value in sorted(counts.items())]
    for family in sorted({row["family"] for row in details}):
        fam_rows = [row for row in details if row["family"] == family]
        fam_counts = Counter(row["address_audit_status"] for row in fam_rows)
        summary.extend({"scope": family, "status": key, "symbols": value}
                       for key, value in sorted(fam_counts.items()))

    args.details_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.details_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    args.summary_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.summary_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["scope", "status", "symbols"])
        writer.writeheader()
        writer.writerows(summary)

    print(f"Symbol entries audited: {len(details)}")
    for status, count in sorted(counts.items()):
        print(f"{status}: {count}")
    print(f"Details: {args.details_csv}")
    print(f"Summary: {args.summary_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
