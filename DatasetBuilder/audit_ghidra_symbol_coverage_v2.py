#!/usr/bin/env python3
"""Audit v2 Ghidra exports against defined dynamic ELF function symbols.

Uses the same symbol eligibility rule as build_distribution_pairs.py and emits
one binary summary plus a detailed row for each exported FUNC/IFUNC symbol.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from . import build_pairs as common
except ImportError:  # direct script execution from repository root
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from DatasetBuilder import build_pairs as common


SYMBOL_RE = re.compile(
    r"^\s*(\d+):\s+([0-9a-fA-F]+)\s+(\d+)\s+(FUNC|IFUNC)\s+"
    r"(\S+)\s+(\S+)\s+(\S+)\s+(\S+)"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_dynamic_symbols(readelf: str, binary: Path) -> list[dict[str, str]]:
    result = subprocess.run(
        [readelf, "--dyn-syms", "--wide", str(binary)], check=True,
        capture_output=True, text=True,
    )
    rows = []
    for line in result.stdout.splitlines():
        match = SYMBOL_RE.match(line)
        if not match:
            continue
        index, value, size, kind, bind, visibility, section, raw_name = match.groups()
        if section == "UND" or bind not in {"GLOBAL", "WEAK"} or visibility not in {"DEFAULT", "PROTECTED"}:
            continue
        name = raw_name.split("@", 1)[0]
        if name:
            rows.append({
                "symbol_index": index, "symbol_value": value.lower(),
                "symbol_size": size, "symbol_type": kind,
                "symbol_binding": bind, "symbol_visibility": visibility,
                "symbol_name_raw": raw_name, "symbol_name": name,
            })
    return rows


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis_manifest", type=Path)
    parser.add_argument("summary_csv", type=Path)
    parser.add_argument("mapping_csv", type=Path)
    parser.add_argument("--readelf", default=shutil.which("readelf"))
    args = parser.parse_args()
    if not args.readelf:
        raise SystemExit("readelf is required (provided by binutils)")

    summaries: list[dict[str, Any]] = []
    mappings: list[dict[str, Any]] = []
    for row in read_csv(args.analysis_manifest):
        if row.get("status") != "completed":
            continue
        binary = Path(row["input_binary"]).resolve()
        export = Path(row["output_json"]).resolve()
        if not binary.is_file() or not export.is_file():
            raise FileNotFoundError(f"Missing binary or Ghidra export: {binary} / {export}")
        binary_hash = sha256(binary)
        if row.get("binary_sha256") and binary_hash != row["binary_sha256"]:
            raise ValueError(f"Binary SHA-256 mismatch: {binary}")
        data = json.loads(export.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Expected address-keyed Ghidra JSON: {export}")
        valid_records = [(str(addr), rec) for addr, rec in data.items() if isinstance(rec, dict)]
        names = [str(rec.get("name") or "") for _, rec in valid_records]
        name_counts = Counter(name for name in names if name)
        unique_records = {name: (addr, rec) for addr, rec in valid_records
                          for name in [str(rec.get("name") or "")]
                          if name and name_counts[name] == 1}
        symbols = read_dynamic_symbols(args.readelf, binary)
        symbol_names = {sym["symbol_name"] for sym in symbols}
        matched_names = symbol_names & unique_records.keys()
        empty_code_matches = 0
        eligible = 0
        for name in matched_names:
            addr, rec = unique_records[name]
            code = str(rec.get("decompiled_code") or "").strip()
            size = int(rec.get("size") or 0)
            blocks = int(rec.get("bb_num") or 0)
            if not code:
                empty_code_matches += 1
            if (code and size >= 20 and blocks >= 2
                    and common.is_trusted_symbol_name(name, drop_common_imports=True)
                    and not common.is_runtime_name(name)
                    and name not in common.COMMON_IMPORTED_NAMES):
                eligible += 1

        for sym in symbols:
            name = sym["symbol_name"]
            count = name_counts.get(name, 0)
            record = unique_records.get(name) if count == 1 else None
            if count == 0:
                status = "no_ghidra_name_match"
            elif count > 1:
                status = "ambiguous_ghidra_name"
            else:
                code = str(record[1].get("decompiled_code") or "").strip()
                size = int(record[1].get("size") or 0)
                blocks = int(record[1].get("bb_num") or 0)
                trusted = (common.is_trusted_symbol_name(name, drop_common_imports=True)
                           and not common.is_runtime_name(name)
                           and name not in common.COMMON_IMPORTED_NAMES)
                status = "eligible_endpoint" if code and size >= 20 and blocks >= 2 and trusted else "matched_filtered"
            mappings.append({
                **{key: row.get(key, "") for key in (
                    "source_candidate_ids", "family", "component", "distribution", "release",
                    "target_arch", "package_name", "package_version_release", "input_build_id")},
                "binary_sha256": binary_hash, "pseudo_output": str(export),
                **sym, "ghidra_match_count": count,
                "ghidra_address": record[0] if record else "",
                "ghidra_name": name if record else "",
                "ghidra_size": record[1].get("size", "") if record else "",
                "ghidra_bb_num": record[1].get("bb_num", "") if record else "",
                "decompilation_nonempty": bool(str(record[1].get("decompiled_code") or "").strip()) if record else False,
                "mapping_status": status,
            })

        summaries.append({
            **{key: row.get(key, "") for key in (
                "source_candidate_ids", "family", "component", "distribution", "release",
                "target_arch", "package_name", "package_version_release", "input_build_id")},
            "binary_sha256": binary_hash, "binary_path": str(binary),
            "pseudo_output": str(export), "pseudo_sha256": sha256(export),
            "function_records": len(valid_records),
            "named_ghidra_records": sum(bool(name) for name in names),
            "unique_named_ghidra_records": len(unique_records),
            "duplicate_ghidra_names": sum(count > 1 for count in name_counts.values()),
            "defined_dynamic_func_ifunc_symbols": len(symbols),
            "distinct_dynamic_symbol_names": len(symbol_names),
            "matched_unique_names": len(matched_names),
            "unmatched_symbol_records": sum(name not in name_counts for name in (s["symbol_name"] for s in symbols)),
            "ambiguous_symbol_records": sum(name_counts.get(s["symbol_name"], 0) > 1 for s in symbols),
            "matched_empty_decompilation": empty_code_matches,
            "eligible_endpoint_functions": eligible,
        })

    summary_cols = ["source_candidate_ids", "family", "component", "distribution", "release", "target_arch",
                    "package_name", "package_version_release", "input_build_id", "binary_sha256", "binary_path",
                    "pseudo_output", "pseudo_sha256", "function_records", "named_ghidra_records",
                    "unique_named_ghidra_records", "duplicate_ghidra_names", "defined_dynamic_func_ifunc_symbols",
                    "distinct_dynamic_symbol_names", "matched_unique_names", "unmatched_symbol_records",
                    "ambiguous_symbol_records", "matched_empty_decompilation", "eligible_endpoint_functions"]
    mapping_cols = ["source_candidate_ids", "family", "component", "distribution", "release", "target_arch",
                    "package_name", "package_version_release", "input_build_id", "binary_sha256", "pseudo_output",
                    "symbol_index", "symbol_value", "symbol_size", "symbol_type", "symbol_binding",
                    "symbol_visibility", "symbol_name_raw", "symbol_name", "ghidra_match_count", "ghidra_address",
                    "ghidra_name", "ghidra_size", "ghidra_bb_num", "decompilation_nonempty", "mapping_status"]
    write_csv(args.summary_csv, summaries, summary_cols)
    write_csv(args.mapping_csv, mappings, mapping_cols)
    print(f"Binaries summarized: {len(summaries)}")
    print(f"Exported symbols mapped: {len(mappings)}")
    print(f"Summary: {args.summary_csv}")
    print(f"Symbol mapping: {args.mapping_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
