#!/usr/bin/env python3
"""Run the repository Ghidra pseudo exporter on audited v2 package binaries."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
import traceback
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_unique_binaries(audit_csv: Path) -> list[dict[str, str]]:
    with audit_csv.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    candidates: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row.get("package_archive_hash_status") != "verified":
            continue
        if row.get("path_status") != "regular_file":
            continue
        if row.get("readelf_status") != "ok" or not row.get("binary_sha256"):
            continue
        candidates[row["binary_sha256"]].append(row)

    unique = []
    for binary_hash, records in sorted(candidates.items()):
        source = records[0]
        source["binary_sha256"] = binary_hash
        source["source_candidate_ids"] = ";".join(sorted({r["candidate_id"] for r in records}))
        source["source_zip_member"] = (
            "distribution-packages-v2/extracted/"
            f"{source['distribution']}/{source['release']}/{source['candidate_id']}/"
            f"{source['resolved_payload_path']}"
        )
        unique.append(source)
    return unique


def write_summary(path: Path, rows: list[dict[str, str]]) -> None:
    fields = [
        "binary_sha256", "source_candidate_ids", "family", "component",
        "distribution", "release", "target_arch", "package_name",
        "package_version_release", "source_zip_member", "input_binary",
        "input_build_id", "output_json", "function_records", "status",
        "started_utc", "finished_utc", "duration_seconds", "ghidra_version",
        "java_version", "error",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit_csv", type=Path)
    parser.add_argument("source_zip", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--headless", default=os.environ.get("GHIDRA_HEADLESS", "/opt/ghidra/support/analyzeHeadless"))
    parser.add_argument("--timeout-per-binary", type=int, default=7200)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root))
    from Analyzer.GhidraAnalyzer import GhidraAnalyzer, AnalyzerError

    output_dir = args.output_dir.resolve()
    input_dir = output_dir / "inputs"
    export_dir = output_dir / "exports"
    log_dir = output_dir / "logs"
    tmp_dir = output_dir / "ghidra-tmp"
    cache_dir = output_dir / "ghidra-cache"
    user_home = Path("/tmp/ghidra-v2-user-home").resolve()
    config_home = Path("/tmp/ghidra-v2-config").resolve()
    java_tmp = Path("/tmp/ghidra-v2-java-tmp").resolve()
    for directory in (input_dir, export_dir, log_dir, tmp_dir, cache_dir, user_home, config_home, java_tmp):
        directory.mkdir(parents=True, exist_ok=True)

    unique = load_unique_binaries(args.audit_csv)
    if not unique:
        raise SystemExit("No verified unique binaries found in the audit CSV.")

    java_opts = f"-Duser.home={user_home} -Djava.io.tmpdir={java_tmp}"
    analyzer = GhidraAnalyzer(
        headless_path=args.headless,
        script_path=str(repo_root / "Analyzer" / "ExportPseudo.java"),
        tmp_dir=str(tmp_dir),
        cache_dir=str(cache_dir),
        java_opts=java_opts,
        extra_env={"XDG_CONFIG_HOME": str(config_home)},
        keep_project=False,
    )

    ghidra_version = "12.2 DEV (local /opt/ghidra)"
    java_version = platform.java_ver()[0] or "see java -version"
    manifest_path = output_dir / "analysis-manifest-v2.csv"
    results: list[dict[str, str]] = []

    print(f"Unique binaries selected: {len(unique)}")
    print(f"Output directory: {output_dir}")
    with zipfile.ZipFile(args.source_zip) as archive:
        members = set(archive.namelist())
        for index, row in enumerate(unique, 1):
            digest = row["binary_sha256"]
            candidate_id = row["candidate_id"]
            member = row["source_zip_member"]
            stem = Path(member).name
            binary_input = input_dir / digest[:16] / stem
            binary_input.parent.mkdir(parents=True, exist_ok=True)
            output_json = export_dir / row["family"] / row["release"] / f"{candidate_id}__{stem}_pseudo.json"
            library_label = f"{row['family']}::{row.get('component', '')}"
            result = {
                "binary_sha256": digest,
                "source_candidate_ids": row["source_candidate_ids"],
                "family": row["family"],
                "component": row.get("component", ""),
                "distribution": row["distribution"],
                "release": row["release"],
                "target_arch": row["target_arch"],
                "package_name": row.get("package_name", ""),
                "package_version_release": row.get("package_version_release", ""),
                "source_zip_member": member,
                "input_binary": str(binary_input),
                "input_build_id": row.get("elf_build_id", ""),
                "output_json": str(output_json),
                "function_records": "",
                "status": "pending",
                "started_utc": "",
                "finished_utc": "",
                "duration_seconds": "",
                "ghidra_version": ghidra_version,
                "java_version": java_version,
                "error": "",
            }

            try:
                if member not in members:
                    raise FileNotFoundError(f"ZIP member missing: {member}")
                payload = archive.read(member)
                actual = sha256_bytes(payload)
                if actual != digest:
                    raise ValueError(f"input binary hash mismatch: expected {digest}, got {actual}")
                if binary_input.exists() and sha256_file(binary_input) != digest:
                    raise ValueError(f"existing input has wrong hash: {binary_input}")
                if not binary_input.exists():
                    binary_input.write_bytes(payload)

                if output_json.exists():
                    existing = json.loads(output_json.read_text(encoding="utf-8"))
                    if isinstance(existing, dict) and existing:
                        result["function_records"] = str(len(existing))
                        result["status"] = "already_completed"
                        results.append(result)
                        write_summary(manifest_path, results)
                        print(f"[{index}/{len(unique)}] already complete: {candidate_id} ({len(existing)} records)")
                        continue

                print(f"[{index}/{len(unique)}] analyzing {candidate_id} ({digest[:12]})", flush=True)
                start = datetime.now(timezone.utc)
                tick = time.monotonic()
                result["started_utc"] = start.isoformat()
                analysis = analyzer.analyze(
                    str(binary_input), str(output_json), timeout=args.timeout_per_binary
                )
                duration = time.monotonic() - tick
                result["finished_utc"] = datetime.now(timezone.utc).isoformat()
                result["duration_seconds"] = f"{duration:.3f}"
                parsed = json.loads(Path(analysis.pseudo_path).read_text(encoding="utf-8"))
                if not isinstance(parsed, dict):
                    raise ValueError(f"export root is {type(parsed).__name__}, expected object")
                result["function_records"] = str(len(parsed))
                result["status"] = "completed"
                print(f"    completed: {len(parsed)} function records in {duration:.1f}s", flush=True)
            except Exception as exc:
                result["finished_utc"] = datetime.now(timezone.utc).isoformat()
                result["status"] = "failed"
                result["error"] = f"{type(exc).__name__}: {exc}"
                detail_path = log_dir / f"{digest[:16]}.error.txt"
                detail_path.write_text(traceback.format_exc(), encoding="utf-8")
                print(f"    FAILED: {result['error']}", flush=True)
            results.append(result)
            write_summary(manifest_path, results)

    print(f"Analysis manifest: {manifest_path}")
    print(f"Exports: {export_dir}")
    failed = sum(row["status"] == "failed" for row in results)
    print(f"Completed/already completed: {len(results) - failed}/{len(unique)}; failed: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
