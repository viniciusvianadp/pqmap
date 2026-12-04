#!/usr/bin/env python3
"""Audit extracted distribution package libraries for the v2 corpus.

For each expected library path in package-acquisition-v2.csv, this records the
package archive hash check, symlink chain, resolved payload file, ELF metadata,
and content hash. It does not modify package archives or extracted files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path


REQUIRED = {
    "candidate_id", "family", "distribution", "release", "target_arch",
    "package_filename", "package_sha256", "library_paths", "status",
}
OUTPUT_FIELDS = [
    "candidate_id", "family", "component", "distribution", "release",
    "target_arch", "package_name", "package_version_release",
    "package_filename", "package_archive_sha256_expected",
    "package_archive_sha256_actual", "package_archive_hash_status",
    "expected_library_path", "path_status", "symlink_chain",
    "resolved_payload_path", "binary_sha256", "duplicate_binary_group",
    "elf_class", "elf_machine", "elf_build_id", "readelf_status",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_payload_path(root: Path, relative: str) -> tuple[Path | None, str, str]:
    """Resolve package symlinks as if root were the extracted filesystem root."""
    root = root.resolve()
    current = root / relative.lstrip("/")
    links: list[str] = []
    seen: set[str] = set()
    for _ in range(40):
        key = str(current)
        if key in seen:
            return None, "symlink_loop", " -> ".join(links)
        seen.add(key)
        if not current.is_symlink():
            if not current.exists():
                return None, "missing", " -> ".join(links)
            try:
                current.relative_to(root)
            except ValueError:
                return None, "symlink_escapes_payload", " -> ".join(links)
            return current, ("symlink_resolved" if links else "regular_file"), " -> ".join(links)
        target = os.readlink(current)
        links.append(f"{current.relative_to(root)} -> {target}")
        if target.startswith("/"):
            current = root / target.lstrip("/")
        else:
            current = current.parent / target
        current = Path(os.path.normpath(str(current)))
        try:
            current.relative_to(root)
        except ValueError:
            return None, "symlink_escapes_payload", " -> ".join(links)
    return None, "symlink_depth_exceeded", " -> ".join(links)


def elf_metadata(path: Path) -> tuple[str, str, str, str]:
    readelf = shutil.which("readelf")
    if not readelf:
        return "", "", "", "readelf_missing"
    result = subprocess.run(
        [readelf, "-h", "-n", str(path)], text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    text = result.stdout
    elf_class = re.search(r"^\s*Class:\s*(.+)$", text, re.MULTILINE)
    machine = re.search(r"^\s*Machine:\s*(.+)$", text, re.MULTILINE)
    build_id = re.search(r"Build ID:\s*([0-9a-fA-F]+)", text)
    status = "ok" if result.returncode == 0 and "ELF Header:" in text else "not_elf_or_readelf_error"
    if result.returncode != 0 and result.stderr:
        status += ": " + result.stderr.strip().replace("\n", " ")[:240]
    return (
        elf_class.group(1).strip() if elf_class else "",
        machine.group(1).strip() if machine else "",
        build_id.group(1).lower() if build_id else "",
        status,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("artifact_root", type=Path,
                        help="distribution-packages-v2 directory containing packages/ and extracted/")
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()

    with args.manifest.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = REQUIRED - set(reader.fieldnames or [])
        if missing:
            parser.error(f"manifest missing columns: {', '.join(sorted(missing))}")
        rows = list(reader)

    readelf_available = shutil.which("readelf") is not None
    package_root = args.artifact_root / "packages"
    extracted_root = args.artifact_root / "extracted"
    output_rows: list[dict[str, str]] = []

    for row in rows:
        if row["status"] != "candidate_hash_verified":
            continue
        package_path = (package_root / row["distribution"] / row["release"] /
                        row["target_arch"] / row["package_filename"])
        expected_package_hash = row["package_sha256"].strip().lower()
        actual_package_hash = sha256(package_path) if package_path.is_file() else ""
        archive_status = (
            "verified" if actual_package_hash and actual_package_hash == expected_package_hash
            else "missing" if not actual_package_hash
            else "mismatch"
        )
        payload_root = (extracted_root / row["distribution"] / row["release"] /
                        row["candidate_id"])

        paths = [p.strip() for p in row["library_paths"].split(";") if p.strip()]
        for expected_path in paths:
            resolved, path_status, chain = resolve_payload_path(payload_root, expected_path)
            binary_hash = sha256(resolved) if resolved and resolved.is_file() else ""
            elf_class, machine, build_id, readelf_status = (
                elf_metadata(resolved) if resolved and resolved.is_file()
                else ("", "", "", "not_checked")
            )
            output_rows.append({
                "candidate_id": row["candidate_id"],
                "family": row["family"],
                "component": row.get("component", ""),
                "distribution": row["distribution"],
                "release": row["release"],
                "target_arch": row["target_arch"],
                "package_name": row.get("package_name", ""),
                "package_version_release": row.get("package_version_release", ""),
                "package_filename": row["package_filename"],
                "package_archive_sha256_expected": expected_package_hash,
                "package_archive_sha256_actual": actual_package_hash,
                "package_archive_hash_status": archive_status,
                "expected_library_path": expected_path,
                "path_status": path_status,
                "symlink_chain": chain,
                "resolved_payload_path": str(resolved.relative_to(payload_root.resolve())) if resolved else "",
                "binary_sha256": binary_hash,
                "duplicate_binary_group": "",
                "elf_class": elf_class,
                "elf_machine": machine,
                "elf_build_id": build_id,
                "readelf_status": readelf_status,
            })

    # Same content hash means the same binary bytes, including symlink aliases.
    hashes: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(output_rows):
        if row["binary_sha256"]:
            hashes[row["binary_sha256"]].append(index)
    for binary_hash, indices in hashes.items():
        if len(indices) > 1:
            group = f"sha256:{binary_hash}"
            for index in indices:
                output_rows[index]["duplicate_binary_group"] = group

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"Audit rows: {len(output_rows)}")
    print(f"readelf available: {readelf_available}")
    print(f"Wrote: {args.output_csv}")
    print("Archive hash status counts:")
    for status in sorted({r["package_archive_hash_status"] for r in output_rows}):
        print(f"  {status}: {sum(r['package_archive_hash_status'] == status for r in output_rows)}")
    print("Library path status counts:")
    for status in sorted({r["path_status"] for r in output_rows}):
        print(f"  {status}: {sum(r['path_status'] == status for r in output_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
