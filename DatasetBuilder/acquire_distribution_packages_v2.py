#!/usr/bin/env python3
"""Download hash-pinned v2 Debian candidates and extract without installing.

The script acquires only rows with status ``candidate_hash_verified`` from the
v2 planning CSV. Each archive is SHA-256 checked before it is retained or
extracted. Per-row failures are recorded and do not prevent later rows from
being attempted.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse


REQUIRED = {
    "candidate_id", "family", "distribution", "release", "target_arch",
    "package_name", "package_version_release", "package_filename",
    "package_url", "package_sha256", "library_paths", "status",
}
ACQUIRE_STATUS = "candidate_hash_verified"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, target: Path, expected: str) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        actual = sha256(target)
        if actual == expected:
            return "existing_verified"
        target.unlink()

    with tempfile.NamedTemporaryFile(
        dir=target.parent, prefix=target.name + ".", suffix=".part", delete=False
    ) as tmp:
        temp_path = Path(tmp.name)
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "dejina-corpus-acquisition/2"})
        with urllib.request.urlopen(request, timeout=120) as response, temp_path.open("wb") as out:
            final_url = response.geturl()
            shutil.copyfileobj(response, out)
        actual = sha256(temp_path)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch: expected {expected}, got {actual}")
        temp_path.replace(target)
        return final_url
    finally:
        temp_path.unlink(missing_ok=True)


def extract_deb(package_path: Path, destination: Path) -> None:
    """Extract a Debian archive using dpkg-deb or libarchive's bsdtar."""
    dpkg_deb = shutil.which("dpkg-deb")
    if dpkg_deb:
        subprocess.run([dpkg_deb, "-x", str(package_path), str(destination)], check=True)
        return
    bsdtar = shutil.which("bsdtar")
    if not bsdtar:
        raise RuntimeError("Neither dpkg-deb nor bsdtar is available to extract .deb archives")
    with tempfile.TemporaryDirectory() as temp:
        archive_root = Path(temp)
        subprocess.run([bsdtar, "-xf", str(package_path), "-C", str(archive_root)], check=True)
        data_archives = sorted(archive_root.glob("data.tar*"))
        if len(data_archives) != 1:
            raise RuntimeError(f"Expected one data.tar payload in {package_path.name}; found {data_archives}")
        subprocess.run([bsdtar, "-xf", str(data_archives[0]), "-C", str(destination)], check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()

    with args.manifest.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = REQUIRED - set(reader.fieldnames or [])
        if missing:
            parser.error(f"manifest missing columns: {', '.join(sorted(missing))}")
        rows = list(reader)

    selected = [row for row in rows if row["status"] == ACQUIRE_STATUS]
    skipped = len(rows) - len(selected)
    if not selected:
        raise SystemExit("No candidate_hash_verified rows to acquire.")
    if shutil.which("dpkg-deb") is None and shutil.which("bsdtar") is None:
        raise SystemExit("Need dpkg-deb or bsdtar to extract .deb archives.")

    packages = args.output_dir / "packages"
    extracted = args.output_dir / "extracted"
    packages.mkdir(parents=True, exist_ok=True)
    extracted.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "acquisition-log.jsonl"
    failures = 0
    print(f"Pinned candidates: {len(selected)}; skipped (pending/blocked): {skipped}")

    with log_path.open("a", encoding="utf-8") as log:
        for row in selected:
            timestamp = datetime.now(timezone.utc).isoformat()
            record = {
                "timestamp_utc": timestamp,
                "candidate_id": row["candidate_id"],
                "family": row["family"],
                "distribution": row["distribution"],
                "release": row["release"],
                "target_arch": row["target_arch"],
                "package_name": row["package_name"],
                "package_version_release": row["package_version_release"],
                "expected_sha256": row["package_sha256"].strip().lower(),
                "package_url": row["package_url"].strip(),
            }
            try:
                url = record["package_url"]
                expected = record["expected_sha256"]
                filename = row["package_filename"].strip()
                if not url or not filename or len(expected) != 64:
                    raise ValueError("missing package URL/filename or malformed SHA-256")
                if Path(urlparse(url).path).name != filename:
                    raise ValueError("package_filename does not match URL filename")
                if urlparse(url).scheme != "https":
                    raise ValueError("package URL must use HTTPS")

                package_path = packages / row["distribution"] / row["release"] / row["target_arch"] / filename
                download_result = download(url, package_path, expected)
                record["download_result"] = download_result
                record["package_path"] = str(package_path)
                record["actual_sha256"] = sha256(package_path)

                destination = extracted / row["distribution"] / row["release"] / row["candidate_id"]
                if not destination.exists():
                    with tempfile.TemporaryDirectory(dir=destination.parent if destination.parent.exists() else extracted) as temp:
                        temp_dir = Path(temp) / "payload"
                        temp_dir.mkdir()
                        extract_deb(package_path, temp_dir)
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(temp_dir), str(destination))

                expected_paths = [p for p in row["library_paths"].split(";") if p]
                present = [p for p in expected_paths if (destination / p.lstrip("/")).exists()]
                record["extracted_path"] = str(destination)
                record["expected_library_paths"] = expected_paths
                record["found_library_paths"] = present
                record["status"] = "extracted_expected_paths_found" if len(present) == len(expected_paths) else "extracted_path_review_needed"
                print(f"{record['status']}: {row['candidate_id']} (files {len(present)}/{len(expected_paths)})")
            except Exception as exc:  # retain an audit trail and continue other packages
                failures += 1
                record["status"] = "failed"
                record["error"] = f"{type(exc).__name__}: {exc}"
                print(f"FAILED: {row['candidate_id']}: {record['error']}")
            log.write(json.dumps(record, sort_keys=True) + "\n")
            log.flush()

    print(f"Archives: {packages}")
    print(f"Extracted payloads: {extracted}")
    print(f"Acquisition log: {log_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
