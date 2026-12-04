"""Resolve amd64 archive pins from distribution indexes and extract the packages."""
import argparse
import csv
import gzip
import hashlib
import lzma
from pathlib import Path
import subprocess
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path("corpus/reanalysis-v2/fresh-test-acquisition-v2")
UBUNTU = "https://archive.ubuntu.com/ubuntu"
SOURCES = (
    (UBUNTU, "resolute", "main", "gz", {"libnettle8t64", "libhogweed6t64"}),
    (UBUNTU, "noble-updates", "main", "gz", {"libssl3t64"}),
    ("https://deb.debian.org/debian", "sid", "main", "xz", {"libmbedcrypto16"}),
)


def fetch(url):
    with urlopen(url, timeout=120) as response:
        return response.read()


def fetch_archive(url):
    candidates = [url]
    for origin, mirror in (
        ("https://archive.ubuntu.com/ubuntu/", "https://mirrors.kernel.org/ubuntu/"),
        ("https://deb.debian.org/debian/", "https://ftp.debian.org/debian/"),
    ):
        if url.startswith(origin):
            candidates.append(mirror + url[len(origin):])
    failures = []
    for candidate in candidates:
        print(f"Downloading {candidate}", flush=True)
        try:
            return fetch(candidate)
        except (URLError, TimeoutError) as exc:
            failures.append(f"{candidate}: {exc}")
    raise SystemExit("Archive download failed:\n" + "\n".join(failures))


TRAINING_SOURCES = (
    (UBUNTU, "jammy-updates", "main", "gz", {"libssl3"}),
    (UBUNTU, "noble", "universe", "gz", {"libmbedcrypto7t64"}),
    ("https://deb.debian.org/debian", "sid", "main", "xz", {"libnettle8t64", "libhogweed6t64"}),
)


def resolve(sources):
    rows = []
    for base, suite, component, compression, names in sources:
        url = f"{base}/dists/{suite}/{component}/binary-amd64/Packages.{compression}"
        print(f"Reading {url}", flush=True)
        decompress = gzip.decompress if compression == "gz" else lzma.decompress
        records = {}
        for paragraph in decompress(fetch(url)).decode().split("\n\n"):
            fields = dict(line.split(": ", 1) for line in paragraph.splitlines()
                          if line and not line[0].isspace() and ": " in line)
            if fields.get("Package") in names and fields.get("Architecture") == "amd64":
                records.setdefault(fields["Package"], []).append(fields)
        for name in sorted(names):
            matches = records.get(name, [])
            if len(matches) != 1:
                raise SystemExit(f"Expected one record for {name} in {url}, found {len(matches)}")
            record = matches[0]
            rows.append((name, record["Version"], f"{base}/{record['Filename']}",
                         record["SHA256"], url))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-expansion", action="store_true")
    args = parser.parse_args()
    root = ROOT.with_name("training-expansion-acquisition-v4") if args.training_expansion else ROOT
    sources = TRAINING_SOURCES if args.training_expansion else SOURCES
    archives = root / "packages"
    archives.mkdir(parents=True, exist_ok=True)
    manifest = root / "packages.tsv"
    if manifest.exists():
        with manifest.open(newline="") as stream:
            rows = list(csv.reader(stream, delimiter="\t"))[1:]
    else:
        rows = resolve(sources)
        with manifest.open("x", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(("package", "version", "url", "sha256", "index"))
            writer.writerows(rows)
    for name, version, url, expected, _ in rows:
        archive = archives / url.rsplit("/", 1)[-1]
        payload = archive.read_bytes() if archive.exists() else fetch_archive(url)
        if hashlib.sha256(payload).hexdigest() != expected:
            raise SystemExit(f"Archive checksum mismatch: {archive}")
        if not archive.exists():
            temporary = archive.with_suffix(".deb.part")
            temporary.write_bytes(payload)
            temporary.replace(archive)
        dest = root / "extracted" / archive.stem
        dest.mkdir(parents=True, exist_ok=True)
        subprocess.run(["dpkg-deb", "-x", str(archive), str(dest)], check=True)
        print(f"Verified and extracted {name} {version}", flush=True)
    prefixes = ("libnettle.so.", "libhogweed.so.", "libssl.so.", "libcrypto.so.", "libmbedcrypto.so.")
    with (root / "binaries.sha256").open("w") as stream:
        for path in sorted((root / "extracted").rglob("*.so.*")):
            if path.name.startswith(prefixes) and path.is_file() and not path.is_symlink():
                digest = hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
                line = f"{digest}  {path}"
                print(line)
                stream.write(line + "\n")


if __name__ == "__main__":
    main()
