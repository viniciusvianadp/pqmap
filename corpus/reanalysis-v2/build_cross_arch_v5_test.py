"""Freeze matched cross-version test conditions for the v5 comparison."""
import csv
import json
from pathlib import Path

from build_cross_arch_mbedtls import ROOT, build_pilot

CANDIDATES = ROOT / "cross-arch-v5-test-candidates"
FAMILIES = {
    "mbedtls": ("libmbedcrypto", "libmbedcrypto7_2.28.3-1", r"mbedtls_\w+"),
    "nettle": ("libnettle", "libnettle8_3.7.3-1", r"nettle_\w+"),
}


def package_rows(root):
    with (root / "packages.tsv").open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def main():
    reserve = set()
    for family, (component, query, pattern) in FAMILIES.items():
        previous = ROOT / f"cross-arch-{family}"
        reference = json.loads((previous / "manifest.json").read_text())["reference"]
        conditions = {f"{arch}-cross-version": f"{query}_{arch}" for arch in ("amd64", "arm64")}
        pilot = CANDIDATES / family
        pilot.mkdir(exist_ok=True)
        sources = {reference: previous, **{build: CANDIDATES for build in conditions.values()}}
        rows = []
        for build, source in sources.items():
            row, = (row for row in package_rows(source) if Path(row["binary"]).parent.name == build)
            rows.append({key: row[key] for key in ("url", "archive_sha256", "binary", "binary_sha256")})
            for relative in (row["binary"], f"packages/{build}.deb", f"exports/{build}.json"):
                local = pilot / relative
                local.parent.mkdir(parents=True, exist_ok=True)
                target = source / relative
                if not target.is_file():
                    raise FileNotFoundError(target)
                if not local.exists():
                    local.hardlink_to(target)
        with (pilot / "packages.tsv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        build_pilot(pilot, reference, conditions, family, component, pattern)
        report = json.loads((pilot / "manifest.json").read_text())
        prior_queries = {
            row["canonical_id"] for row in map(json.loads, (
                previous / "arm64-cross-version/eval_pairs.jsonl").read_text().splitlines())
        }
        final_queries = {
            row["canonical_id"] for row in map(json.loads, (
                pilot / "arm64-cross-version/eval_pairs.jsonl").read_text().splitlines())
        }
        report["query_identities_seen_in_prior_pilot"] = len(final_queries & prior_queries)
        (pilot / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        reserve.update(final_queries)
        print(family, report["queries"], "queries,", report["query_identities_seen_in_prior_pilot"], "also in the previous pilot")
    (CANDIDATES / "reserved-identities.json").write_text(json.dumps(sorted(reserve), indent=2) + "\n")


if __name__ == "__main__":
    main()
