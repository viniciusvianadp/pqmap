"""Resolve called ELF imports against one explicitly supplied shared library."""

import json
import re
import subprocess
from pathlib import Path

from Analyzer.GhidraAnalyzer import GhidraAnalyzer


def readelf(path: Path, *flags: str) -> str:
    return subprocess.run(
        ["readelf", *flags, str(path.resolve())], check=True, capture_output=True, text=True
    ).stdout


def dynamic_functions(path: Path, undefined: bool) -> dict[str, set[str]]:
    symbols: dict[str, set[str]] = {}
    for line in readelf(path, "-W", "--dyn-syms").splitlines():
        fields = line.split()
        if len(fields) < 8 or not fields[0].rstrip(":").isdigit():
            continue
        if fields[3] != "FUNC" or (fields[6] == "UND") != undefined:
            continue
        name, _, version = fields[7].partition("@")
        if not undefined and fields[4] not in {"GLOBAL", "WEAK"}:
            continue
        symbols.setdefault(name, set()).add(version.lstrip("@"))
    return symbols


def resolve_implementations(
    binary: Path, dependency: Path, names: set[str], analyzer: GhidraAnalyzer, output: Path
) -> tuple[dict, dict[str, dict]]:
    soname = re.search(r"\(SONAME\).*\[([^\]]+)\]", readelf(dependency, "-Wd"))
    needed = set(re.findall(r"\(NEEDED\).*\[([^\]]+)\]", readelf(binary, "-Wd")))
    if not soname or soname[1] not in needed:
        raise ValueError("The supplied library SONAME does not match a direct ELF dependency")
    headers = [readelf(path, "-Wh") for path in (binary, dependency)]
    signatures = [re.findall(r"^\s*(?:Class|Data|Machine):\s*(.+)$", header, re.M) for header in headers]
    if len(signatures[0]) != 3 or signatures[0] != signatures[1]:
        raise ValueError("The supplied library and executable have different ELF architectures")

    imports = dynamic_functions(binary, undefined=True)
    exports = dynamic_functions(dependency, undefined=False)
    selected = {
        name for name in names
        if len(exports.get(name, ())) == 1 and imports.get(name, set()) & exports[name]
    }
    build_id = re.search(r"Build ID:\s*(\S+)", readelf(dependency, "-Wn"))
    metadata = {
        "path": str(dependency.resolve()),
        "soname": soname[1],
        "build_id": build_id[1] if build_id else None,
    }
    if not selected:
        return metadata, {}

    analyzer.export_names = tuple(sorted(selected))
    analyzer.analyze(str(dependency), str(output), timeout=300)
    by_name = {}
    ambiguous = set()
    for row in json.loads(output.read_text()).values():
        name = row["name"]
        if not row.get("decompiled_code", "").strip():
            continue
        if name in by_name:
            ambiguous.add(name)
        by_name[name] = row
    return metadata, {name: row for name, row in by_name.items() if name not in ambiguous}
