"""Convert an audited Ghidra inventory to a normalized training endpoint catalog."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from DatasetBuilder.build_pairs import anonymize_identifiers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis_dir", type=Path)
    args = parser.parse_args()
    directory = args.analysis_dir.resolve()
    with (directory / "analysis-manifest-v2.csv").open(newline="") as stream:
        exports = {
            row["binary_sha256"]: (
                directory / "exports" / row["family"] / row["release"] / Path(row["output_json"]).name
            ).relative_to(ROOT).as_posix()
            for row in csv.DictReader(stream)
            if row["status"] in {"completed", "already_completed"}
        }
    output = directory / "training-endpoints.jsonl"
    temporary = output.with_suffix(".jsonl.part")
    count = 0
    with (directory / "address-resolved-endpoints-v2.csv").open(newline="") as source, temporary.open("w") as target:
        for row in csv.DictReader(source):
            binary = row["binary_sha256"]
            address = row["ghidra_address"]
            identity = row["canonical_id"]
            key = f"{binary}:{address}:{identity}"
            row.update(endpoint_id=hashlib.sha256(key.encode()).hexdigest()[:24],
                       address=address, name=row["symbol_name"],
                       size=int(row["size"]), bb_num=int(row["bb_num"]),
                       export=exports[binary],
                       decompiled_code=anonymize_identifiers(row["decompiled_code"], "function_names"))
            target.write(json.dumps(row) + "\n")
            count += 1
    temporary.replace(output)
    print(f"Wrote {count} eligible endpoints to {output}")


if __name__ == "__main__":
    main()
