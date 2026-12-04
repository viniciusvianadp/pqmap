"""Evaluate the original and expanded checkpoints on the frozen fresh test."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stage", choices=("pairs", "retrieval", "both"), default="both")
    parser.add_argument("--dataset", type=Path, default=Path("corpus/reanalysis-v2/pairs-expanded-v3"))
    parser.add_argument("--split", choices=("validation", "blind_test"), default="blind_test")
    parser.add_argument("--checkpoint", choices=("original", "expanded", "both"), default="both")
    parser.add_argument("--expanded-model", type=Path, default=Path("checkpoints/reanalysis_v3_expanded_balanced/best"))
    parser.add_argument("--run-record", type=Path)
    parser.add_argument("--output-dir", type=Path, help="Write replay results outside the archived dataset")
    args = parser.parse_args()
    dataset = args.dataset
    tokenizer = "checkpoints/full_1e"
    record = args.run_record or dataset.parent / "reproduction-record/expanded-v3"
    checkpoints = {
        "original": Path("checkpoints/pq_v5_noname_balanced/best"),
        "expanded": args.expanded_model,
    }
    if args.checkpoint != "both":
        checkpoints = {args.checkpoint: checkpoints[args.checkpoint]}
    input_hashes = (record.parent / "parent-and-tokenizer.sha256").read_text().splitlines()
    # The full_1e model weights are unused when this directory is used as a tokenizer.
    required_hashes = [
        line for line in input_hashes
        if not line.endswith("  checkpoints/full_1e/model.safetensors")
    ]
    subprocess.run(
        ["sha256sum", "--check", "-"],
        input="\n".join(required_hashes) + "\n",
        text=True,
        check=True,
    )
    if "expanded" in checkpoints:
        subprocess.run(["sha256sum", "--check", str(record / "best-checkpoint.sha256")], check=True)
    manifest = json.loads((dataset / "manifest.json").read_text())
    catalog = dataset / "endpoints.jsonl"
    for path, expected in (
        (catalog, manifest["endpoint_catalog_sha256"]),
        *((dataset / f"{split}_pairs.jsonl", manifest["splits"][split]["pair_jsonl_sha256"])
          for split in sorted({"validation", args.split})),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Frozen dataset checksum mismatch: {path}")

    results = args.output_dir or dataset / "results"
    if args.output_dir is None and args.split == "validation":
        results /= "validation"
    results.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="expanded-v3-") as directory:
        work = Path(directory)
        endpoints = {row["endpoint_id"]: row for row in
                     map(json.loads, catalog.read_text().splitlines())}
        functions = {}
        for split, filename in (("validation", "train.json"), (args.split, "eval.json")):
            converted = []
            for pair in map(json.loads, (dataset / f"{split}_pairs.jsonl").read_text().splitlines()):
                row = {"label": pair["label"], "reason": pair["reason"]}
                for side in ("left", "right"):
                    endpoint_id = pair[f"{side}_endpoint_id"]
                    ep = endpoints[endpoint_id]
                    functions[endpoint_id] = {"decompiled_code": ep["decompiled_code"]}
                    row[side] = {"id": ep["canonical_id"], "export": "functions.json", "address": endpoint_id}
                converted.append(row)
            (work / filename).write_text(json.dumps(converted))
        (work / "functions.json").write_text(json.dumps(functions))
        shutil.copyfile(catalog, work / "endpoints.jsonl")
        shutil.copyfile(dataset / f"{args.split}_pairs.jsonl", work / "eval_pairs.jsonl")
        for name, model in checkpoints.items():
            common = ["--dataset", str(work), "--model", str(model), "--tokenizer", tokenizer,
                      "--normalization", "none", "--device", args.device]
            jobs = (
                ("pairs", "evaluate_function_pairs", "csv", ["--export-root", str(work)]),
                ("retrieval", "evaluate_version_retrieval", "jsonl", []),
            )
            for stage, module, suffix, extra in jobs:
                if args.stage not in (stage, "both"):
                    continue
                summary = results / f"{name}-{stage}.json"
                details = results / f"{name}-{stage}.{suffix}"
                if summary.is_file() and details.is_file() and summary.stat().st_size and details.stat().st_size:
                    print(f"Using existing output: {summary}", flush=True)
                    continue
                staged_summary, staged_details = work / summary.name, work / details.name
                subprocess.run([sys.executable, "-u", "-m", f"Evaluation.{module}",
                                *common, *extra, "--output", str(staged_summary),
                                "--details-output", str(staged_details)], check=True)
                for source, target in ((staged_details, details), (staged_summary, summary)):
                    temporary = target.with_suffix(target.suffix + ".part")
                    shutil.copyfile(source, temporary)
                    temporary.replace(target)


if __name__ == "__main__":
    main()
