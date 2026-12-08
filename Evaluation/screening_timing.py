"""Benchmark whole-binary PQMap screening in fresh CPU processes."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CORPUS = REPO.parent / "corpus"
V2 = CORPUS / "reanalysis-v2"
BOOKWORM = V2 / "ghidra-analysis-v2-bookworm/inputs"
LEGACY = CORPUS / "reanalysis-v1/inputs"

BINARIES = {
    "dh-exchange": V2 / "demo-fixtures/dh_exchange",
    "rsa-verify": V2 / "demo-fixtures/rsa_verify",
    "dh-embedded": V2 / "demo-fixtures/dh_embedded.so",
    "mbedx509": BOOKWORM / "67de5676f6a8c5bd/libmbedx509.so.2.28.3",
    "mbedtls": BOOKWORM / "cab1055c946ab86f/libmbedtls.so.2.28.3",
    "hogweed": BOOKWORM / "480675ed8d58f926/libhogweed.so.6.6",
    "nettle": BOOKWORM / "63f8ec7a41906ad6/libnettle.so.8.6",
    "libsodium": LEGACY / "debian/bookworm/libsodium-debian-bookworm-x86_64-linux-gnu-libsodium_pseudo/usr/lib/x86_64-linux-gnu/libsodium.so.23.3.0",
    "libssl": BOOKWORM / "cab3f5b0a1febd4a/libssl.so.3",
    "mbedcrypto": BOOKWORM / "c04f91fdb172e17d/libmbedcrypto.so.2.28.3",
    "libgcrypt": LEGACY / "debian/bookworm/libgcrypt-debian-bookworm-x86_64-linux-gnu-libgcrypt_pseudo/usr/lib/x86_64-linux-gnu/libgcrypt.so.20.4.1",
    "libcrypto": BOOKWORM / "aa01e614af634bc7/libcrypto.so.3",
}
PILOT = ("dh-exchange", "nettle", "libcrypto")
PHASES = (
    "analysis_and_export",
    "query_embedding_including_model_load",
    "retrieval",
    "end_to_end",
)


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def configuration(args, workloads):
    gallery = json.loads((args.gallery / "manifest.json").read_text())
    properties = args.headless.parent.parent / "Ghidra/application.properties"
    return {
        "binaries": {key: {"path": str(path), "bytes": path.stat().st_size, "sha256": checksum(path)}
                     for key, path in workloads.items()},
        "gallery": str(args.gallery),
        "gallery_manifest_sha256": checksum(args.gallery / "manifest.json"),
        "gallery_size": gallery["rows"],
        "embedding_batch_size": gallery["batch_size"],
        "max_length": gallery["max_length"],
        "threads": args.threads,
        "mode": "whole-binary screening; CPU; fresh CLI and Ghidra workspace",
        "os_cache": "Normal operating-system cache behavior; no cache flush",
        "timing_scope": "Subprocess launch to exit, including persisted results and logging",
        "software": {
            "python": sys.version,
            "torch": subprocess.check_output(
                [sys.executable, "-c", "import torch; print(torch.__version__)"], text=True
            ).strip(),
            "transformers": version("transformers"),
            "java": subprocess.run(["java", "-version"], capture_output=True, text=True, check=True).stderr.strip(),
            "ghidra_properties": properties.read_text() if properties.is_file() else None,
            "headless": str(args.headless),
            "headless_sha256": checksum(args.headless),
            "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
            "source_sha256": {str(path.relative_to(REPO)): checksum(path)
                              for path in [Path(__file__), *sorted((REPO / "Inference").glob("*.py")),
                                           *sorted((REPO / "Analyzer").glob("*.py")),
                                           *sorted((REPO / "Analyzer").glob("*.java")),
                                           REPO / "DatasetBuilder/build_pairs.py",
                                           REPO / "Evaluation/evaluate_version_retrieval.py"]},
        },
        "platform": platform.platform(),
        "cpu_models": sorted({line.partition(":")[2].strip()
                              for line in Path("/proc/cpuinfo").read_text().splitlines()
                              if line.startswith("model name")}),
        "logical_cpus_available": len(os.sched_getaffinity(0)),
    }


def trial_directory(args, binary_id, phase, repetition):
    return args.output / phase / binary_id / f"{repetition:02d}"


def run_trial(args, binary_id, path, phase, repetition):
    directory = trial_directory(args, binary_id, phase, repetition)
    directory.mkdir(parents=True, exist_ok=True)
    completed = directory / "measurement.json"
    if completed.is_file():
        return json.loads(completed.read_text())

    attempt = directory / f"attempt-{len(list(directory.glob('attempt-*'))) + 1:02d}"
    attempt.mkdir()
    output = attempt / "screen"
    command = [
        sys.executable, "-u", "-m", "Inference.demo", str(path), str(args.gallery), str(output),
        "--headless-path", str(args.headless), "--query-build", binary_id,
        "--screen", "--device", "cpu", "--threads", str(args.threads),
    ]
    save_json(attempt / "command.json", command)
    print(f"{phase} {binary_id} #{repetition} · {attempt / 'run.log'}", flush=True)
    with (attempt / "run.log").open("w") as log:
        start = time.perf_counter()
        process = subprocess.run(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                                 env={**os.environ, "HF_HUB_OFFLINE": "1"})
        elapsed = time.perf_counter() - start
    save_json(attempt / "status.json", {"exit_code": process.returncode, "end_to_end": elapsed})
    if process.returncode:
        raise SystemExit(f"Screening failed. See {attempt / 'run.log'}")
    result = json.loads((output / "results.json").read_text())
    record = {
        "binary": binary_id, "repetition": repetition, "phase": phase,
        "binary_sha256": result["binary_sha256"],
        "exported_functions": result["exported_functions"],
        "eligible_functions": result["eligible_functions"],
        "embedded_functions": result["embedded_functions"],
        "returned_candidates": len(result["results"]),
        **{field: result["timings_seconds"][field] for field in PHASES[:-1]},
        "end_to_end": elapsed,
        "run_directory": str(attempt.relative_to(args.output)),
    }
    if result["mode"] != "screening" or result["direct_calls_from"] is not None:
        raise SystemExit(f"Unexpected screening mode in {output / 'results.json'}")
    save_json(completed, record)
    print(f"  {record['embedded_functions']} embedded functions in {elapsed:.2f} s", flush=True)
    return record


def write_csv(path, rows):
    if rows:
        temp = path.with_suffix(".tmp")
        with temp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(path)


def summarize(rows, cohorts):
    summaries = []
    for binary in cohorts:
        trials = [row for row in rows if row["binary"] == binary]
        if not trials:
            continue
        summary = {"binary": binary, "workload_group": cohorts[binary], "repetitions": len(trials)}
        for field in ("exported_functions", "eligible_functions", "embedded_functions", "returned_candidates"):
            counts = [row[field] for row in trials]
            if len(set(counts)) != 1:
                print(f"Count varied for {binary}: {field} = {sorted(set(counts))}", file=sys.stderr)
            summary[field] = statistics.median(counts)
        for field in PHASES:
            values = [row[field] for row in trials]
            for suffix, value in (("median", statistics.median(values)), ("min", min(values)), ("max", max(values))):
                summary[f"{field}_{suffix}_s"] = round(value, 4)
        summaries.append(summary)
    return summaries


def workload_groups(pilots):
    ordered = sorted(pilots, key=lambda row: (row["embedded_functions"], row["binary"]))
    return {row["binary"]: ("small", "medium", "large")[3 * index // len(ordered)]
            for index, row in enumerate(ordered)}


def benchmark(args, workloads):
    manifest = args.output / "configuration.json"
    setup = configuration(args, workloads)
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        changed = sorted(key for key in previous.keys() | setup.keys() if previous.get(key) != setup.get(key))
        if changed:
            if "software" in changed:
                old_software = previous.get("software", {})
                new_software = setup["software"]
                software_changes = sorted(key for key in old_software.keys() | new_software.keys()
                                          if old_software.get(key) != new_software.get(key))
                changed[changed.index("software")] = f"software ({', '.join(software_changes)})"
            raise SystemExit(f"Benchmark configuration changed in {', '.join(changed)}. "
                             "Use a new output directory to keep timings comparable.")
    else:
        save_json(manifest, setup)

    preflight = [key for key in PILOT if key in workloads]
    pilot_order = list(dict.fromkeys([*preflight, *workloads]))
    schedule = [(key, "pilot", 1) for key in pilot_order]
    if not args.pilot_only:
        schedule.extend(
            (key, "measured", repetition)
            for repetition in range(1, args.repetitions + 1)
            for key in workloads
        )

    new_trials = 0
    pilots = []
    rows = []
    cohorts = {}
    for key, phase, repetition in schedule:
        completed = trial_directory(args, key, phase, repetition) / "measurement.json"
        if not completed.is_file():
            if args.max_trials is not None and new_trials >= args.max_trials:
                print(f"Block complete after {new_trials} new screenings. Rerun with the same output directory.")
                return
            new_trials += 1
        record = run_trial(args, key, workloads[key], phase, repetition)
        if phase == "pilot":
            pilots.append(record)
            write_csv(args.output / "pilot.csv", pilots)
            if len(pilots) == len(pilot_order):
                cohorts = workload_groups(pilots)
                save_json(args.output / "workload-groups.json", cohorts)
        else:
            rows.append(record)
            write_csv(args.output / "runs.csv", rows)
            write_csv(args.output / "summary.csv", summarize(rows, cohorts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gallery", type=Path, default=V2 / "demo-galleries/v5-public-key-plus-dhm-ecdh")
    parser.add_argument("--headless", type=Path, default=Path("/opt/ghidra/support/analyzeHeadless"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--max-trials", type=int, help="Stop after this many new complete screenings")
    parser.add_argument("--pilot-only", action="store_true", help="Run one untabulated pilot per selected binary")
    parser.add_argument("--binary", action="append", choices=BINARIES, help="Restrict to selected binaries")
    args = parser.parse_args()
    if min(args.threads, args.repetitions) < 1:
        parser.error("Threads and repetitions must be positive")
    if args.max_trials is not None and args.max_trials < 1:
        parser.error("Max trials must be positive")
    args.output = args.output.resolve()
    args.gallery = args.gallery.resolve()
    args.headless = args.headless.resolve()
    workloads = {key: BINARIES[key] for key in (args.binary or BINARIES)}
    for path in workloads.values():
        with path.open("rb") as stream:
            if stream.read(4) != b"\x7fELF":
                parser.error(f"Expected an ELF binary: {path}")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("A benchmark is already using this output directory")
        benchmark(args, workloads)
    print(f"Timing records saved in {args.output}")


if __name__ == "__main__":
    main()
