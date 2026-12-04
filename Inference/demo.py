"""Analyze a binary and rank a random sample of functions against a prepared gallery."""

import argparse
import hashlib
import json
import random
import secrets
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from Analyzer.GhidraAnalyzer import GhidraAnalyzer
from DatasetBuilder.build_pairs import anonymize_identifiers
from Evaluation.evaluate_version_retrieval import embed_codes
from Inference.demo_dependency import resolve_implementations


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("gallery", type=Path)
    parser.add_argument("output", type=Path, help="New directory for pseudocode and results")
    parser.add_argument("--headless-path", required=True)
    parser.add_argument("--seed", type=int, help="Repeat a previous sample")
    parser.add_argument("--dependency", type=Path, help="Explicit ELF shared library for screening")
    parser.add_argument("--screen", action="store_true", help="Screen all recovered functions")
    parser.add_argument("--direct-calls-from", help="Screen only direct call targets of this function")
    parser.add_argument("--candidates", type=int, default=10, help="Maximum screening results")
    parser.add_argument("--queries", type=int, default=3)
    parser.add_argument("--query-build", help="Version or build label for the input binary")
    parser.add_argument("--name-prefix", default="", help="Optional sampling filter applied before scoring")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.queries, args.top_k, args.threads, args.candidates) < 1:
        parser.error("Query count, candidate count, top K and thread count must be positive")

    manifest = json.loads((args.gallery / "manifest.json").read_text())
    expected_files = {args.gallery / name: digest for name, digest in manifest["output_sha256"].items()}
    model = Path(manifest["model"])
    tokenizer = Path(manifest["tokenizer"])
    expected_files[model / "model.safetensors"] = manifest["model_sha256"]
    expected_files[model / "config.json"] = manifest["model_config_sha256"]
    expected_files.update({tokenizer / name: digest for name, digest in manifest["tokenizer_sha256"].items()})
    for path, expected in expected_files.items():
        if checksum(path) != expected:
            raise SystemExit(f"Checksum mismatch: {path}")
    with (args.gallery / "endpoints.jsonl").open() as stream:
        references = [json.loads(line) for line in stream]
    matrix = np.load(args.gallery / "embeddings.npy", allow_pickle=False)
    if matrix.shape != (len(references), manifest["dimensions"]) or not references:
        raise SystemExit("Gallery matrix does not match its reference metadata")

    public_key_imports = {
        row["name"]: row for row in references if row.get("quantum_vulnerable")
    }
    if args.screen and not public_key_imports:
        parser.error("Screening requires a labeled public-key gallery")
    if args.dependency and not args.screen:
        parser.error("--dependency requires --screen")
    if args.screen and args.name_prefix:
        parser.error("Screening processes all usable functions without a name filter")
    if args.direct_calls_from is not None and (not args.screen or not args.direct_calls_from.strip()):
        parser.error("--direct-calls-from requires --screen and a function name")

    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=False)
    output = args.output.resolve()
    seed = args.seed if args.seed is not None else secrets.randbits(32)
    if not args.screen:
        print(f"Sampling seed: {seed}", flush=True)
    binary_hash = checksum(args.binary)
    query_build = args.query_build or args.binary.name
    reference_build = manifest["reference"]

    overall_start = perf_counter()
    pseudo = output / "query_pseudo.json"
    work = output / "ghidra"
    analyzer = GhidraAnalyzer(
        headless_path=args.headless_path,
        tmp_dir=str(work),
        cache_dir=str(work / "cache"),
        java_opts=f'-Duser.home="{work}" -Djava.io.tmpdir="{work}"',
        direct_calls_from=args.direct_calls_from,
    )
    print("Analyzing binary with Ghidra", flush=True)
    analyzer.analyze(str(args.binary), str(pseudo))
    analyzer.direct_calls_from = None
    analysis_seconds = perf_counter() - overall_start
    functions = json.loads(pseudo.read_text())
    eligible = sorted(
        address for address, record in functions.items()
        if str(record.get("decompiled_code") or "").strip()
        and str(record.get("name") or "").startswith(args.name_prefix)
    )
    selected = eligible if args.screen else random.Random(seed).sample(eligible, min(args.queries, len(eligible)))
    print(f"Selected {len(selected)} of {len(eligible)} eligible functions before scoring", flush=True)
    imports = {}
    if args.screen:
        for address, record in functions.items():
            reference = public_key_imports.get(record.get("imported_symbol"))
            sites = [
                site for site in record.get("call_sites", [])
                if not functions.get(site.get("caller_address"), {}).get("imported_symbol")
            ]
            if reference and sites:
                imports[address] = (reference, sites)
    if not selected and not imports:
        if args.direct_calls_from:
            raise SystemExit(f"No usable direct call targets found for {args.direct_calls_from}")
        raise SystemExit("No usable functions found")

    dependency = None
    implementations = {}
    if args.dependency:
        print("Resolving imported functions in the supplied library", flush=True)
        names = {functions[address]["imported_symbol"] for address in imports}
        dependency, implementations = resolve_implementations(
            args.binary, args.dependency, names, analyzer, output / "dependency_pseudo.json"
        )
        dependency["sha256"] = checksum(args.dependency)
    embedding_start = perf_counter()
    dependency_seconds = embedding_start - overall_start - analysis_seconds if args.dependency else 0.0
    codes = {
        address: anonymize_identifiers(functions[address]["decompiled_code"].strip(), "function_names")
        for address in selected
    }
    codes.update({
        f"dependency:{name}": anonymize_identifiers(row["decompiled_code"].strip(), "function_names")
        for name, row in implementations.items()
    })
    vectors = {}
    if codes:
        vectors, _ = embed_codes(
            codes, str(model), str(tokenizer), manifest["max_length"], manifest["batch_size"], args.device
        )
    retrieval_start = perf_counter()
    print("Ranking reference functions", flush=True)
    def rank_hits(vector):
        scores = matrix @ vector
        indexes = np.argsort(-scores, kind="stable")[:args.top_k]
        return [
            {**references[index], "rank": rank,
             "cosine_similarity": float(np.clip(scores[index], -1, 1))}
            for rank, index in enumerate(indexes, start=1)
        ]

    results = []
    for address in selected:
        if args.screen and functions[address].get("imported_symbol"):
            continue
        hits = rank_hits(vectors[address])
        if args.screen and not hits[0].get("quantum_vulnerable"):
            continue
        results.append({"address": address, "name": functions[address].get("name"), "hits": hits,
                        "evidence": "Embedding similarity", "call_sites": functions[address].get("call_sites", [])})
    if args.screen:
        results.sort(key=lambda row: -row["hits"][0]["cosine_similarity"])
        import_results = []
        for address, (reference, sites) in sorted(imports.items()):
            name = functions[address]["imported_symbol"]
            implementation = implementations.get(name)
            import_results.append({
                "address": address,
                "name": name,
                "hits": rank_hits(vectors[f"dependency:{name}"]) if implementation else
                        [{**reference, "rank": 1, "cosine_similarity": None}],
                "evidence": "Imported symbol",
                "call_sites": sites,
                "implementation": implementation,
                "algorithm": reference["algorithm"],
            })
        results = (import_results + results)[:args.candidates]
    finished = perf_counter()
    record = {
        "binary": str(args.binary),
        "binary_sha256": binary_hash,
        "query_build": query_build,
        "reference_build": reference_build,
        "gallery": str(args.gallery),
        "gallery_manifest_sha256": checksum(args.gallery / "manifest.json"),
        "gallery_size": len(references),
        "device": args.device,
        "mode": "screening" if args.screen else "retrieval",
        "direct_calls_from": args.direct_calls_from,
        "embedded_functions": len(selected),
        "embedded_dependency_functions": len(implementations),
        "dependency": dependency,
        "threads": args.threads,
        "seed": None if args.screen else seed,
        "name_prefix": args.name_prefix,
        "query_normalization": "function_names",
        "exported_functions": len(functions),
        "eligible_functions": len(eligible),
        "timings_seconds": {
            "analysis_and_export": analysis_seconds,
            "dependency_resolution": dependency_seconds,
            "query_embedding_including_model_load": retrieval_start - embedding_start,
            "retrieval": finished - retrieval_start,
            "analysis_to_rankings": finished - overall_start,
        },
        "results": results,
    }
    (output / "results.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"\nQuery build: {query_build}")
    print(f"Reference build: {reference_build}")
    for query in results:
        print(f"\n{query['name']} ({query['address']})")
        if query.get("implementation"):
            print(f"  Library body at {query['implementation']['address']} in {dependency['soname']}")
        for hit in query["hits"]:
            score = hit["cosine_similarity"]
            evidence = f"{score:.6f}" if score is not None else "imported symbol"
            print(f"  {hit['rank']:2d}  {evidence}  {hit['name']} ({hit['address']})")
        if args.screen:
            for site in query["call_sites"]:
                print(f"  Static call at {site['address']} in {site.get('caller', 'unknown function')}")
    print(f"\nResults saved to {output / 'results.json'}")


if __name__ == "__main__":
    main()
