#!/usr/bin/env python3
"""Rank held-out distribution-build functions against full reference binaries.

Each positive in ``eval_pairs.jsonl`` defines a query endpoint, its known
counterpart, and the reference binary. The query is embedded once and ranked
against every eligible endpoint from the same component in that reference
binary. This evaluates retrieval without using the sampled negative pairs.

Run from the repository root:

python -m pqmap.Evaluation.evaluate_version_retrieval \\
  --dataset corpus/reanalysis-v1/pairs-v1 \\
  --model checkpoints/pq_v5_noname_balanced/best \\
  --tokenizer checkpoints/full_1e \\
  --output corpus/reanalysis-v1/pairs-v1/results/retrieval-existing-checkpoint.json \\
  --details-output corpus/reanalysis-v1/pairs-v1/results/retrieval-existing-checkpoint.jsonl
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

try:
    from ..DatasetBuilder.build_pairs import anonymize_identifiers
except ImportError:  # Support running with pqmap/ as the working directory.
    from DatasetBuilder.build_pairs import anonymize_identifiers


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def embed_codes(
    codes: dict[str, str], model_path: str, tokenizer_path: str,
    max_length: int, batch_size: int, device_name: str, *, dynamic_padding: bool = False,
) -> tuple[dict[str, np.ndarray], str]:
    device = torch.device(device_name)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True).to(device)
    model.eval()

    ids = list(codes)
    vectors: dict[str, np.ndarray] = {}
    for start in range(0, len(ids), batch_size):
        batch_ids = ids[start : start + batch_size]
        encoded = tokenizer(
            [codes[endpoint_id] for endpoint_id in batch_ids],
            padding=True if dynamic_padding else "max_length", truncation=True, max_length=max_length,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        with torch.inference_mode():
            if device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    output = model(input_ids=input_ids, attention_mask=attention_mask)
                    token_embeddings = output[0]
                    mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).to(token_embeddings.dtype)
                    pooled = (token_embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            else:
                output = model(input_ids=input_ids, attention_mask=attention_mask)
                token_embeddings = output[0]
                mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).to(token_embeddings.dtype)
                pooled = (token_embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            pooled = F.normalize(pooled.float(), p=2, dim=1)
        for endpoint_id, vector in zip(batch_ids, pooled.cpu().numpy()):
            vectors[endpoint_id] = vector
        print(f"Embedded {min(start + len(batch_ids), len(ids))}/{len(ids)}", flush=True)
    return vectors, str(device)


def rank_metrics(rows: list[dict[str, Any]], k_values: list[int]) -> dict[str, Any]:
    total = len(rows)
    result: dict[str, Any] = {"queries": total, "mrr": 0.0}
    if total == 0:
        return result
    result["mrr"] = sum(row["expected_reciprocal_rank"] for row in rows) / total
    for k in k_values:
        result[f"recall@{k}"] = sum(
            max(0, min(k, row["rank_last"]) - row["rank_first"] + 1) / row["tie_size"]
            for row in rows
        ) / total
    return result


def run(args: argparse.Namespace) -> None:
    dataset = Path(args.dataset)
    endpoints = read_jsonl(dataset / "endpoints.jsonl")
    pair_path = Path(args.pairs_file)
    if not pair_path.is_absolute():
        pair_path = dataset / pair_path
    eval_pairs = [p for p in read_jsonl(pair_path) if int(p["label"]) == 1]
    if not eval_pairs:
        raise ValueError("No positive rows found in eval_pairs.jsonl")

    endpoint_by_id = {str(e["endpoint_id"]): e for e in endpoints}
    if len(endpoint_by_id) != len(endpoints):
        raise ValueError("Duplicate endpoint_id in endpoints.jsonl")

    queries: list[dict[str, Any]] = []
    selected: dict[str, dict[str, Any]] = {}
    candidates_by_binary_component: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for endpoint in endpoints:
        key = (str(endpoint["binary_sha256"]), str(endpoint["component"]))
        candidates_by_binary_component[key].append(endpoint)

    seen_queries: set[str] = set()
    for pair in eval_pairs:
        query_id = str(pair["left_endpoint_id"])
        target_id = str(pair["right_endpoint_id"])
        if query_id in seen_queries:
            raise ValueError(f"Repeated positive query endpoint: {query_id}")
        seen_queries.add(query_id)
        if query_id not in endpoint_by_id or target_id not in endpoint_by_id:
            raise KeyError(f"Pair references missing endpoint: {query_id} or {target_id}")
        query = endpoint_by_id[query_id]
        target = endpoint_by_id[target_id]
        if query["canonical_id"] != target["canonical_id"]:
            raise ValueError(f"Positive pair identity mismatch: {query_id}, {target_id}")
        if query["component"] != target["component"]:
            raise ValueError(f"Positive pair component mismatch: {query_id}, {target_id}")
        candidate_key = (str(target["binary_sha256"]), str(target["component"]))
        candidates = candidates_by_binary_component.get(candidate_key, [])
        if not any(c["endpoint_id"] == target_id for c in candidates):
            raise ValueError(f"Positive target is absent from its candidate pool: {target_id}")
        selected[query_id] = query
        selected[target_id] = target
        queries.append({
            "query_id": query_id, "target_id": target_id,
            "family": str(pair["family"]), "canonical_id": str(pair["canonical_id"]),
            "candidate_key": candidate_key,
        })

    needed_ids = set(selected)
    for query in queries:
        needed_ids.update(e["endpoint_id"] for e in candidates_by_binary_component[query["candidate_key"]])
    codes = {
        endpoint_id: anonymize_identifiers(str(endpoint_by_id[endpoint_id]["decompiled_code"]), args.normalization)
        for endpoint_id in sorted(needed_ids)
    }
    vectors, device = embed_codes(codes, args.model, args.tokenizer, args.max_length, args.batch_size, args.device)

    include_scores = getattr(args, "include_candidate_scores", False)
    results: list[dict[str, Any]] = []
    for query in queries:
        candidates = candidates_by_binary_component[query["candidate_key"]]
        qvec = vectors[query["query_id"]]
        scored = [
            (float(np.dot(qvec, vectors[str(candidate["endpoint_id"])])), candidate)
            for candidate in candidates
        ]
        scored.sort(key=lambda item: (-item[0], str(item[1]["endpoint_id"])))
        target_pos = next(i for i, (_score, c) in enumerate(scored, start=1)
                          if str(c["endpoint_id"]) == query["target_id"])
        target_score = scored[target_pos - 1][0]
        rank_first = 1 + sum(score > target_score for score, _ in scored)
        tie_size = sum(score == target_score for score, _ in scored)
        rank_last = rank_first + tie_size - 1
        expected_rr = sum(1 / rank for rank in range(rank_first, rank_last + 1)) / tie_size
        top = [
            {"rank": i, "score": score, "endpoint_id": str(c["endpoint_id"]),
             "canonical_id": str(c["canonical_id"]), "name": str(c["name"]),
             "address": str(c["address"])}
            for i, (score, c) in enumerate(scored[:max(args.k_values)], start=1)
        ]
        if include_scores:
            candidate_scores = {
                str(candidate["endpoint_id"]): score for score, candidate in scored
            }
        qmeta = endpoint_by_id[query["query_id"]]
        tmeta = endpoint_by_id[query["target_id"]]
        results.append({
            "family": query["family"], "canonical_id": query["canonical_id"],
            "query_endpoint_id": query["query_id"], "query_release": qmeta["distribution"] + "/" + qmeta["release"],
            "target_endpoint_id": query["target_id"], "reference_release": tmeta["distribution"] + "/" + tmeta["release"],
            "candidate_count": len(candidates), "rank": target_pos,
            "rank_first": rank_first, "rank_last": rank_last, "tie_size": tie_size,
            "expected_reciprocal_rank": expected_rr, "target_score": target_score, "top_candidates": top,
            **({"candidate_scores": candidate_scores} if include_scores else {}),
        })

    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        by_family[row["family"]].append(row)
    report = {
        "model": args.model, "tokenizer": args.tokenizer, "device": device,
        "max_length": args.max_length, "normalization": args.normalization,
        "tie_policy": "Uniform ordering within exact score ties for recall and MRR. Display order uses endpoint ID.",
        "candidate_policy": "all eligible endpoints in the positive pair's reference binary and component",
        "queries": len(results), "candidate_count_range": [
            min(row["candidate_count"] for row in results),
            max(row["candidate_count"] for row in results),
        ],
        "overall": rank_metrics(results, args.k_values),
        "by_family": {family: rank_metrics(rows, args.k_values) for family, rows in sorted(by_family.items())},
        "config": {"k_values": args.k_values, "dataset": str(dataset), "pairs_file": str(pair_path)},
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    details_output = Path(args.details_output)
    details_output.parent.mkdir(parents=True, exist_ok=True)
    with details_output.open("w", encoding="utf-8") as stream:
        for row in results:
            stream.write(json.dumps(row) + "\n")
    print(json.dumps(report, indent=2))
    print(f"Wrote report: {output}")
    print(f"Wrote query rankings: {details_output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--details-output", required=True)
    parser.add_argument("--pairs-file", default="eval_pairs.jsonl",
                        help="Positive query pairs file, relative to --dataset unless absolute")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--normalization", choices=("none", "function_names", "all_symbols"), default="function_names")
    parser.add_argument("--k-values", type=int, nargs="+", default=[1, 5, 10])
    parser.add_argument("--include-candidate-scores", action="store_true",
                        help="Include the full candidate score map for offline reranking")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
