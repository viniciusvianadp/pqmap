from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

def load_embeddings(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open("rb") as f:
        ids, embeddings = pickle.load(f)
    matrix = np.asarray(embeddings, dtype=np.float32)
    matrix = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12)
    return list(ids), matrix

def load_metadata(path: Path) -> dict[str, dict[str, Any]]:
    metadata = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                metadata[str(item["idx"])] = item
    return metadata

def load_categories(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8") as f:
        return {str(k): str(v) for k, v in json.load(f).items()}

def reciprocal_rank(hit_categories: list[str], target: str) -> float:
    for i, category in enumerate(hit_categories, start=1):
        if category == target:
            return 1.0 / i
    return 0.0

def top_indices(scores: np.ndarray, k: int) -> list[int]:
    k = min(k, scores.shape[0])
    idx = np.argpartition(-scores, k - 1)[:k]
    return [int(i) for i in idx[np.argsort(-scores[idx])]]

def evaluate(args: argparse.Namespace) -> None:
    ids, matrix = load_embeddings(Path(args.embeddings))
    metadata = load_metadata(Path(args.metadata))
    categories = load_categories(Path(args.categories))
    max_k = max(args.k_values)

    labeled_indices = []
    idx_categories = {}
    for i, idx in enumerate(ids):
        canonical_id = str(metadata.get(idx, {}).get("canonical_id") or "")
        category = categories.get(canonical_id)
        if not category:
            continue
        if args.query_category and category not in set(args.query_category):
            continue
        labeled_indices.append(i)
        idx_categories[i] = category

    if args.max_queries is not None:
        rng = np.random.default_rng(args.seed)
        if len(labeled_indices) > args.max_queries:
            labeled_indices = rng.choice(labeled_indices, size=args.max_queries, replace=False).tolist()

    candidate_indices = [
        i
        for i, idx in enumerate(ids)
        if categories.get(str(metadata.get(idx, {}).get("canonical_id") or ""))
    ]
    if args.candidate_category:
        allowed = set(args.candidate_category)
        candidate_indices = [
            i
            for i in candidate_indices
            if categories.get(str(metadata.get(ids[i], {}).get("canonical_id") or "")) in allowed
        ]

    candidate_matrix = matrix[candidate_indices]
    candidate_categories = [
        categories[str(metadata[ids[i]]["canonical_id"])]
        for i in candidate_indices
    ]

    totals = Counter()
    correct_at = {k: Counter() for k in args.k_values}
    precision_sum = {k: Counter() for k in args.k_values}
    mrr_sum = Counter()
    details = []

    for query_i in tqdm(labeled_indices, desc="Evaluating queries"):
        query_idx = ids[query_i]
        query_meta = metadata[query_idx]
        query_category = categories[str(query_meta["canonical_id"])]

        scores = candidate_matrix @ matrix[query_i]
        for pos, cand_i in enumerate(candidate_indices):
            if cand_i == query_i:
                scores[pos] = -np.inf
            elif args.exclude_same_canonical:
                if metadata[ids[cand_i]].get("canonical_id") == query_meta.get("canonical_id"):
                    scores[pos] = -np.inf

        top_pos = top_indices(scores, max_k)
        hit_categories = [candidate_categories[pos] for pos in top_pos]
        totals[query_category] += 1
        mrr_sum[query_category] += reciprocal_rank(hit_categories, query_category)

        detail_hits = []
        for rank, pos in enumerate(top_pos, start=1):
            cand_global_i = candidate_indices[pos]
            cand_idx = ids[cand_global_i]
            cand_meta = metadata[cand_idx]
            detail_hits.append(
                {
                    "rank": rank,
                    "score": float(scores[pos]),
                    "idx": cand_idx,
                    "canonical_id": cand_meta.get("canonical_id"),
                    "category": candidate_categories[pos],
                    "library": cand_meta.get("library"),
                    "name": cand_meta.get("name"),
                }
            )

        for k in args.k_values:
            hits_k = hit_categories[:k]
            matches = sum(1 for category in hits_k if category == query_category)
            correct_at[k][query_category] += int(matches > 0)
            precision_sum[k][query_category] += matches / k

        if len(details) < args.max_details:
            details.append(
                {
                    "query": {
                        "idx": query_idx,
                        "canonical_id": query_meta.get("canonical_id"),
                        "category": query_category,
                        "library": query_meta.get("library"),
                        "name": query_meta.get("name"),
                    },
                    "hits": detail_hits,
                }
            )

    by_category = {}
    for category, total in sorted(totals.items()):
        metrics = {"queries": total, "mrr": mrr_sum[category] / max(1, total)}
        for k in args.k_values:
            metrics[f"hit_rate@{k}"] = correct_at[k][category] / max(1, total)
            metrics[f"precision@{k}"] = precision_sum[k][category] / max(1, total)
        by_category[category] = metrics

    overall_total = sum(totals.values())
    overall = {"queries": overall_total}
    for k in args.k_values:
        overall[f"hit_rate@{k}"] = sum(correct_at[k].values()) / max(1, overall_total)
        overall[f"precision@{k}"] = sum(precision_sum[k].values()) / max(1, overall_total)
    overall["mrr"] = sum(mrr_sum.values()) / max(1, overall_total)

    report = {
        "overall": overall,
        "by_category": by_category,
        "config": vars(args),
        "category_counts_all_labels": dict(Counter(categories.values())),
        "candidate_count": len(candidate_indices),
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    details_output = Path(args.details_output)
    details_output.parent.mkdir(parents=True, exist_ok=True)
    with details_output.open("w", encoding="utf-8") as f:
        for item in details:
            f.write(json.dumps(item) + "\n")

    print(json.dumps(report["overall"], indent=2))
    print("By category:")
    for category, metrics in by_category.items():
        print(category, json.dumps(metrics, indent=2))
    print(f"Wrote report: {output}")
    print(f"Wrote details: {details_output}")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate retrieval by PQ category labels.")
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--categories", required=True)
    parser.add_argument("--output", default="reports/pq_v2_retrieval_eval.json")
    parser.add_argument("--details-output", default="reports/pq_v2_retrieval_eval_details.jsonl")
    parser.add_argument("--k-values", type=int, nargs="+", default=[1, 5, 10])
    parser.add_argument("--max-queries", type=int, default=5000)
    parser.add_argument("--max-details", type=int, default=100)
    parser.add_argument("--query-category", nargs="+", default=None)
    parser.add_argument("--candidate-category", nargs="+", default=None)
    parser.add_argument("--exclude-same-canonical", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()

def main() -> None:
    evaluate(parse_args())

if __name__ == "__main__":
    main()
