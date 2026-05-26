"""Search nearest neighbors in a function embedding corpus."""

from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np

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
            if not line.strip():
                continue
            item = json.loads(line)
            metadata[str(item["idx"])] = item
    return metadata

def field_text(meta: dict[str, Any], fields: list[str]) -> str:
    return " ".join(str(meta.get(field, "")) for field in fields)

def select_queries(
    ids: list[str],
    metadata: dict[str, dict[str, Any]],
    args: argparse.Namespace,
) -> list[int]:
    selected = []
    query_ids = set(args.query_id or [])
    name_re = re.compile(args.query_name_regex, re.IGNORECASE) if args.query_name_regex else None
    canon_re = re.compile(args.query_canonical_regex, re.IGNORECASE) if args.query_canonical_regex else None
    any_re = re.compile(args.query_regex, re.IGNORECASE) if args.query_regex else None
    libraries = set(args.query_library or [])

    for i, idx in enumerate(ids):
        meta = metadata.get(idx, {})
        if query_ids and idx in query_ids:
            selected.append(i)
            continue
        if libraries and str(meta.get("library", "")) not in libraries:
            continue
        if name_re and name_re.search(str(meta.get("name", ""))):
            selected.append(i)
            continue
        if canon_re and canon_re.search(str(meta.get("canonical_id", ""))):
            selected.append(i)
            continue
        if any_re and any_re.search(field_text(meta, ["idx", "library", "name", "canonical_id", "source_json"])):
            selected.append(i)

    if args.max_queries is not None:
        selected = selected[: args.max_queries]
    return selected

def search_one(
    query_i: int,
    ids: list[str],
    matrix: np.ndarray,
    metadata: dict[str, dict[str, Any]],
    top_k: int,
    exclude_self: bool,
    candidate_libraries: set[str] | None,
) -> list[tuple[int, float]]:
    sims = matrix @ matrix[query_i]
    if exclude_self:
        sims[query_i] = -np.inf

    if candidate_libraries:
        for i, idx in enumerate(ids):
            if str(metadata.get(idx, {}).get("library", "")) not in candidate_libraries:
                sims[i] = -np.inf

    k = min(top_k, len(ids))
    top = np.argpartition(-sims, k - 1)[:k]
    return sorted(((int(i), float(sims[i])) for i in top), key=lambda item: item[1], reverse=True)

def compact_meta(idx: str, metadata: dict[str, dict[str, Any]]) -> str:
    meta = metadata.get(idx, {})
    library = meta.get("library", "")
    name = meta.get("name", "")
    canonical_id = meta.get("canonical_id", "")
    size = meta.get("size", "")
    bb_num = meta.get("bb_num", "")
    return f"{library:12} {name:48} canon={canonical_id} size={size} bb={bb_num} id={idx}"

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search nearest neighbors in embedding corpus.")
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--query-id", nargs="+", default=None)
    parser.add_argument("--query-name-regex", default=None)
    parser.add_argument("--query-canonical-regex", default=None)
    parser.add_argument("--query-regex", default=None)
    parser.add_argument("--query-library", nargs="+", default=None)
    parser.add_argument("--candidate-library", nargs="+", default=None)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-queries", type=int, default=10)
    parser.add_argument("--include-self", action="store_true")
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    ids, matrix = load_embeddings(Path(args.embeddings))
    metadata = load_metadata(Path(args.metadata))
    query_indices = select_queries(ids, metadata, args)
    if not query_indices:
        raise SystemExit("No query functions matched. Try a broader regex.")

    candidate_libraries = set(args.candidate_library) if args.candidate_library else None
    print(f"Loaded {len(ids)} embeddings. Matched {len(query_indices)} queries.")
    for query_i in query_indices:
        query_id = ids[query_i]
        print("\n=== QUERY ===")
        print(compact_meta(query_id, metadata))
        print(f"--- TOP {args.top_k} ---")
        for rank, (hit_i, score) in enumerate(
            search_one(
                query_i,
                ids,
                matrix,
                metadata,
                top_k=args.top_k,
                exclude_self=not args.include_self,
                candidate_libraries=candidate_libraries,
            ),
            start=1,
        ):
            print(f"{rank:02d}  {score:0.4f}  {compact_meta(ids[hit_i], metadata)}")

if __name__ == "__main__":
    main()
