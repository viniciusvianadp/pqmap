from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from transformers import AutoTokenizer

from Inference.build_dataset import collect_rows
from Inference.search_embeddings import load_embeddings, load_metadata
from Training.modeling import build_model, mean_pooling, normalize_embeddings, set_device

def load_categories(path: str | None) -> dict[str, str]:
    if not path:
        return {}
    with Path(path).expanduser().open("r", encoding="utf-8") as f:
        return {str(k): str(v) for k, v in json.load(f).items()}

def build_target_rows(
    pseudo_json: str,
    label_map: str | None,
    symbol_normalization: str,
    min_size: int,
    min_bb: int,
    keep_runtime: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    args = argparse.Namespace(
        inputs=[pseudo_json],
        include_pattern=None,
        exclude_pattern=None,
        label_map=label_map,
        symbol_normalization=symbol_normalization,
        min_size=min_size,
        min_bb=min_bb,
        keep_runtime=keep_runtime,
    )
    return collect_rows(args)

def tokenize_rows(rows: list[dict[str, Any]], tokenizer_path: str, max_len: int) -> TensorDataset:
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    codes = [str(row["code"]) for row in rows]
    input_ids = []
    attention_mask = []
    for start in range(0, len(codes), 512):
        enc = tokenizer(codes[start : start + 512], padding="max_length", truncation=True, max_length=max_len)
        input_ids.extend(enc["input_ids"])
        attention_mask.extend(enc["attention_mask"])
    return TensorDataset(
        torch.tensor(np.asarray(input_ids), dtype=torch.long),
        torch.tensor(np.asarray(attention_mask), dtype=torch.int),
    )

def embed_rows(
    rows: list[dict[str, Any]],
    model_path: str,
    tokenizer_path: str,
    max_len: int,
    batch_size: int,
    device_id: str | None,
) -> np.ndarray:
    device = set_device(device_id)
    model = build_model(model_path, device)
    dataset = tokenize_rows(rows, tokenizer_path, max_len)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    embeddings = []
    model.eval()
    for input_ids, attention_mask in tqdm(loader, desc="Embedding target functions"):
        with torch.no_grad():
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            output = model(input_ids=input_ids, attention_mask=attention_mask)
            pooled = normalize_embeddings(mean_pooling(output, attention_mask))
            embeddings.extend(pooled.detach().cpu().numpy().tolist())
        if device.type == "cuda":
            torch.cuda.empty_cache()

    matrix = np.asarray(embeddings, dtype=np.float32)
    return matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12)

def top_neighbors(query: np.ndarray, reference_matrix: np.ndarray, top_k: int) -> list[tuple[int, float]]:
    sims = reference_matrix @ query
    k = min(top_k, len(sims))
    top = np.argpartition(-sims, k - 1)[:k]
    return sorted(((int(i), float(sims[i])) for i in top), key=lambda item: item[1], reverse=True)

def predict_category(
    neighbors: list[dict[str, Any]],
    categories: dict[str, str],
) -> tuple[str | None, dict[str, float]]:
    counts: Counter[str] = Counter()
    score_sums: defaultdict[str, float] = defaultdict(float)
    for hit in neighbors:
        canon = str(hit.get("canonical_id") or "")
        category = categories.get(canon)
        if not category:
            continue
        counts[category] += 1
        score_sums[category] += float(hit["score"])
    if not counts:
        return None, {}
    ranked = sorted(counts, key=lambda c: (counts[c], score_sums[c]), reverse=True)
    return ranked[0], {category: score_sums[category] for category in ranked}

def retrieve_target_functions(
    pseudo_json: str,
    model_path: str,
    tokenizer_path: str,
    reference_embeddings: str,
    reference_metadata: str,
    categories_path: str | None = None,
    label_map: str | None = None,
    symbol_normalization: str = "none",
    max_len: int = 512,
    min_size: int = 20,
    min_bb: int = 2,
    keep_runtime: bool = False,
    batch_size: int = 64,
    top_k: int = 10,
    device_id: str | None = None,
) -> list[dict[str, Any]]:
    rows, target_metadata = build_target_rows(
        pseudo_json=pseudo_json,
        label_map=label_map,
        symbol_normalization=symbol_normalization,
        min_size=min_size,
        min_bb=min_bb,
        keep_runtime=keep_runtime,
    )
    if not rows:
        raise SystemExit("No target functions survived inference filtering.")

    target_matrix = embed_rows(rows, model_path, tokenizer_path, max_len, batch_size, device_id)
    reference_ids, reference_matrix = load_embeddings(Path(reference_embeddings).expanduser())
    reference_meta = load_metadata(Path(reference_metadata).expanduser())
    categories = load_categories(categories_path)

    results = []
    for row, target_meta, embedding in zip(rows, target_metadata, target_matrix):
        hits = []
        for ref_i, score in top_neighbors(embedding, reference_matrix, top_k):
            ref_id = reference_ids[ref_i]
            meta = reference_meta.get(ref_id, {})
            canonical_id = str(meta.get("canonical_id") or "")
            hits.append(
                {
                    "idx": ref_id,
                    "score": score,
                    "library": meta.get("library"),
                    "name": meta.get("name"),
                    "canonical_id": canonical_id,
                    "category": categories.get(canonical_id),
                    "source_json": meta.get("source_json"),
                    "address": meta.get("address"),
                    "size": meta.get("size"),
                    "bb_num": meta.get("bb_num"),
                }
            )
        predicted_category, category_scores = predict_category(hits, categories)
        results.append(
            {
                "target_idx": row["idx"],
                "target_library": target_meta.get("library"),
                "target_name": target_meta.get("name"),
                "target_address": target_meta.get("address"),
                "target_size": target_meta.get("size"),
                "target_bb_num": target_meta.get("bb_num"),
                "predicted_category": predicted_category,
                "category_score_sums": category_scores,
                "neighbors": hits,
            }
        )
    return results

def write_jsonl(results: list[dict[str, Any]], out_path: str) -> None:
    path = Path(out_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item) + "\n")

def print_summary(results: list[dict[str, Any]], limit: int = 20) -> None:
    category_counts = Counter(str(item.get("predicted_category") or "unknown") for item in results)
    print(f"Retrieved neighbors for {len(results)} target functions.")
    print("Predicted categories:", dict(category_counts))
    print(f"Top {min(limit, len(results))} target functions by nearest-neighbor score:")
    ranked = sorted(results, key=lambda item: item["neighbors"][0]["score"] if item["neighbors"] else -1.0, reverse=True)
    for item in ranked[:limit]:
        first = item["neighbors"][0] if item["neighbors"] else {}
        print(
            f"{first.get('score', 0.0):0.4f}  "
            f"{item.get('predicted_category') or 'unknown':24}  "
            f"{item.get('target_name') or ''} -> "
            f"{first.get('library') or ''}:{first.get('name') or ''}"
        )

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare one target pseudo JSON against a reference embedding corpus.")
    parser.add_argument("--pseudo-json", required=True, help="Target pseudo JSON exported by tool.py/Ghidra.")
    parser.add_argument("--model-path", required=True, help="Embedding model checkpoint.")
    parser.add_argument("--tokenizer-path", required=True, help="Tokenizer path used for the reference corpus.")
    parser.add_argument("--reference-embeddings", required=True, help="Reference corpus embeddings pickle.")
    parser.add_argument("--reference-metadata", required=True, help="Reference corpus metadata JSONL.")
    parser.add_argument("--categories", default=None, help="Optional canonical_id -> category JSON label map.")
    parser.add_argument("--label-map", default=None, help="Optional target canonical-id label map.")
    parser.add_argument("--output", required=True, help="Output JSONL path for target matches.")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--min-size", type=int, default=20)
    parser.add_argument("--min-bb", type=int, default=2)
    parser.add_argument("--keep-runtime", action="store_true")
    parser.add_argument(
        "--symbol-normalization",
        choices=("none", "function_names", "all_symbols"),
        default="none",
        help="Use the same normalization mode that was used for the reference corpus.",
    )
    parser.add_argument("--device-id", default=None, help="CUDA device id, or 'cpu'.")
    parser.add_argument("--summary-limit", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = retrieve_target_functions(
        pseudo_json=args.pseudo_json,
        model_path=args.model_path,
        tokenizer_path=args.tokenizer_path,
        reference_embeddings=args.reference_embeddings,
        reference_metadata=args.reference_metadata,
        categories_path=args.categories,
        label_map=args.label_map,
        symbol_normalization=args.symbol_normalization,
        max_len=args.max_len,
        min_size=args.min_size,
        min_bb=args.min_bb,
        keep_runtime=args.keep_runtime,
        batch_size=args.batch_size,
        top_k=args.top_k,
        device_id=args.device_id,
    )
    write_jsonl(results, args.output)
    print(f"Wrote: {args.output}")
    print_summary(results, limit=args.summary_limit)

if __name__ == "__main__":
    main()
