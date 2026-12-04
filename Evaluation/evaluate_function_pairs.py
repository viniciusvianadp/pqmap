"""Evaluate PQMap cosine scores on a held-out function-pair dataset.

Calibrates a binary cosine-similarity threshold on train.json by maximizing
pair-level F1, then reports precision, recall, F1, and confusion counts on
eval.json. Run from the repository root with:

python -m pqmap.Evaluation.evaluate_function_pairs \\
  --dataset corpus/fedora42-43-pairs-final \\
  --export-root corpus/exports \\
  --model checkpoints/pq_v5_noname_balanced/best \\
  --tokenizer checkpoints/full_1e \\
  --output corpus/fedora42-43-pairs-final/evaluation.json
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from DatasetBuilder.build_pairs import anonymize_identifiers


def read_pairs(path: Path) -> list[dict[str, Any]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return rows


def load_functions(
    pair_sets: dict[str, list[dict[str, Any]]], export_root: Path, normalization: str
) -> tuple[dict[tuple[str, str], str], dict[str, dict[str, Any]]]:
    """Load unique referenced functions, keyed by (relative export path, address)."""
    cache: dict[str, dict[str, Any]] = {}
    code_by_key: dict[tuple[str, str], str] = {}
    for rows in pair_sets.values():
        for row in rows:
            for side in ("left", "right"):
                endpoint = row[side]
                relative_export = str(endpoint["export"])
                address = str(endpoint["address"])
                key = (relative_export, address)
                if key in code_by_key:
                    continue
                if relative_export not in cache:
                    path = export_root / relative_export
                    if not path.is_file():
                        raise FileNotFoundError(f"Pseudo export not found: {path}")
                    cache[relative_export] = json.loads(path.read_text(encoding="utf-8"))
                data = cache[relative_export]
                if address not in data:
                    raise KeyError(f"Address {address} is missing from {export_root / relative_export}")
                record = data[address]
                code = str(record.get("decompiled_code") or "").strip()
                if not code:
                    raise ValueError(f"Empty pseudocode for {relative_export}:{address}")
                code_by_key[key] = anonymize_identifiers(code, normalization)
    return code_by_key, cache


def embed_functions(
    code_by_key: dict[tuple[str, str], str], model_path: str, tokenizer_path: str,
    max_length: int, batch_size: int, device_name: str,
) -> tuple[dict[tuple[str, str], np.ndarray], str]:
    device = torch.device(device_name)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True).to(device)
    model.eval()

    keys = list(code_by_key)
    vectors: dict[tuple[str, str], np.ndarray] = {}
    for start in range(0, len(keys), batch_size):
        batch_keys = keys[start : start + batch_size]
        encoded = tokenizer(
            [code_by_key[key] for key in batch_keys],
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        with torch.inference_mode():
            if device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    output = model(input_ids=input_ids, attention_mask=attention_mask)
                    token_embeddings = output[0]
                    expanded_mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).to(token_embeddings.dtype)
                    pooled = (token_embeddings * expanded_mask).sum(dim=1) / expanded_mask.sum(dim=1).clamp(min=1e-9)
            else:
                output = model(input_ids=input_ids, attention_mask=attention_mask)
                token_embeddings = output[0]
                expanded_mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).to(token_embeddings.dtype)
                pooled = (token_embeddings * expanded_mask).sum(dim=1) / expanded_mask.sum(dim=1).clamp(min=1e-9)
            pooled = F.normalize(pooled.float(), p=2, dim=1)
        for key, vector in zip(batch_keys, pooled.cpu().numpy()):
            vectors[key] = vector
        print(f"Embedded {min(start + len(batch_keys), len(keys))}/{len(keys)}", flush=True)
    return vectors, str(device)


def score_pairs(rows: list[dict[str, Any]], vectors: dict[tuple[str, str], np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    scores = np.asarray([
        float(np.dot(vectors[(str(row["left"]["export"]), str(row["left"]["address"]))],
                     vectors[(str(row["right"]["export"]), str(row["right"]["address"]))]))
        for row in rows
    ], dtype=np.float64)
    return labels, scores


def metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    predicted = scores >= threshold
    actual = labels == 1
    tp = int(np.sum(predicted & actual))
    fp = int(np.sum(predicted & ~actual))
    fn = int(np.sum(~predicted & actual))
    tn = int(np.sum(~predicted & ~actual))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": float(threshold), "pairs": int(len(labels)),
        "positive_pairs": int(actual.sum()), "negative_pairs": int((~actual).sum()),
        "true_positive": tp, "false_positive": fp,
        "false_negative": fn, "true_negative": tn,
        "precision": precision, "recall": recall, "f1": f1,
    }


def calibrate_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, dict[str, Any]]:
    unique = np.unique(scores)
    candidates = [float(unique[0] - 1e-7), *map(float, unique)]
    candidates.extend(float((a + b) / 2) for a, b in zip(unique[:-1], unique[1:]))
    results = [metrics(labels, scores, threshold) for threshold in candidates]
    best = max(results, key=lambda result: (result["f1"], result["precision"], result["threshold"]))
    return best["threshold"], best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Dataset directory; default pair files are train.json and eval.json")
    parser.add_argument("--eval-file", type=Path, default=None, help="Optional evaluation JSON file outside dataset/eval.json")
    parser.add_argument("--calibration-file", type=Path, default=None, help="Optional calibration pair JSON; required only when no fixed threshold is supplied")
    parser.add_argument("--export-root", type=Path, required=True, help="Root containing the referenced Fedora pseudo exports")
    parser.add_argument("--model", required=True, help="Trained model checkpoint directory")
    parser.add_argument("--tokenizer", required=True, help="Tokenizer directory, e.g. full_1e")
    parser.add_argument("--output", type=Path, required=True, help="JSON metrics report path")
    parser.add_argument("--details-output", type=Path, default=None, help="Optional CSV with each pair's score and prediction")
    parser.add_argument("--max-length", type=int, default=512, help="Match the PQMap pair dataset truncation length")
    parser.add_argument("--batch-size", type=int, default=4, help="Small default suitable for a Colab T4")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--normalization", choices=("none", "function_names", "all_symbols"), default="function_names")
    parser.add_argument("--threshold", type=float, default=None, help="Fixed cosine threshold; default calibrates on train.json F1")
    args = parser.parse_args()

    eval_path = args.eval_file or args.dataset / "eval.json"
    eval_rows = read_pairs(eval_path)
    train_path = args.calibration_file or args.dataset / "train.json"
    if args.threshold is None:
        if not train_path.is_file():
            raise FileNotFoundError("Without --threshold, provide train.json or --calibration-file for threshold calibration")
        train_rows = read_pairs(train_path)
        if not train_rows:
            raise ValueError("Calibration pair file must contain pairs")
    else:
        train_rows = read_pairs(train_path) if train_path.is_file() else []
    if not eval_rows:
        raise ValueError(f"Evaluation pair file is empty: {eval_path}")
    pair_sets = {"eval": eval_rows}
    if train_rows:
        pair_sets["calibration"] = train_rows
    code_by_key, _ = load_functions(pair_sets, args.export_root, args.normalization)
    vectors, used_device = embed_functions(
        code_by_key, args.model, args.tokenizer, args.max_length, args.batch_size, args.device
    )
    train_labels, train_scores = score_pairs(train_rows, vectors) if train_rows else (None, None)
    eval_labels, eval_scores = score_pairs(eval_rows, vectors)

    if args.threshold is None:
        threshold, calibration = calibrate_threshold(train_labels, train_scores)
        threshold_source = "train.json F1-maximizing threshold"
    else:
        threshold = args.threshold
        calibration = metrics(train_labels, train_scores, threshold) if train_rows else None
        threshold_source = "user-provided threshold"
    report = {
        "model": args.model, "tokenizer": args.tokenizer,
        "device": used_device, "max_length": args.max_length,
        "normalization": args.normalization,
        "threshold_source": threshold_source,
        "train_calibration": calibration,
        "evaluation_file": str(eval_path),
        "evaluation": metrics(eval_labels, eval_scores, threshold),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.details_output:
        args.details_output.parent.mkdir(parents=True, exist_ok=True)
        with args.details_output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=[
                "pair_index", "reason", "label", "score", "prediction", "correct",
                "left_id", "left_export", "left_address", "right_id", "right_export", "right_address",
            ])
            writer.writeheader()
            for index, (row, score) in enumerate(zip(eval_rows, eval_scores)):
                prediction = int(score >= threshold)
                writer.writerow({
                    "pair_index": index, "reason": row.get("reason", ""),
                    "label": int(row["label"]), "score": float(score),
                    "prediction": prediction, "correct": int(prediction == int(row["label"])),
                    "left_id": row["left"]["id"], "left_export": row["left"]["export"],
                    "left_address": row["left"]["address"], "right_id": row["right"]["id"],
                    "right_export": row["right"]["export"], "right_address": row["right"]["address"],
                })
    print(json.dumps(report, indent=2))
    print(f"Wrote metrics: {args.output}")
    if args.details_output:
        print(f"Wrote pair scores: {args.details_output}")


if __name__ == "__main__":
    main()
