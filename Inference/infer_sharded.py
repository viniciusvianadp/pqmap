"""Run resumable embedding inference over a HF dataset.

Writes one pickle shard per dataset range, then optionally merges shards into
the same [idx, embeddings] format used by Training.train infer.
"""

from __future__ import annotations

import argparse
import math
import pickle
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from Training.modeling import build_model, mean_pooling, normalize_embeddings, set_device

def shard_path(shard_dir: Path, shard_idx: int) -> Path:
    return shard_dir / f"shard_{shard_idx:05d}.pkl"

def run_shard(
    model: torch.nn.Module,
    ds,
    shard_idx: int,
    start: int,
    end: int,
    batch_size: int,
    shard_dir: Path,
    device: torch.device,
) -> None:
    out_path = shard_path(shard_dir, shard_idx)
    if out_path.exists():
        print(f"[skip] {out_path}")
        return

    part = ds.select(range(start, end))
    idx = list(part["idx"])
    input_ids = torch.tensor(np.asarray(part["input_ids"]), dtype=torch.long)
    attention_mask = torch.tensor(np.asarray(part["attention_mask"]), dtype=torch.int)
    loader = DataLoader(TensorDataset(input_ids, attention_mask), batch_size=batch_size, shuffle=False)

    embeddings = []
    model.eval()
    for batch in tqdm(loader, desc=f"shard {shard_idx} [{start}:{end}]"):
        with torch.no_grad():
            batch_ids, batch_mask = batch
            batch_ids = batch_ids.to(device)
            batch_mask = batch_mask.to(device)
            output = model(input_ids=batch_ids, attention_mask=batch_mask)
            pooled = normalize_embeddings(mean_pooling(output, batch_mask))
            embeddings.extend(pooled.detach().cpu().numpy().tolist())
        if device.type == "cuda":
            torch.cuda.empty_cache()

    tmp_path = out_path.with_suffix(".tmp")
    with tmp_path.open("wb") as f:
        pickle.dump([idx, embeddings], f)
    tmp_path.replace(out_path)
    print(f"[write] {out_path} ({len(idx)} embeddings)")

def merge_shards(shard_dir: Path, out_path: Path) -> None:
    ids = []
    embeddings = []
    paths = sorted(shard_dir.glob("shard_*.pkl"))
    if not paths:
        raise SystemExit(f"No shards found in {shard_dir}")
    for path in tqdm(paths, desc="Merging shards"):
        with path.open("rb") as f:
            shard_ids, shard_embeddings = pickle.load(f)
        ids.extend(shard_ids)
        embeddings.extend(shard_embeddings)
    with out_path.open("wb") as f:
        pickle.dump([ids, embeddings], f)
    print(f"[write] {out_path} ({len(ids)} embeddings)")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resumable sharded embedding inference.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--ds-path", required=True)
    parser.add_argument("--shard-dir", required=True)
    parser.add_argument("--out-path", required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--shard-size", type=int, default=5000)
    parser.add_argument("--device-id", default=None)
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--no-merge", action="store_true")
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    shard_dir = Path(args.shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out_path)

    if not args.merge_only:
        device = set_device(args.device_id)
        ds = load_from_disk(args.ds_path)
        model = build_model(args.model_path, device)
        n_shards = math.ceil(len(ds) / args.shard_size)
        print(f"[info] dataset={len(ds)} shard_size={args.shard_size} shards={n_shards}")
        for shard_idx in range(n_shards):
            start = shard_idx * args.shard_size
            end = min(len(ds), start + args.shard_size)
            run_shard(model, ds, shard_idx, start, end, args.batch_size, shard_dir, device)

    if not args.no_merge:
        merge_shards(shard_dir, out_path)

if __name__ == "__main__":
    main()
