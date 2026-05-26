from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from typing import Optional

import torch
from tqdm import tqdm

from Training.data import build_test_loader
from Training.modeling import mean_pooling, normalize_embeddings, build_model

log = logging.getLogger("jina")


@dataclass
class InferenceConfig:
    model_path: str
    ds_path: str
    out_path: str
    batch_size: int = 256
    device_id: Optional[str] = None


def run_inference(cfg: InferenceConfig, device: torch.device) -> None:
    model = build_model(cfg.model_path, device)
    idx, test_loader = build_test_loader(cfg.ds_path, batch_size=cfg.batch_size)

    res = []
    for batch in tqdm(test_loader):
        model.eval()
        with torch.no_grad():
            input_ids, attention_mask = batch
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            output = model(input_ids=input_ids, attention_mask=attention_mask)
            embeddings = normalize_embeddings(mean_pooling(output, attention_mask))
            res.extend(embeddings.detach().cpu().numpy().tolist())
        if device.type == "cuda":
            torch.cuda.empty_cache()
    with open(cfg.out_path, "wb") as file:
        pickle.dump([idx, res], file)
    log.info(f"Inference: Results saved to {cfg.out_path} (idx + embeddings)")
