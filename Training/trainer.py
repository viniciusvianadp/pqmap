from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import numpy as np
from torch.amp import GradScaler, autocast
from tqdm import tqdm
import pytorch_warmup as warmup

from Training.data import build_pair_loader
from Training.modeling import CoSENTLoss, mean_pooling, normalize_embeddings, build_model

log = logging.getLogger("jina")


@dataclass
class TrainingConfig:
    model_path: str
    train_ds: str
    eval_ds: str
    output_dir: str
    batch_size: int = 16
    eval_batch_size: int = 64
    num_epochs: int = 1
    lr: float = 1e-5
    train_size: Optional[int] = None
    eval_size: Optional[int] = 30000
    warmup_steps: int = 10
    logging_step: int = 1000
    eval_steps: int = 25
    save_steps: Optional[int] = None
    drop_last: bool = True
    balanced_label_batches: bool = False
    seed: int = 20261129


def evaluate(model: torch.nn.Module, eval_loader: torch.utils.data.DataLoader, device: torch.device) -> float:
    model.eval()
    loss_fn = CoSENTLoss()
    total_loss = 0.0
    num_batches = 0
    for batch in tqdm(eval_loader):
        with torch.no_grad():
            input_ids1, attention_mask1, input_ids2, attention_mask2, labels = batch
            
            input_ids1 = input_ids1.to(device)
            attention_mask1 = attention_mask1.to(device)
            output1 = model(input_ids=input_ids1, attention_mask=attention_mask1)
            embeddings1 = normalize_embeddings(mean_pooling(output1, attention_mask1))

            input_ids2 = input_ids2.to(device)
            attention_mask2 = attention_mask2.to(device)
            output2 = model(input_ids=input_ids2, attention_mask=attention_mask2)
            embeddings2 = normalize_embeddings(mean_pooling(output2, attention_mask2))

            sims = torch.cosine_similarity(embeddings1, embeddings2)
            batch_loss = loss_fn(sims, labels.to(device))
            total_loss += batch_loss.detach().cpu().item()
            num_batches += 1
        if device.type == "cuda":
            torch.cuda.empty_cache()
            
    eval_loss = total_loss / max(1, num_batches)
    return float(eval_loss)


def train_loop(cfg: TrainingConfig, device: torch.device) -> None:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)

    model = build_model(cfg.model_path, device)

    log.info("Trainer: Loading evaluation datasets...")
    eval_loader = build_pair_loader(cfg.eval_ds, batch_size=cfg.eval_batch_size, shuffle=False, size=cfg.eval_size)

    log.info("Trainer: Loading training datasets...")
    train_loader = build_pair_loader(
        cfg.train_ds, batch_size=cfg.batch_size, shuffle=not cfg.balanced_label_batches,
        size=cfg.train_size, drop_last=cfg.drop_last,
        balanced_labels=cfg.balanced_label_batches, seed=cfg.seed,
    )
    if cfg.balanced_label_batches:
        log.info("Trainer: Using balanced positive/negative batches (seed %s)", cfg.seed)

    loss_fn = CoSENTLoss()
    num_steps = len(train_loader) * cfg.num_epochs
    save_steps = cfg.save_steps or max(1, int(num_steps / 16))

    # The foreach implementation allocates large temporary tensor lists during
    # optimizer updates. Disabling it reduces peak memory on Colab T4 GPUs.
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, foreach=False)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_steps)
    warmup_scheduler = warmup.LinearWarmup(optimizer, cfg.warmup_steps)
    scaler = GradScaler(enabled=(device.type == "cuda"))

    global_step = 0
    last_eval_step = 0
    best_eval = float("inf")
    best_path = None

    for epoch in range(cfg.num_epochs):
        log.info(f"Trainer: Starting epoch {epoch+1}/{cfg.num_epochs}")
        total_loss = 0.0
        for batch in tqdm(train_loader):
            model.train()
            input_ids1, attention_mask1, input_ids2, attention_mask2, labels = batch
            input_ids = torch.cat((input_ids1, input_ids2), dim=0).to(device)
            attention_mask = torch.cat((attention_mask1, attention_mask2), dim=0).to(device)
            optimizer.zero_grad()
            with autocast(device_type=device.type, enabled=(device.type == "cuda")):
                output = model(input_ids=input_ids, attention_mask=attention_mask)
                embeddings = normalize_embeddings(mean_pooling(output, attention_mask))
                batch_size = input_ids1.shape[0]
                embeddings1 = embeddings[:batch_size]
                embeddings2 = embeddings[batch_size:]
                sims = torch.cosine_similarity(embeddings1, embeddings2)
                loss = loss_fn(sims, labels.to(device))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            with warmup_scheduler.dampening():
                lr_scheduler.step()
            total_loss += loss.detach().cpu().item()

            global_step += 1
            if global_step % cfg.logging_step == 0:
                log.info(f"Trainer: Step {global_step}/{num_steps}, Loss: {total_loss/cfg.logging_step:.6f}")
                total_loss = 0.0
            if global_step % cfg.eval_steps == 0:
                eval_loss = evaluate(model, eval_loader, device)
                log.info(f"Trainer: Loss on evaluation set: {eval_loss:.6f}")
                if eval_loss < best_eval:
                    best_eval = eval_loss
                    best_path = Path(cfg.output_dir) / "best"
                    best_path.mkdir(parents=True, exist_ok=True)
                    model.save_pretrained(best_path)
                last_eval_step = global_step
            if global_step % save_steps == 0:
                save_path = Path(cfg.output_dir) / f"checkpoint_step{global_step}"
                save_path.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(save_path)

    if global_step and last_eval_step != global_step:
        eval_loss = evaluate(model, eval_loader, device)
        log.info(f"Trainer: Final evaluation loss: {eval_loss:.6f}")
        if eval_loss < best_eval:
            best_eval = eval_loss
            best_path = Path(cfg.output_dir) / "best"
            best_path.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_path)

    final_path = Path(cfg.output_dir) / "final"
    final_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(final_path)

    if best_eval < float("inf") and best_path:
        log.info(f"Trainer: Best checkpoint saved at {best_path} (loss {best_eval:.6f})")
