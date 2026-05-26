from __future__ import annotations

import os
from typing import Optional

import torch
import torch.nn.functional as F
from transformers import AutoModel


def set_device(device_id: Optional[str] = None) -> torch.device:
    if device_id is not None:
        if device_id == "" or device_id.lower() == "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(device_id)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(model_path: str, device: torch.device) -> AutoModel:
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True).to(device)
    model.max_seq_length = 1024
    return model


def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)


def normalize_embeddings(embeddings: torch.Tensor) -> torch.Tensor:
    return F.normalize(embeddings, p=2, dim=1)


class CoSENTLoss(torch.nn.Module):
    def __init__(self, scale: float = 20.0):
        super().__init__()
        self.scale = scale

    def forward(self, scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        scores = scores * self.scale
        scores = scores[:, None] - scores[None, :]
        labels = labels[:, None] < labels[None, :]
        labels = labels.float()
        scores = scores - (1 - labels) * 1e12
        scores = torch.cat((torch.zeros(1, device=scores.device), scores.view(-1)), dim=0)
        loss = torch.logsumexp(scores, dim=0)
        return loss
