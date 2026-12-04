from __future__ import annotations

from typing import Iterator, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler, TensorDataset

from Training.data_handler import load_hf_dataset_with_token_res, load_hf_test_dataset_ordered_by_idx


class BalancedLabelBatchSampler(Sampler[list[int]]):
    """Yield batches with equal numbers of positive and negative pairs."""

    def __init__(self, labels: np.ndarray, batch_size: int, seed: int):
        if batch_size < 2 or batch_size % 2:
            raise ValueError("Balanced-label batching requires an even batch size of at least 2")
        self.batch_size = batch_size
        self.per_label = batch_size // 2
        self.seed = seed
        self.epoch = 0
        rounded = np.rint(labels).astype(int)
        if not np.isin(rounded, (0, 1)).all():
            raise ValueError("Balanced-label batching requires binary pair labels")
        self.positive = np.flatnonzero(rounded == 1).tolist()
        self.negative = np.flatnonzero(rounded == 0).tolist()
        if not self.positive or not self.negative:
            raise ValueError("Balanced-label batching requires both positive and negative pairs")

    def __len__(self) -> int:
        # Keep every yielded batch balanced; leftover examples are not repeated.
        return min(len(self.positive), len(self.negative)) // self.per_label

    def __iter__(self) -> Iterator[list[int]]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        self.epoch += 1
        positive = torch.randperm(len(self.positive), generator=generator).tolist()
        negative = torch.randperm(len(self.negative), generator=generator).tolist()
        positives = [self.positive[i] for i in positive]
        negatives = [self.negative[i] for i in negative]
        count = len(self)
        for batch_index in range(count):
            start = batch_index * self.per_label
            batch = positives[start : start + self.per_label]
            batch += negatives[start : start + self.per_label]
            if len(batch) == self.batch_size:
                yield batch


def build_pair_loader(
    ds_path: str,
    batch_size: int,
    shuffle: bool,
    size: Optional[int] = None,
    drop_last: bool = False,
    balanced_labels: bool = False,
    seed: int = 20261129,
) -> DataLoader:
    input_ids1, attention_mask1, input_ids2, attention_mask2, scores, _ = load_hf_dataset_with_token_res(ds_path, size=size)
    dataset = TensorDataset(
        torch.Tensor(np.array(input_ids1)).long(), torch.Tensor(np.array(attention_mask1)).int(),
        torch.Tensor(np.array(input_ids2)).long(), torch.Tensor(np.array(attention_mask2)).int(),
        torch.Tensor(scores)
    )
    if balanced_labels:
        sampler = BalancedLabelBatchSampler(scores, batch_size, seed)
        return DataLoader(dataset, batch_sampler=sampler)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)


def build_test_loader(
    ds_path: str,
    batch_size: int,
) -> Tuple[list, DataLoader]:
    idx, input_ids, attention_mask = load_hf_test_dataset_ordered_by_idx(ds_path)
    dataset = TensorDataset(
        torch.Tensor(np.array(input_ids)).long(), torch.Tensor(np.array(attention_mask)).int()
    )
    return idx, DataLoader(dataset, batch_size=batch_size, shuffle=False)
