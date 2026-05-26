from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from Training.data_handler import load_hf_dataset_with_token_res, load_hf_test_dataset_ordered_by_idx


def build_pair_loader(
    ds_path: str,
    batch_size: int,
    shuffle: bool,
    size: Optional[int] = None,
    drop_last: bool = False,
) -> DataLoader:
    input_ids1, attention_mask1, input_ids2, attention_mask2, scores, _ = load_hf_dataset_with_token_res(ds_path, size=size)
    dataset = TensorDataset(
        torch.Tensor(np.array(input_ids1)).long(), torch.Tensor(np.array(attention_mask1)).int(),
        torch.Tensor(np.array(input_ids2)).long(), torch.Tensor(np.array(attention_mask2)).int(),
        torch.Tensor(scores)
    )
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
