import numpy as np
from datasets import load_from_disk


def _select(ds, size):
    if size is None:
        return ds
    return ds.select(range(min(size, len(ds))))


def load_hf_dataset_with_token_res(path, size=None):
    ds = _select(load_from_disk(path), size)
    ids1 = np.asarray(ds["input_ids1"])
    mask1 = np.asarray(ds["attention_mask1"])
    ids2 = np.asarray(ds["input_ids2"])
    mask2 = np.asarray(ds["attention_mask2"])
    scores = np.asarray(ds["score"], dtype=float)
    return ids1, mask1, ids2, mask2, scores, len(ds)


def load_hf_test_dataset_ordered_by_idx(path):
    ds = load_from_disk(path)
    if "idx" in ds.column_names:
        ds = ds.sort("idx")
        idx = np.asarray(ds["idx"])
    else:
        idx = np.arange(len(ds))
    ids = np.asarray(ds["input_ids"])
    masks = np.asarray(ds["attention_mask"])
    return idx, ids, masks
