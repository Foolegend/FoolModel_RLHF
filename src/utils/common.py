"""通用工具函数：随机种子、设备、padding、checkpoint。"""

import os
import random

import torch


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device="auto"):
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def pad_sequences(seqs, pad_id, device=None):
    """把变长 token 列表右填充成 batch。

    返回:
        ids:  (B, T) long
        mask: (B, T) float，1 表示有效 token，0 表示 padding
    """
    max_len = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), max_len), dtype=torch.float)
    for i, s in enumerate(seqs):
        if len(s) == 0:
            continue
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, : len(s)] = 1.0
    if device is not None:
        ids = ids.to(device)
        mask = mask.to(device)
    return ids, mask


def last_valid_index(padding_mask):
    """返回每个样本最后一个有效 token 的下标（mask 为 1 的最大位置）。"""
    b, t = padding_mask.shape
    pos = torch.arange(t, device=padding_mask.device).unsqueeze(0).expand(b, t)
    return torch.where(padding_mask.bool(), pos, torch.full_like(pos, -1)).max(dim=1).values


def save_checkpoint(path, state):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path, map_location="cpu"):
    return torch.load(path, map_location=map_location)
