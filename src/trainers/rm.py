"""阶段 2：奖励模型 (Reward Model) 训练。

使用 Bradley-Terry 偏好模型：
    P(chosen > rejected) = sigmoid(r_chosen - r_rejected)
损失函数：
    L = -log sigmoid(r_chosen - r_rejected)
"""

import os

import torch
import torch.nn.functional as F

from models import RewardModel
from utils import set_seed, get_device, pad_sequences, save_checkpoint, load_checkpoint


def collate_pairs(pairs, pad_id, device):
    chosen = [c for c, _ in pairs]
    rejected = [r for _, r in pairs]
    c_ids, c_mask = pad_sequences(chosen, pad_id, device)
    r_ids, r_mask = pad_sequences(rejected, pad_id, device)
    return c_ids, c_mask, r_ids, r_mask


@torch.no_grad()
def score_sequences(rm, seqs, pad_id, device):
    """给一组 token 序列打分，返回 (B,) 的奖励值。"""
    ids, mask = pad_sequences(seqs, pad_id, device)
    return rm(ids, mask)


def train_rm(cfg, dataset, verbose=True):
    set_seed(cfg.rm.seed)
    device = get_device(cfg.device)
    tok = dataset.tokenizer
    rm = RewardModel(tok.vocab_size, cfg.model).to(device)
    optimizer = torch.optim.Adam(rm.parameters(), lr=cfg.rm.lr)

    rm.train()
    n = len(dataset.pairs)
    log_every = max(1, cfg.rm.epochs // 10)

    for epoch in range(cfg.rm.epochs):
        perm = torch.randperm(n).tolist()
        total_loss = 0.0
        correct = 0
        total = 0
        for start in range(0, n, cfg.rm.batch_size):
            batch = [dataset.pairs[i] for i in perm[start:start + cfg.rm.batch_size]]
            c_ids, c_mask, r_ids, r_mask = collate_pairs(batch, tok.pad_id, device)
            r_chosen = rm(c_ids, c_mask)
            r_rejected = rm(r_ids, r_mask)
            loss = -F.logsigmoid(r_chosen - r_rejected).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(rm.parameters(), cfg.rm.grad_clip)
            optimizer.step()
            total_loss += loss.item() * len(batch)
            correct += (r_chosen > r_rejected).sum().item()
            total += len(batch)
        if verbose and ((epoch + 1) % log_every == 0 or epoch == 0):
            acc = correct / total
            print(f"[RM ] epoch {epoch + 1:>3}/{cfg.rm.epochs}  loss={total_loss / n:.4f}  acc={acc:.2f}")

    save_path = os.path.join(cfg.save_dir, "rm.pt")
    save_checkpoint(save_path, {
        "model": rm.state_dict(),
        "vocab_size": tok.vocab_size,
        "model_cfg": cfg.model.__dict__,
    })
    if verbose:
        print(f"[RM ] 已保存到 {save_path}")
    return rm


def load_rm(cfg, vocab_size, device):
    path = os.path.join(cfg.save_dir, "rm.pt")
    state = load_checkpoint(path, map_location=device)
    rm = RewardModel(vocab_size, cfg.model).to(device)
    rm.load_state_dict(state["model"])
    rm.eval()
    return rm
