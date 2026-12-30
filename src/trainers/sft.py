"""阶段 2：监督微调 (Supervised Fine-Tuning / 精调)。

在演示数据（指令-回答对）上做标准的因果语言模型训练（next-token prediction）。
若已有预训练模型 pretrain.pt，则从它初始化；否则从随机初始化开始。
训练好的模型有两个用途：
  1. 作为 PPO 阶段的策略初始化（Actor）；
  2. 复制一份冻结作为参考模型（Reference），用于 KL 约束防止跑偏。
"""

import os

import torch
import torch.nn.functional as F

from models import TransformerLM
from utils import set_seed, get_device, pad_sequences, save_checkpoint, load_checkpoint


def _collate(examples, pad_id, device):
    ids, mask = pad_sequences(examples, pad_id)
    ids = ids.to(device)
    labels = ids.clone()
    # padding 不参与 loss
    labels[ids == pad_id] = -100
    return ids, labels


def train_sft(cfg, dataset, verbose=True):
    set_seed(cfg.sft.seed)
    device = get_device(cfg.device)
    tok = dataset.tokenizer
    model = TransformerLM(tok.vocab_size, cfg.model).to(device)
    pretrain_path = os.path.join(cfg.save_dir, "pretrain.pt")
    if os.path.exists(pretrain_path):
        state = load_checkpoint(pretrain_path, map_location=device)
        model.load_state_dict(state["model"])
        if verbose:
            print(f"[SFT] 从预训练模型初始化: {pretrain_path}")
    elif verbose:
        print("[SFT] 未找到预训练模型 pretrain.pt，从随机初始化开始")
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.sft.lr)

    model.train()
    n = len(dataset.sft_examples)
    log_every = max(1, cfg.sft.epochs // 10)

    for epoch in range(cfg.sft.epochs):
        perm = torch.randperm(n).tolist()
        total_loss = 0.0
        for start in range(0, n, cfg.sft.batch_size):
            batch = [dataset.sft_examples[i] for i in perm[start:start + cfg.sft.batch_size]]
            ids, labels = _collate(batch, tok.pad_id, device)
            logits, _ = model(ids)
            # 因果错位预测：位置 t 预测 t+1
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.sft.grad_clip)
            optimizer.step()
            total_loss += loss.item() * len(batch)
        if verbose and ((epoch + 1) % log_every == 0 or epoch == 0):
            print(f"[SFT] epoch {epoch + 1:>3}/{cfg.sft.epochs}  loss={total_loss / n:.4f}")

    os.makedirs(cfg.save_dir, exist_ok=True)
    save_path = os.path.join(cfg.save_dir, "sft.pt")
    save_checkpoint(save_path, {
        "model": model.state_dict(),
        "vocab_size": tok.vocab_size,
        "model_cfg": cfg.model.__dict__,
    })
    tok.save(os.path.join(cfg.save_dir, "tokenizer.json"))
    if verbose:
        print(f"[SFT] 已保存到 {save_path}")
    return model
