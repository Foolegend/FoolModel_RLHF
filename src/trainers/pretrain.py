"""阶段 1：预训练 (Pretraining)。

在大量无标签通用文本上做自监督的下一 token 预测（因果语言模型损失），
让模型先学到基础语言能力（字符/词之间的搭配规律）。
预训练得到的模型作为 SFT（精调）阶段的初始化。
"""

import os

import torch
import torch.nn.functional as F

from models import TransformerLM
from utils import set_seed, get_device, pad_sequences, save_checkpoint


def _collate(examples, pad_id, device):
    ids, mask = pad_sequences(examples, pad_id)
    ids = ids.to(device)
    labels = ids.clone()
    # padding 不参与 loss
    labels[ids == pad_id] = -100
    return ids, labels


def train_pretrain(cfg, dataset, verbose=True):
    set_seed(cfg.pretrain.seed)
    device = get_device(cfg.device)
    tok = dataset.tokenizer
    model = TransformerLM(tok.vocab_size, cfg.model).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.pretrain.lr)

    model.train()
    n = len(dataset.pretrain_examples)
    log_every = max(1, cfg.pretrain.epochs // 10)

    for epoch in range(cfg.pretrain.epochs):
        perm = torch.randperm(n).tolist()
        total_loss = 0.0
        for start in range(0, n, cfg.pretrain.batch_size):
            batch = [dataset.pretrain_examples[i] for i in perm[start:start + cfg.pretrain.batch_size]]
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.pretrain.grad_clip)
            optimizer.step()
            total_loss += loss.item() * len(batch)
        if verbose and ((epoch + 1) % log_every == 0 or epoch == 0):
            print(f"[PRE] epoch {epoch + 1:>3}/{cfg.pretrain.epochs}  loss={total_loss / n:.4f}")

    os.makedirs(cfg.save_dir, exist_ok=True)
    save_path = os.path.join(cfg.save_dir, "pretrain.pt")
    save_checkpoint(save_path, {
        "model": model.state_dict(),
        "vocab_size": tok.vocab_size,
        "model_cfg": cfg.model.__dict__,
    })
    tok.save(os.path.join(cfg.save_dir, "tokenizer.json"))
    if verbose:
        print(f"[PRE] 已保存到 {save_path}")
    return model
