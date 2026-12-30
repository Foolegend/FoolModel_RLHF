"""奖励模型：取最后一个有效 token 的隐状态，接线性头输出标量分数。"""

import torch
import torch.nn as nn

from .backbone import TransformerBackbone
from utils import last_valid_index


class RewardModel(nn.Module):
    def __init__(self, vocab_size, cfg):
        super().__init__()
        self.cfg = cfg
        self.backbone = TransformerBackbone(vocab_size, cfg)
        self.value_head = nn.Linear(cfg.d_model, 1)

    def forward(self, input_ids, padding_mask=None):
        hidden = self.backbone(input_ids, padding_mask)
        b, t, _ = hidden.shape
        if padding_mask is None:
            last = torch.full((b,), t - 1, dtype=torch.long, device=hidden.device)
        else:
            last = last_valid_index(padding_mask)
        pooled = hidden[torch.arange(b, device=hidden.device), last]
        return self.value_head(pooled).squeeze(-1)
