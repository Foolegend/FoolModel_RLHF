"""普通因果语言模型（SFT 阶段 / PPO 参考模型）。"""

import torch.nn as nn

from .backbone import TransformerBackbone


class TransformerLM(nn.Module):
    def __init__(self, vocab_size, cfg):
        super().__init__()
        self.cfg = cfg
        self.backbone = TransformerBackbone(vocab_size, cfg)
        self.lm_head = nn.Linear(cfg.d_model, vocab_size, bias=False)
        # 权重共享：输入 embedding 与输出投影共用参数
        self.lm_head.weight = self.backbone.tok_emb.weight

    def forward(self, input_ids, padding_mask=None):
        hidden = self.backbone(input_ids, padding_mask)
        logits = self.lm_head(hidden)
        return logits, hidden
