"""PPO 使用的 Actor-Critic 模型：语言模型头 + 价值头。"""

import torch.nn as nn

from .backbone import TransformerBackbone


class ActorCriticLM(nn.Module):
    def __init__(self, vocab_size, cfg):
        super().__init__()
        self.cfg = cfg
        self.backbone = TransformerBackbone(vocab_size, cfg)
        self.lm_head = nn.Linear(cfg.d_model, vocab_size, bias=False)
        self.lm_head.weight = self.backbone.tok_emb.weight
        self.value_head = nn.Linear(cfg.d_model, 1)
        # 价值头初始化为 0，让初始 advantage 主要来自真实回报，训练更稳
        nn.init.zeros_(self.value_head.weight)
        nn.init.zeros_(self.value_head.bias)

    def forward(self, input_ids, padding_mask=None):
        hidden = self.backbone(input_ids, padding_mask)
        logits = self.lm_head(hidden)
        values = self.value_head(hidden).squeeze(-1)  # (B, T)
        return logits, values, hidden

    @classmethod
    def from_sft(cls, sft_lm, vocab_size, cfg):
        model = cls(vocab_size, cfg)
        model.backbone.load_state_dict(sft_lm.backbone.state_dict())
        model.lm_head.load_state_dict(sft_lm.lm_head.state_dict())
        return model
