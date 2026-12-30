"""训练配置。所有超参数集中在这里，方便调整。"""

from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    """小 Transformer 语言模型结构。"""
    d_model: int = 32      # 隐藏维度
    n_layer: int = 2       # Transformer 层数
    n_head: int = 2        # 注意力头数
    d_ff: int = 64         # 前馈网络维度
    dropout: float = 0.0   # 玩具任务关掉 dropout，保证可复现
    max_len: int = 128     # 最大序列长度


@dataclass
class PretrainConfig:
    """阶段 1：预训练（通用文本上的自监督下一 token 预测）。"""
    batch_size: int = 16
    epochs: int = 200
    lr: float = 3e-3
    grad_clip: float = 1.0
    seed: int = 42


@dataclass
class SFTConfig:
    """阶段 2：监督微调（精调）。"""
    batch_size: int = 16
    epochs: int = 300
    lr: float = 3e-3
    grad_clip: float = 1.0
    seed: int = 42


@dataclass
class RMConfig:
    """阶段 3：奖励模型（RLHF 第一部分）。"""
    batch_size: int = 16
    epochs: int = 300
    lr: float = 3e-3
    grad_clip: float = 1.0
    seed: int = 42


@dataclass
class PPOConfig:
    """阶段 4：PPO 强化学习（RLHF 第二部分）。"""
    batch_size: int = 8
    steps: int = 150
    ppo_epochs: int = 4
    lr: float = 2e-4
    clip_ratio: float = 0.2
    gamma: float = 1.0
    lam: float = 0.95
    kl_coef: float = 1.0
    max_new_tokens: int = 20
    temperature: float = 1.0
    value_coef: float = 0.5
    entropy_coef: float = 0.0
    grad_clip: float = 1.0
    seed: int = 42


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    pretrain: PretrainConfig = field(default_factory=PretrainConfig)
    sft: SFTConfig = field(default_factory=SFTConfig)
    rm: RMConfig = field(default_factory=RMConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    save_dir: str = "checkpoints"
    device: str = "auto"
