"""RLHF 全流程入口：预训练 -> SFT(精调) -> Reward Model -> PPO。

用法:
    python train.py                  # 跑完整流程
    python train.py --stage pretrain # 只跑某一阶段
    python train.py --stage sft
    python train.py --stage rm
    python train.py --stage ppo
"""

import argparse
import os
import sys

# 让 src 目录下的各包可被导入
SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from config import Config
from data import ToyDataset
from trainers import train_pretrain, train_sft, train_rm, train_ppo


def main():
    parser = argparse.ArgumentParser(description="从零实现的 RLHF 训练流程")
    parser.add_argument(
        "--stage",
        choices=["pretrain", "sft", "rm", "ppo", "all"],
        default="all",
        help="要运行的阶段（默认 all）",
    )
    args = parser.parse_args()

    cfg = Config()
    dataset = ToyDataset()

    if args.stage in ("pretrain", "all"):
        print("=" * 60)
        print("阶段 1/4: 预训练 (Pretraining)")
        print("=" * 60)
        train_pretrain(cfg, dataset)

    if args.stage in ("sft", "all"):
        print("=" * 60)
        print("阶段 2/4: 监督微调 (SFT / 精调)")
        print("=" * 60)
        train_sft(cfg, dataset)

    if args.stage in ("rm", "all"):
        print("=" * 60)
        print("阶段 3/4: 奖励模型 (Reward Model) —— RLHF")
        print("=" * 60)
        train_rm(cfg, dataset)

    if args.stage in ("ppo", "all"):
        print("=" * 60)
        print("阶段 4/4: PPO 强化学习 —— RLHF")
        print("=" * 60)
        train_ppo(cfg, dataset)


if __name__ == "__main__":
    main()
