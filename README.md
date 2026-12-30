# RLHF 从零实现

一个用 PyTorch 从零实现的 RLHF（Reinforcement Learning from Human Feedback）训练项目。
不依赖 `transformers` / `trl`，代码短小清晰，可在 CPU 上直接跑通完整流程
（**预训练 → 精调 SFT → RLHF（RM + PPO）**）。

## 训练流程

完整流程包含三个大过程：

1. **预训练（Pretraining）**：在无标签通用文本上做自监督下一 token 预测，
   得到具备基础语言能力的基座模型。
2. **精调（SFT，监督微调）**：在示范数据（指令-回答对）上微调预训练模型，得到初始策略。
3. **RLHF**，又分两步：
   - **RM（奖励模型）**：在人类偏好对 `(chosen, rejected)` 上训练打分模型，
     用 Bradley-Terry 损失让 `r(chosen) > r(rejected)`；
   - **PPO（强化学习）**：用奖励模型指导策略生成更受偏好的回答，
     同时用 KL 散度惩罚约束策略不要偏离 SFT 参考模型太远。

本项目完整实现了以上流程，并内置一个可在 CPU 上秒级收敛的**玩具任务**：

| 部分 | 内容 |
| --- | --- |
| 预训练语料 | `the cat is here` 等通用描述句（无问答格式、无偏好） |
| prompt | `Q: cat\nA: ` |
| 好回答 chosen | `i like cat` |
| 坏回答 rejected | `i hate cat` |

预训练阶段先学到基础字符/词搭配；
SFT 阶段用好坏回答各半训练，得到"好坏各半"的初始策略；
RM 阶段从偏好对中学到 `like > hate`；
PPO 阶段用 RM 的奖励把策略拉向 `like`。

## 目录结构

```
.
├── train.py                      # 入口：预训练 -> SFT -> RM -> PPO
├── requirements.txt
├── pyproject.toml
├── src/
│   ├── config/                   # 配置
│   │   └── settings.py           # 全部超参数
│   ├── data/                     # 数据层
│   │   ├── tokenizer.py          # 字符级分词器
│   │   └── dataset.py            # 内置玩具偏好数据集
│   ├── models/                   # 模型层
│   │   ├── backbone.py           # Transformer 主干（注意力/Block）
│   │   ├── language_model.py     # TransformerLM（预训练/SFT/参考模型）
│   │   ├── reward_model.py       # RewardModel
│   │   └── actor_critic.py       # ActorCriticLM（PPO 策略+价值）
│   ├── trainers/                 # 训练层
│   │   ├── pretrain.py           # 阶段 1：预训练
│   │   ├── sft.py                # 阶段 2：监督微调（从预训练初始化）
│   │   ├── rm.py                 # 阶段 3：奖励模型
│   │   └── ppo.py                # 阶段 4：PPO（rollout/GAE/裁剪目标）
│   └── utils/                    # 工具
│       └── common.py             # 种子/设备/padding/checkpoint
└── checkpoints/                  # 训练产物（git 忽略）
```

## 快速开始

```bash
pip install -r requirements.txt
python train.py                 # 跑完整流程
```

也可以分阶段运行：

```bash
python train.py --stage pretrain
python train.py --stage sft
python train.py --stage rm
python train.py --stage ppo
```

CPU 上几十秒即可跑完，训练日志大致如下（数值会随随机种子略有波动）：

```
[PRE] epoch 200/200  loss=0.1349
[SFT] 从预训练模型初始化: checkpoints/pretrain.pt
[SFT] epoch 300/300  loss=0.1329
[RM ] epoch 300/300  loss=0.0000  acc=1.00
[PPO] 训练前示例: prompt='Q: cat\nA: ' -> 'i hate cat'  RM_reward=-5.495
[PPO] step   1/150  rm_reward=-1.438  kl=0.0000  loss=3.9882
...
[PPO] step 150/150  rm_reward=5.274  kl=0.3093  loss=3.3216
[PPO] 训练后示例: prompt='Q: cat\nA: ' -> 'i like cat'  RM_reward=5.296
```

可以看到 PPO 的平均 RM 奖励随训练上升，生成内容从 `i hate cat` 变为 `i like cat`。

## 关键实现点

### 奖励模型 (`src/models/reward_model.py: RewardModel`)
- 复用 Transformer 主干，用最后一个有效 token 的隐状态接线性头输出标量。
- 损失：`-log sigmoid(r_chosen - r_rejected)`。

### PPO (`src/trainers/ppo.py`)
- **Rollout**：对 prompt 左填充后逐 token 采样，记录旧 logprob 与 value，
  遇到 EOS 后剩余位置补 padding。
- **奖励构造**：
  - 终端奖励：RM 对完整序列的分数加到最后一步；
  - 逐 token 惩罚：`-kl_coef * (logp_policy - logp_ref)`。
- **GAE**：`gamma=1.0, lam=0.95`，每个样本按其有效回答长度倒序计算。
- **裁剪目标**：`min(ratio * A, clip(ratio, 1-ε, 1+ε) * A)`，外加 value loss 与熵正则。
- **参考模型**：SFT 模型的冻结副本，用于 KL 约束防止 reward hacking。

### 模型共享权重
`lm_head` 与 `tok_emb` 共享参数（weight tying），减少参数量。

## 数学推导

详细数学原理见 [`doc/RLHF_math_derivation.md`](doc/RLHF_math_derivation.md)，包含：

- 预训练 / SFT：最大似然与交叉熵梯度
- 奖励模型：Bradley-Terry 偏好模型
- RLHF 目标：KL 正则目标与闭式最优策略
- PPO：策略梯度、GAE、重要性采样与裁剪目标
- DPO：直接从偏好数据优化策略
- 公式与代码对应关系

## 改成真实大模型任务

玩具任务是为了在 CPU 上验证算法正确性。迁移到真实任务时，只需替换三处：

1. **数据**：预训练换成大规模无标签语料，SFT/RM 换成真实指令数据 + 人类偏好对；
2. **模型/分词器**：用 HuggingFace `AutoModelForCausalLM` + `AutoTokenizer` 替换
   `TransformerLM` / `CharTokenizer`（`ActorCriticLM` 可拆成 policy + value 两个模型）；
3. **生成**：`rollout` 换成模型的 `generate`，其余奖励构造、GAE、PPO 损失逻辑保持不变。

如果你想直接在生产环境用现成库，可以参考 HuggingFace TRL 的
`SFTTrainer` / `RewardTrainer` / `PPOTrainer`，其核心流程与本仓库一致。
