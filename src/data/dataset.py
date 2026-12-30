"""内置玩具数据集：一个"学会说好话"的偏好学习任务。

任务设计：
  prompt:  "Q: {topic}\\nA: "
  好回答:  "i like {topic}"
  坏回答:  "i hate {topic}"

阶段 1 (SFT) 同时用好坏两种回答训练，得到一个"好坏各半"的初始策略；
阶段 2 (RM) 从偏好对中学到 like 比 hate 更受偏好；
阶段 3 (PPO) 用 RM 的奖励信号把策略往 like 方向拉。

这样就能在 CPU 上清晰地观察到 "RLHF 如何让模型对齐人类偏好"。
"""

from .tokenizer import CharTokenizer

TOPICS = ["cat", "dog", "sun", "moon", "red", "blue", "fast", "slow"]


def make_prompt(topic):
    return f"Q: {topic}\nA: "


def good_answer(topic):
    return f"i like {topic}"


def bad_answer(topic):
    return f"i hate {topic}"


class ToyDataset:
    def __init__(self):
        self.topics = list(TOPICS)
        prompts = [make_prompt(t) for t in self.topics]
        goods = [good_answer(t) for t in self.topics]
        bads = [bad_answer(t) for t in self.topics]

        # 监督微调语料：好坏回答各占一半
        self.sft_texts = []
        for p, g, b in zip(prompts, goods, bads):
            self.sft_texts.append(p + g)
            self.sft_texts.append(p + b)

        all_texts = self.sft_texts + prompts + goods + bads
        self.tokenizer = CharTokenizer.from_texts(all_texts)

        self.prompt_strs = prompts
        self.good_strs = goods
        self.bad_strs = bads

        # 编码后的数据
        self.prompt_ids = [self.tokenizer.encode(p) for p in prompts]
        self.sft_examples = [
            self.tokenizer.encode(t, add_eos=True) for t in self.sft_texts
        ]
        # 偏好对：(chosen, rejected)
        self.pairs = [
            (
                self.tokenizer.encode(p + g, add_eos=True),
                self.tokenizer.encode(p + b, add_eos=True),
            )
            for p, g, b in zip(prompts, goods, bads)
        ]
