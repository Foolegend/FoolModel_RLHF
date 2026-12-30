"""阶段 3：PPO (Proximal Policy Optimization) 强化学习。

流程（每个 step）：
  1. Rollout：策略模型基于 prompt 自回归采样回答，记录旧 logprob 与 value；
  2. 奖励：RM 给完整序列打分（只在回答最后一个 token 给终端奖励），
     同时每个回答 token 施加 KL 惩罚 -β*(logp_policy - logp_ref)；
  3. 用 GAE 计算 advantage / return；
  4. PPO 裁剪目标更新策略与价值头，使回答更符合奖励模型的偏好。

参考模型 (Reference) 是冻结的 SFT 模型，用来做 KL 约束，防止策略为了刷高奖励而跑偏。
"""

import os

import torch
import torch.nn.functional as F

from models import TransformerLM, ActorCriticLM
from .rm import load_rm, score_sequences
from utils import set_seed, get_device, save_checkpoint, load_checkpoint


@torch.no_grad()
def rollout(policy, prompt_ids_list, tokenizer, cfg, device):
    """左填充 prompt，逐 token 采样回答，采样到 EOS 则补 padding。"""
    b = len(prompt_ids_list)
    tp = max(len(p) for p in prompt_ids_list)
    pad_id, eos_id = tokenizer.pad_id, tokenizer.eos_id

    prompt_ids = torch.full((b, tp), pad_id, dtype=torch.long, device=device)
    prompt_mask = torch.zeros((b, tp), dtype=torch.float, device=device)
    for i, p in enumerate(prompt_ids_list):
        if len(p) > 0:
            prompt_ids[i, tp - len(p):] = torch.tensor(p, dtype=torch.long, device=device)
            prompt_mask[i, tp - len(p):] = 1.0

    L = cfg.max_new_tokens
    resp_ids = torch.full((b, L), pad_id, dtype=torch.long, device=device)
    resp_mask = torch.zeros((b, L), dtype=torch.float, device=device)
    old_logprobs = torch.zeros((b, L), device=device)
    old_values = torch.zeros((b, L), device=device)
    finished = torch.zeros(b, dtype=torch.bool, device=device)

    seq = prompt_ids.clone()
    mask = prompt_mask.clone()
    temp = max(cfg.temperature, 1e-6)

    for t in range(L):
        logits, values, _ = policy(seq, mask)
        last_logits = logits[:, -1, :] / temp
        last_values = values[:, -1]

        log_probs_all = F.log_softmax(last_logits, dim=-1)
        probs = log_probs_all.exp()
        sampled = torch.multinomial(probs, 1).squeeze(1)
        logp = log_probs_all.gather(1, sampled.unsqueeze(1)).squeeze(1)

        active = ~finished
        old_logprobs[:, t] = logp
        old_values[:, t] = last_values
        resp_mask[:, t] = active.float()

        tok = torch.where(active, sampled, torch.full_like(sampled, pad_id))
        resp_ids[:, t] = tok
        finished = finished | (active & (sampled == eos_id))

        seq = torch.cat([seq, tok.unsqueeze(1)], dim=1)
        mask = torch.cat([mask, active.float().unsqueeze(1)], dim=1)

    return {
        "seq": seq,
        "mask": mask,
        "resp_ids": resp_ids,
        "resp_mask": resp_mask,
        "old_logprobs": old_logprobs,
        "old_values": old_values,
        "tp": tp,
        "L": L,
    }


def build_rm_sequences(prompt_ids_list, resp_ids, resp_mask, eos_id):
    """构造奖励模型输入：prompt + 有效回答 token（必要时补 EOS）。"""
    seqs = []
    for i in range(len(prompt_ids_list)):
        toks = list(prompt_ids_list[i])
        valid = resp_ids[i][resp_mask[i].bool()].tolist()
        if len(valid) == 0 or valid[-1] != eos_id:
            valid = valid + [eos_id]
        seqs.append(toks + valid)
    return seqs


@torch.no_grad()
def compute_rewards_and_advantages(roll, ref_model, rm, prompt_ids_list,
                                   tokenizer, cfg, device):
    seq, mask = roll["seq"], roll["mask"]
    resp_ids, resp_mask = roll["resp_ids"], roll["resp_mask"]
    old_logprobs, old_values = roll["old_logprobs"], roll["old_values"]
    tp, L = roll["tp"], roll["L"]
    b = seq.size(0)

    # 1) 奖励模型给完整序列打分
    rm_seqs = build_rm_sequences(prompt_ids_list, resp_ids, resp_mask, tokenizer.eos_id)
    rm_reward = score_sequences(rm, rm_seqs, tokenizer.pad_id, device)  # (B,)

    # 2) 参考模型 logprob，计算每个回答 token 的 KL 惩罚
    ref_logits, _ = ref_model(seq, mask)
    ref_pred = ref_logits[:, tp - 1: tp + L - 1, :]
    ref_logprobs = F.log_softmax(ref_pred, dim=-1).gather(
        -1, resp_ids.unsqueeze(-1)
    ).squeeze(-1)
    kl = old_logprobs - ref_logprobs
    rewards = -cfg.kl_coef * kl * resp_mask

    # 3) 把终端 RM 奖励加到每条轨迹最后一个有效 token 上
    advantages = torch.zeros_like(rewards)
    returns = torch.zeros_like(rewards)
    for i in range(b):
        cnt = int(resp_mask[i].sum().item())
        if cnt == 0:
            continue
        rewards[i, cnt - 1] += rm_reward[i]
        adv = 0.0
        next_adv = 0.0
        next_val = 0.0
        # 倒序做 GAE
        for t in reversed(range(cnt)):
            delta = rewards[i, t].item() + cfg.gamma * next_val - old_values[i, t].item()
            adv = delta + cfg.gamma * cfg.lam * next_adv
            advantages[i, t] = adv
            returns[i, t] = adv + old_values[i, t].item()
            next_adv = adv
            next_val = old_values[i, t].item()

    mean_kl = (kl * resp_mask).sum() / resp_mask.sum().clamp(min=1.0)
    return rm_reward, mean_kl, advantages, returns


@torch.no_grad()
def greedy_decode(policy, prompt_ids, tokenizer, max_new_tokens, device):
    """贪心解码，用于训练前后展示效果。返回 (text, ids)。"""
    seq = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    mask = torch.ones_like(seq, dtype=torch.float)
    out = []
    for _ in range(max_new_tokens):
        logits, _, _ = policy(seq, mask)
        nxt = int(logits[0, -1].argmax().item())
        if nxt == tokenizer.eos_id:
            break
        out.append(nxt)
        seq = torch.cat([seq, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
        mask = torch.cat([mask, torch.ones((1, 1), dtype=torch.float, device=device)], dim=1)
    return tokenizer.decode(out), out


def train_ppo(cfg, dataset, verbose=True):
    set_seed(cfg.ppo.seed)
    device = get_device(cfg.device)
    tok = dataset.tokenizer

    # 加载 SFT 模型（参考模型 = 冻结的 SFT 模型）
    sft_path = os.path.join(cfg.save_dir, "sft.pt")
    if not os.path.exists(sft_path):
        raise FileNotFoundError(f"找不到 {sft_path}，请先运行 SFT 阶段。")
    sft_state = load_checkpoint(sft_path, map_location=device)
    sft_lm = TransformerLM(tok.vocab_size, cfg.model).to(device)
    sft_lm.load_state_dict(sft_state["model"])
    sft_lm.eval()

    policy = ActorCriticLM.from_sft(sft_lm, tok.vocab_size, cfg.model).to(device)
    policy.eval()

    ref = TransformerLM(tok.vocab_size, cfg.model).to(device)
    ref.load_state_dict(sft_lm.state_dict())
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    rm = load_rm(cfg, tok.vocab_size, device)

    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.ppo.lr)
    prompts = dataset.prompt_ids
    n_prompts = len(prompts)
    log_every = max(1, cfg.ppo.steps // 10)

    # 训练前：贪心生成并打分
    prompt0 = prompts[0]
    text_before, ids_before = greedy_decode(policy, prompt0, tok, cfg.ppo.max_new_tokens, device)
    rm_seq_before = prompt0 + ids_before + [tok.eos_id]
    score_before = score_sequences(rm, [rm_seq_before], tok.pad_id, device).item()
    if verbose:
        print(f"[PPO] 训练前示例: prompt={dataset.prompt_strs[0]!r} -> {text_before!r}  RM_reward={score_before:.3f}")

    for step in range(cfg.ppo.steps):
        batch_size = min(cfg.ppo.batch_size, n_prompts)
        idx = torch.randperm(n_prompts)[:batch_size].tolist()
        batch_prompts = [prompts[i] for i in idx]

        roll = rollout(policy, batch_prompts, tok, cfg.ppo, device)
        rm_reward, mean_kl, advantages, returns = compute_rewards_and_advantages(
            roll, ref, rm, batch_prompts, tok, cfg.ppo, device
        )

        resp_mask = roll["resp_mask"]
        valid = resp_mask.bool()
        # 对 advantage 做标准化，训练更稳定
        if valid.any():
            adv_mean = advantages[valid].mean()
            adv_std = advantages[valid].std(unbiased=False) + 1e-8
            advantages = ((advantages - adv_mean) / adv_std) * resp_mask

        seq, mask = roll["seq"], roll["mask"]
        tp, L = roll["tp"], roll["L"]
        resp_ids = roll["resp_ids"]
        old_logprobs = roll["old_logprobs"]
        temp = max(cfg.ppo.temperature, 1e-6)
        mask_sum = resp_mask.sum().clamp(min=1.0)

        total_loss = 0.0
        for _ in range(cfg.ppo.ppo_epochs):
            logits, values, _ = policy(seq, mask)
            pred = logits[:, tp - 1: tp + L - 1, :] / temp
            log_prob_all = F.log_softmax(pred, dim=-1)
            new_logprobs = log_prob_all.gather(
                -1, resp_ids.unsqueeze(-1)
            ).squeeze(-1)
            new_values = values[:, tp - 1: tp + L - 1]

            ratio = torch.exp(new_logprobs - old_logprobs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - cfg.ppo.clip_ratio, 1 + cfg.ppo.clip_ratio) * advantages
            policy_loss = -(torch.min(surr1, surr2) * resp_mask).sum() / mask_sum

            value_loss = 0.5 * (((new_values - returns) ** 2) * resp_mask).sum() / mask_sum

            probs = log_prob_all.exp()
            entropy = -(probs * log_prob_all).sum(dim=-1)
            entropy_mean = (entropy * resp_mask).sum() / mask_sum

            loss = policy_loss + cfg.ppo.value_coef * value_loss - cfg.ppo.entropy_coef * entropy_mean

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.ppo.grad_clip)
            optimizer.step()
            total_loss += loss.item()

        if verbose and ((step + 1) % log_every == 0 or step == 0):
            print(
                f"[PPO] step {step + 1:>3}/{cfg.ppo.steps}  "
                f"rm_reward={rm_reward.mean().item():.3f}  "
                f"kl={mean_kl.item():.4f}  loss={total_loss / cfg.ppo.ppo_epochs:.4f}"
            )

    # 训练后：贪心生成并打分
    text_after, ids_after = greedy_decode(policy, prompt0, tok, cfg.ppo.max_new_tokens, device)
    rm_seq_after = prompt0 + ids_after + [tok.eos_id]
    score_after = score_sequences(rm, [rm_seq_after], tok.pad_id, device).item()
    if verbose:
        print(f"[PPO] 训练后示例: prompt={dataset.prompt_strs[0]!r} -> {text_after!r}  RM_reward={score_after:.3f}")

    save_path = os.path.join(cfg.save_dir, "ppo.pt")
    save_checkpoint(save_path, {
        "model": policy.state_dict(),
        "vocab_size": tok.vocab_size,
        "model_cfg": cfg.model.__dict__,
    })
    if verbose:
        print(f"[PPO] 已保存到 {save_path}")
    return policy
