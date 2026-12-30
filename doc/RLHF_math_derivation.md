# RLHF 数学推导

本文档系统推导本项目实现的 RLHF（Reinforcement Learning from Human Feedback）数学原理，
所有公式尽量对应到 `src/` 下的具体实现。

## 目录

- [0. 符号约定](#0-符号约定)
- [1. 整体流程](#1-整体流程)
- [2. 监督微调（SFT）](#2-监督微调sft)
- [3. 奖励模型（RM）](#3-奖励模型rm)
- [4. RLHF 优化目标与最优策略](#4-rlhf-优化目标与最优策略)
- [5. PPO：策略梯度、GAE 与裁剪目标](#5-ppo策略梯度gae-与裁剪目标)
- [6. DPO 推导](#6-dpo-推导)
- [7. 公式与代码对应关系](#7-公式与代码对应关系)

---

## 0. 符号约定

| 符号 | 含义 |
| --- | --- |
| $x$ | prompt（提示词） |
| $y$ | response（回答），token 序列 $y=(y_1,\dots,y_T)$ |
| $y_{<t}$ | $y$ 的前 $t-1$ 个 token |
| $\theta$ | 策略（语言模型）的可训练参数，$\pi_\theta$ 即由 $\theta$ 参数化的策略 |
| $\pi_\theta(y\mid x)$ | 策略（语言模型）生成 $y$ 的概率 |
| $\pi_{\text{ref}}$ | 参考模型（冻结的 SFT 模型） |
| $r(x,y)$ | 奖励函数 / 奖励模型输出的标量 |
| $\beta$ | KL 正则系数（越大越贴近参考模型） |
| $\gamma,\lambda$ | 折扣因子、GAE 平滑参数 |
| $\varepsilon$ | PPO 裁剪范围 |
| $\mathbb{E}$ | 期望；$\mathrm{KL}(\cdot\|\cdot)$ 为 KL 散度 |
| $\sigma(z)$ | sigmoid 函数 $\frac{1}{1+e^{-z}}$ |

---

## 1. 整体流程

```
阶段 1  SFT :  π_ref = argmax_θ E[log π_θ(y|x)]             -> src/trainers/sft.py
阶段 2  RM  :  r_φ   = argmax_φ E[log σ(r(x,y_w)-r(x,y_l))]  -> src/trainers/rm.py
阶段 3  PPO :  max_θ E[r(x,y)] - β·KL(π_θ || π_ref)          -> src/trainers/ppo.py
```

---

## 2. 监督微调（SFT）

### 2.1 问题设定

给定示范数据集

$$\mathcal{D}_{\text{SFT}} = \{(x^{(i)}, y^{(i)})\}_{i=1}^{N}$$

其中 $x$ 是 prompt，$y=(y_1,\dots,y_T)$ 是回答。语言模型用自回归分解表示：

$$\pi_\theta(y\mid x) = \prod_{t=1}^{T} \pi_\theta(y_t \mid x, y_{<t}).$$

### 2.2 最大似然估计

SFT 即对 $\mathcal{D}_{\text{SFT}}$ 做最大似然（等价于最小化负对数似然 / 交叉熵）：

$$\theta^* = \arg\max_\theta \frac{1}{N}\sum_{i=1}^{N}\log \pi_\theta(y^{(i)}\mid x^{(i)})$$

$$\mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{N}\sum_{i=1}^{N}\sum_{t=1}^{T_i}\log \pi_\theta\big(y_t^{(i)} \mid x^{(i)}, y_{<t}^{(i)}\big).$$

### 2.3 单 token 交叉熵与梯度

设模型在位置 $t$ 的输出 logits 为 $z_t\in\mathbb{R}^{V}$，softmax 给出

$$\pi_\theta(y_t=v\mid \cdot) = \frac{e^{z_{t,v}}}{\sum_{u=1}^{V} e^{z_{t,u}}}.$$

该 token 的损失为

$$-\log \pi_\theta(y_t\mid\cdot) = -z_{t,y_t} + \log\sum_{u=1}^{V} e^{z_{t,u}}.$$

对 logits 求导：

$$\frac{\partial}{\partial z_{t,v}}\big(-\log \pi_\theta(y_t\mid\cdot)\big)
= \frac{e^{z_{t,v}}}{\sum_u e^{z_{t,u}}} - \mathbb{1}[v=y_t]
= \pi_\theta(y_t=v\mid\cdot) - \mathbb{1}[v=y_t].$$

即 **softmax 概率减去 one-hot 目标**。

### 2.4 实现对应

`src/trainers/sft.py` 中的训练逻辑与之完全对应：

- 在序列末尾追加 EOS，使模型学会在回答结束后停止；
- **因果错位**：位置 $t$ 的 logits 预测 $t+1$ 的 token，代码为
  `shift_logits = logits[:, :-1, :]` 与 `shift_labels = labels[:, 1:]`；
- padding 位置的标签设为 `-100`，由 `ignore_index=-100` 跳过；
- 损失：`F.cross_entropy(shift_logits.view(-1, V), shift_labels.view(-1), ignore_index=-100)`。

> 说明：本仓库的玩具实现会对 prompt + response 的所有非 padding token 计算损失（不额外屏蔽 prompt），
> 真实 SFT 常只对 response 部分计算 loss，只需把 prompt 位置的标签同样设为 `-100` 即可。

### 2.5 为什么 SFT 模型是 RLHF 的起点

RLHF 需要两个锚点：

1. **策略初始化**：$\pi_\theta$ 从 $\pi_{\text{SFT}}$ 初始化，避免从随机模型开始探索；
2. **参考模型**：$\pi_{\text{ref}} = \pi_{\text{SFT}}$ 且冻结，在阶段 3 的 KL 惩罚中约束策略不要偏离太远。

---

## 3. 奖励模型（RM）

### 3.1 目标

人类反馈通常以**偏好对**形式给出：

$$\mathcal{D}_{\text{pref}} = \{(x^{(i)}, y_w^{(i)}, y_l^{(i)})\}_{i=1}^{M}$$

其中 $y_w \succ y_l$ 表示在 prompt $x$ 下，回答 $y_w$（winner/chosen）优于 $y_l$（loser/rejected）。
目标是学一个标量奖励函数 $r_\phi(x,y)$，使偏好概率与数据一致。

### 3.2 Bradley-Terry 偏好模型

把奖励看作回答的"效用分数"，用两项 logit 模型建模偏好概率：

$$P(y_w \succ y_l \mid x) = \frac{e^{r_\phi(x,y_w)}}{e^{r_\phi(x,y_w)} + e^{r_\phi(x,y_l)}} = \sigma\big(r_\phi(x,y_w) - r_\phi(x,y_l)\big).$$

> 直观解释：若两个回答的效用差为 $\Delta = r_w - r_l$，则 $P(w>l)=\sigma(\Delta)$，
> 只需两者的**差**即可确定偏好。

### 3.3 最大似然与损失

对偏好数据最大化对数似然：

$$\phi^* = \arg\max_\phi \sum_{(x,y_w,y_l)\in\mathcal{D}_{\text{pref}}} \log \sigma\big(r_\phi(x,y_w)-r_\phi(x,y_l)\big)$$

即最小化（Bradley-Terry）损失：

$$\mathcal{L}_{\text{RM}}(\phi) = -\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}_{\text{pref}}}\Big[\log \sigma\big(r_\phi(x,y_w)-r_\phi(x,y_l)\big)\Big].$$

### 3.4 梯度推导

记 $\Delta = r_w - r_l$，$\sigma=\sigma(\Delta)$。利用 $\frac{d}{d\Delta}\log\sigma(\Delta) = 1-\sigma(\Delta)$：

$$\frac{\partial \mathcal{L}}{\partial r_w} = -(1-\sigma(\Delta)) = -\sigma(-\Delta),$$

$$\frac{\partial \mathcal{L}}{\partial r_l} = +(1-\sigma(\Delta)) = \sigma(-\Delta).$$

含义：当 $r_w \le r_l$（模型把偏好分反了）时，梯度会把 $r_w$ 往上推、把 $r_l$ 往下压；
当 $\Delta \to +\infty$（已经分得很开）时梯度趋于 0。与 logistic 分类损失一致。

### 3.5 平移不变性

若 $r_\phi \mapsto r_\phi + c$（常数 $c$ 与 $y$ 无关），则 $\Delta$ 不变，损失完全不变。
因此奖励模型只能确定**到相差一个加性常数**；在 RLHF 中奖励的绝对零点不影响最优策略
（最优策略只依赖 $r$ 的差）。

### 3.6 实现对应

`src/trainers/rm.py`：

- 损失：`loss = -F.logsigmoid(r_chosen - r_rejected).mean()`，即上面的 $\mathcal{L}_{\text{RM}}$；
- 模型结构（`src/models/reward_model.py: RewardModel`）：
  用 Transformer 主干编码完整序列 `prompt + response + EOS`，
  取**最后一个有效 token** 的隐状态 $h_{\text{last}}$，再经线性头
  $$r_\phi(x,y) = w^\top h_{\text{last}} + b$$
  输出标量；
- 数据集：`src/data/dataset.py` 中的 `self.pairs`，每项为 `(chosen_ids, rejected_ids)`。

### 3.7 为什么需要 KL 约束（reward hacking）

奖励模型只在有限偏好数据上训练，对**分布外**（off-distribution）序列的评分不可靠。
若无约束地优化 $r_\phi$，策略会找到得分虚高但"胡言乱语"的序列（reward hacking），
这正是阶段 3 使用 KL 惩罚把策略约束在参考模型附近的原因。

---

## 4. RLHF 优化目标与最优策略

### 4.1 KL 正则化的 RL 目标

给定参考策略 $\pi_{\text{ref}}$（SFT 模型）、奖励函数 $r(x,y)$、系数 $\beta>0$，RLHF 要解

$$\max_{\pi}\;\; \mathcal{J}(\pi)
= \mathbb{E}_{x\sim\mathcal{D}}\Big[\mathbb{E}_{y\sim\pi(\cdot\mid x)}\big[r(x,y)\big]
- \beta\,\mathrm{KL}\big(\pi(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x)\big)\Big],$$

其中

$$\mathrm{KL}\big(\pi(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x)\big)
= \sum_{y}\pi(y\mid x)\log\frac{\pi(y\mid x)}{\pi_{\text{ref}}(y\mid x)}.$$

两项含义：

- 最大化奖励（对齐人类偏好）；
- KL 项把策略约束在参考模型附近，防止为了刷高奖励而跑偏（reward hacking）。

### 4.2 闭式最优策略推导

对每个 $x$ 单独最大化 $J_x(\pi)$（$\mathcal{D}$ 上的期望不影响逐点最优性）。展开 KL：

$$J_x(\pi) = \sum_y \pi(y\mid x)\Big[r(x,y) - \beta\log\frac{\pi(y\mid x)}{\pi_{\text{ref}}(y\mid x)}\Big].$$

提出 $\beta$ 并整理括号：

$$
\begin{aligned}
\frac{J_x(\pi)}{\beta}
&= \sum_y \pi(y\mid x)\Big[\frac{r(x,y)}{\beta} - \log\pi(y\mid x) + \log\pi_{\text{ref}}(y\mid x)\Big] \\
&= \sum_y \pi(y\mid x)\Big[\log\big(\pi_{\text{ref}}(y\mid x)\,e^{r(x,y)/\beta}\big) - \log\pi(y\mid x)\Big].
\end{aligned}
$$

定义配分函数与一个新分布：

$$Z(x) = \sum_y \pi_{\text{ref}}(y\mid x)\,e^{r(x,y)/\beta} > 0, \qquad
q^*(y\mid x) = \frac{1}{Z(x)}\,\pi_{\text{ref}}(y\mid x)\,e^{r(x,y)/\beta}.$$

于是 $\log\big(\pi_{\text{ref}}e^{r/\beta}\big) = \log q^* + \log Z(x)$，代入：

$$
\begin{aligned}
\frac{J_x(\pi)}{\beta}
&= \sum_y \pi(y\mid x)\Big[\log q^*(y\mid x) + \log Z(x) - \log\pi(y\mid x)\Big] \\
&= -\sum_y \pi(y\mid x)\log\frac{\pi(y\mid x)}{q^*(y\mid x)} + \log Z(x) \\
&= -\,\mathrm{KL}\big(\pi(\cdot\mid x)\,\|\,q^*(\cdot\mid x)\big) + \log Z(x).
\end{aligned}
$$

因为 $\mathrm{KL} \ge 0$，且当且仅当 $\pi = q^*$ 时取 0，所以

$$\boxed{\;\pi^*(y\mid x) = \frac{1}{Z(x)}\,\pi_{\text{ref}}(y\mid x)\,e^{r(x,y)/\beta}\;},\qquad
\max_\pi J_x(\pi) = \beta\log Z(x).$$

**结论**：最优策略是对参考策略按 $e^{r/\beta}$ 做**指数倾斜（exponential tilting）**。
$\beta$ 越小越激进地偏向高奖励；$\beta$ 越大越贴近 $\pi_{\text{ref}}$。

### 4.3 为什么不能直接采样 $\pi^*$

$\pi^*$ 里有不可计算的配分函数

$$Z(x) = \sum_{y\in\mathcal{V}^{T}}\pi_{\text{ref}}(y\mid x)\,e^{r(x,y)/\beta},$$

需要对所有可能回答求和（指数级），无法直接归一化采样。
因此实际做法是用 PPO 等 RL 算法直接在 $\pi_\theta$ 上优化 $\mathcal{J}(\pi)$，
而不用计算 $Z(x)$。

### 4.4 逆关系：由最优策略反推奖励

对 $\pi^*$ 取对数：

$$\log\pi^*(y\mid x) = \log\pi_{\text{ref}}(y\mid x) + \frac{r(x,y)}{\beta} - \log Z(x).$$

整理得

$$\boxed{\;r(x,y) = \beta\log\frac{\pi^*(y\mid x)}{\pi_{\text{ref}}(y\mid x)} + \beta\log Z(x)\;}.$$

由于 $\beta\log Z(x)$ 与 $y$ 无关，奖励差只需 $\beta\log\frac{\pi^*}{\pi_{\text{ref}}}$。
这是把 RLHF 目标消去、直接得到 DPO 的关键。

### 4.5 KL 散度的逐 token 分解

语言模型是自回归分解 $\pi(y\mid x)=\prod_t\pi(y_t\mid x,y_{<t})$，因此

$$
\begin{aligned}
\mathrm{KL}\big(\pi(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x)\big)
&= \mathbb{E}_{y\sim\pi(\cdot\mid x)}\Big[\log\frac{\pi(y\mid x)}{\pi_{\text{ref}}(y\mid x)}\Big] \\
&= \mathbb{E}_{y\sim\pi}\Big[\sum_{t=1}^{T}\log\frac{\pi(y_t\mid x,y_{<t})}{\pi_{\text{ref}}(y_t\mid x,y_{<t})}\Big] \\
&= \mathbb{E}_{y\sim\pi}\Big[\sum_{t=1}^{T}\mathrm{KL}\big(\pi(\cdot\mid x,y_{<t})\,\|\,\pi_{\text{ref}}(\cdot\mid x,y_{<t})\big)\Big].
\end{aligned}
$$

于是 KL 惩罚可以写成**逐 token 奖励**：

$$r_t^{\text{KL}} = -\,\mathrm{KL}\big(\pi(\cdot\mid x,y_{<t})\,\|\,\pi_{\text{ref}}(\cdot\mid x,y_{<t})\big)
\;\approx\; -\,\beta\Big(\log\pi_\theta(y_t\mid\cdot) - \log\pi_{\text{ref}}(y_t\mid\cdot)\Big).$$

> 严格写法中 KL 是对整个 token 分布求期望；实现时用当前轨迹上采样的 token 做 Monte Carlo 估计。

### 4.6 实现中的奖励构造

项目在 `src/trainers/ppo.py: compute_rewards_and_advantages` 中：

1. **逐 token KL 惩罚**（对回答 token 有效）：
   $$\text{kl}_t = \log\pi_{\text{old}}(y_t\mid\cdot) - \log\pi_{\text{ref}}(y_t\mid\cdot), \qquad
   r_t = -\beta\,\text{kl}_t \cdot m_t,$$
   其中 $m_t\in\{0,1\}$ 标记有效回答 token，$\beta$ = `cfg.ppo.kl_coef`。
2. **终端奖励**：奖励模型对完整序列的分数加到该轨迹**最后一个有效 token** 上：
   $$r_{T} \leftarrow r_{T} + r_\phi(x,y).$$
3. 用 GAE 把稀疏的终端奖励与逐 token KL 惩罚合成为 advantage。

---

## 5. PPO：策略梯度、GAE 与裁剪目标

### 5.1 把文本生成看作 token 级 MDP

- 状态 $s_t = (x, y_{<t})$（prompt 加上已生成的 token）
- 动作 $a_t = y_t \in \mathcal{V}$（词表中的一个 token）
- 策略 $\pi_\theta(a_t\mid s_t) = \pi_\theta(y_t\mid x, y_{<t})$
- 奖励：由上一节给出
  $$r_t = -\beta\big(\log\pi(y_t\mid\cdot)-\log\pi_{\text{ref}}(y_t\mid\cdot)\big),\quad t<T,
  \qquad r_T \mathrel{+}= r_\phi(x,y)$$
- 轨迹 $\tau = (s_1,a_1,\dots,s_T,a_T)$，回报 $R(\tau)=\sum_t r_t$

目标：$J(\theta) = \mathbb{E}_{\tau\sim\pi_\theta}[R(\tau)]$。

### 5.2 策略梯度定理

对单步情形先证：设 $J(\theta)=\sum_a \pi_\theta(a) f(a)$，则

$$\nabla_\theta J(\theta)
= \sum_a \nabla_\theta\pi_\theta(a)\,f(a)
= \sum_a \pi_\theta(a)\,\frac{\nabla_\theta\pi_\theta(a)}{\pi_\theta(a)}\,f(a)
= \sum_a \pi_\theta(a)\,\nabla_\theta\log\pi_\theta(a)\,f(a).$$

这里用了 $\nabla_\theta\pi_\theta(a)=\pi_\theta(a)\nabla_\theta\log\pi_\theta(a)$。
推广到序列轨迹（似然比 / REINFORCE 技巧）：

$$\boxed{\;\nabla_\theta J(\theta)
= \mathbb{E}_{\tau\sim\pi_\theta}\Big[\sum_{t=1}^{T} \nabla_\theta\log\pi_\theta(a_t\mid s_t)\, A_t\Big]\;},$$

其中 $A_t$ 是与历史相关的**优势**。证明从 $\nabla\pi_\theta(\tau)=\pi_\theta(\tau)\nabla\log\pi_\theta(\tau)$ 出发，
并把与 $\theta$ 无关的未来动作边缘化掉（因果性）。

### 5.3 基线（baseline）不改变期望梯度

对任意只依赖状态的函数 $b(s_t)$（常取价值函数 $V(s_t)$），

$$\mathbb{E}_{a_t\sim\pi_\theta(\cdot\mid s_t)}\big[b(s_t)\nabla_\theta\log\pi_\theta(a_t\mid s_t)\big]
= b(s_t)\sum_{a}\pi_\theta(a\mid s_t)\frac{\nabla_\theta\pi_\theta(a\mid s_t)}{\pi_\theta(a\mid s_t)}
= b(s_t)\,\nabla_\theta\underbrace{\sum_a\pi_\theta(a\mid s_t)}_{=1}
= 0.$$

因此可以减去任意基线而不引入偏差。取 $b(s_t)=V_\phi(s_t)$ 可显著降低方差，得到优势

$$A_t = Q(s_t,a_t) - V_\phi(s_t).$$

### 5.4 GAE（Generalized Advantage Estimation）

**TD 误差**：

$$\delta_t = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t).$$

**$n$ 步优势**：

$$A_t^{(n)} = \sum_{i=0}^{n-1}\gamma^i r_{t+i} + \gamma^n V_\phi(s_{t+n}) - V_\phi(s_t).$$

可以验证 $A_t^{(n)} = \sum_{i=0}^{n-1}\gamma^i \delta_{t+i}$，
因为相邻 $V$ 项在求和时逐项抵消。

**指数加权平均**：

$$A_t^{\text{GAE}(\gamma,\lambda)} = (1-\lambda)\sum_{n=1}^{\infty}\lambda^{n-1} A_t^{(n)}, \qquad \lambda\in[0,1].$$

代入 $A_t^{(n)}=\sum_{i=0}^{n-1}\gamma^i\delta_{t+i}$ 并交换求和：

$$
\begin{aligned}
A_t^{\text{GAE}}
&= (1-\lambda)\sum_{n=1}^{\infty}\lambda^{n-1}\sum_{i=0}^{n-1}\gamma^i\delta_{t+i} \\
&= (1-\lambda)\sum_{i=0}^{\infty}\gamma^i\delta_{t+i}\sum_{n=i+1}^{\infty}\lambda^{n-1}
= (1-\lambda)\sum_{i=0}^{\infty}\gamma^i\delta_{t+i}\,\frac{\lambda^i}{1-\lambda} \\
&= \sum_{i=0}^{\infty}(\gamma\lambda)^i\,\delta_{t+i}.
\end{aligned}
$$

递推形式：

$$\boxed{\;A_t = \delta_t + \gamma\lambda\,A_{t+1}\;}
\qquad(\text{最后一步 } A_T=\delta_T\text{，即 }V(s_{T+1})=0).$$

$\lambda=0$ 退化为一步 TD（偏差大、方差小）；$\lambda=1$ 退化为蒙特卡洛回报（无偏、方差大）。
本项目取 $\gamma=1.0,\ \lambda=0.95$。

**价值目标（return）**：

$$R_t = A_t + V_{\text{old}}(s_t)$$

（因为 $A_t \approx Q - V$，所以 $A_t+V \approx Q$）。价值损失让 $V_\phi(s_t)$ 拟合 $R_t$：

$$\mathcal{L}_{V}(\phi) = \frac{1}{2}\,\mathbb{E}_t\big[(V_\phi(s_t) - R_t)^2\big].$$

代码中 `returns[i,t] = adv + old_values[i,t]`，与上式一致。

### 5.5 重要性采样与 PPO 裁剪目标

数据由旧策略 $\pi_{\text{old}}$ 采样，而梯度需要在当前策略 $\pi_\theta$ 下求期望。
定义概率比

$$\rho_t(\theta) = \frac{\pi_\theta(a_t\mid s_t)}{\pi_{\text{old}}(a_t\mid s_t)}.$$

用重要性采样把梯度写成（忽略与 $\theta$ 无关项）：

$$\nabla_\theta J \approx \mathbb{E}_{(s_t,a_t)\sim\pi_{\text{old}}}\big[\rho_t(\theta)\,A_t\,\nabla_\theta\log\pi_\theta(a_t\mid s_t)\big].$$

注意 $\nabla_\theta \rho_t(\theta) = \rho_t(\theta)\nabla_\theta\log\pi_\theta(a_t\mid s_t)$，所以这等价于最大化代理目标

$$L^{\text{CPI}}(\theta) = \mathbb{E}_{t}\big[\rho_t(\theta)\,A_t\big].$$

**裁剪（clip）**：无约束的重要性采样在 $\rho_t$ 离 1 很远时方差爆炸。PPO 用裁剪给目标一个悲观下界：

$$\boxed{\;L^{\text{CLIP}}(\theta)
= \mathbb{E}_t\Big[\min\big(\rho_t A_t,\ \mathrm{clip}(\rho_t,1-\varepsilon,1+\varepsilon)\,A_t\big)\Big]\;}$$

其中 $\varepsilon$ 如 0.2。含义：

- 当 $A_t>0$（好动作）：目标为 $A_t\cdot\min(\rho_t,1+\varepsilon)$，$\rho_t$ 超过 $1+\varepsilon$ 后梯度为 0，
  不再鼓励把该动作概率继续抬高；
- 当 $A_t<0$（坏动作）：目标为悲观版本，$\rho_t$ 低于 $1-\varepsilon$ 后梯度为 0，不再继续压低；
- 每个 PPO epoch 以上一批 $\pi_{\text{old}}$ 的 $\rho_t$ 为基准，限制单次更新幅度（信赖域效应）。

实现中最小化负目标：

$$\mathcal{L}_{\text{policy}}(\theta) = -\,\mathbb{E}_t\Big[\min\big(\rho_t A_t,\ \mathrm{clip}(\rho_t,1-\varepsilon,1+\varepsilon)A_t\big)\cdot m_t\Big],$$

$m_t$ 为回答 token 的 mask，归一化用有效 token 数（`resp_mask.sum()`）。

**概率比的数值计算**：不显式存 $\pi_\theta$，而是存 token 的 logprob：

$$\rho_t = \exp\big(\log\pi_\theta(a_t\mid s_t) - \log\pi_{\text{old}}(a_t\mid s_t)\big).$$

第一轮 PPO epoch 时 $\pi_\theta=\pi_{\text{old}}$，$\rho_t=1$。

### 5.6 熵正则

为鼓励探索，可加熵奖励：

$$H(\pi_\theta(\cdot\mid s_t)) = -\sum_{a\in\mathcal{V}}\pi_\theta(a\mid s_t)\log\pi_\theta(a\mid s_t),$$

对应损失项 $-\,c_E\,\mathbb{E}_t[H_t]$。本仓库默认 `entropy_coef=0.0`，可自行调大。

### 5.7 总损失

$$\mathcal{L}(\theta) = \mathcal{L}_{\text{policy}}(\theta) + c_v\,\mathcal{L}_V(\phi) - c_E\,\mathbb{E}_t[H_t],$$

代码为 `loss = policy_loss + value_coef * value_loss - entropy_coef * entropy_mean`。

### 5.8 本实现的细节与简化

- **有效 token mask**：生成到 EOS 后补 padding，之后的位置 `resp_mask=0`，不进入 policy/value/entropy 损失；
- **对齐方式**：完整序列 `[prompt | response]` 中，`logits[:, T_p-1 : T_p+L-1]` 预测 `resp_ids`，
  即位置 $T_p+t-1$ 预测第 $t$ 个回答 token；
- **优势标准化**：更新前对有效 token 上的 advantage 做零均值/单位方差标准化，再把无效位置乘 0；
- **价值头零初始化**：`ActorCriticLM` 的 `value_head` 初始化为 0，使初始 advantage 主要来自真实回报；
- **温度**：默认 `temperature=1.0`，rollout 与 PPO 更新使用相同的缩放，保证 logprob 一致；
- **每步一次 rollout 多次 PPO epoch**：`cfg.ppo.ppo_epochs=4`。

---

## 6. DPO 推导

DPO（Direct Preference Optimization）说明：KL 正则的 RLHF 目标可以直接化简成
一个**不需要奖励模型、也不需要强化学习**的分类损失。本项目实现的是 RM + PPO 路径，
这里给出完整推导便于对照理解。

### 6.1 从最优策略反推奖励

由第 4 节闭式解：

$$r(x,y) = \beta\log\frac{\pi^*(y\mid x)}{\pi_{\text{ref}}(y\mid x)} + \beta\log Z(x). \tag{1}$$

### 6.2 代入 Bradley-Terry 偏好模型

偏好概率为

$$P(y_w\succ y_l\mid x) = \sigma\big(r(x,y_w) - r(x,y_l)\big).$$

把式 (1) 代入两个奖励并相减，**配分项 $\beta\log Z(x)$ 正好抵消**：

$$
\begin{aligned}
r(x,y_w) - r(x,y_l)
&= \beta\Big[\log\frac{\pi^*(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}
              - \log\frac{\pi^*(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\Big] \\
&\quad + \beta\log Z(x) - \beta\log Z(x) \\
&= \beta\log\frac{\pi^*(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}
   - \beta\log\frac{\pi^*(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}.
\end{aligned}
$$

于是偏好概率只依赖 $\pi^*$ 与 $\pi_{\text{ref}}$：

$$P(y_w\succ y_l\mid x) = \sigma\!\left(\beta\log\frac{\pi^*(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}
- \beta\log\frac{\pi^*(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\right).$$

### 6.3 DPO 损失

用参数化策略 $\pi_\theta$ 逼近 $\pi^*$，得到 DPO 损失：

$$\boxed{\;
\mathcal{L}_{\text{DPO}}(\theta)
= -\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}_{\text{pref}}}
\log\sigma\Big(
\beta\Big[\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}
- \log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\Big]
\Big)
\;}$$

其中参考模型 $\pi_{\text{ref}}$ 为冻结的 SFT 模型。

### 6.4 直观解释

定义隐式奖励

$$\hat r_\theta(x,y) = \beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}.$$

则 DPO 损失就是把奖励模型的 Bradley-Terry 损失中的 $r_\phi$ 换成 $\hat r_\theta$：

$$\mathcal{L}_{\text{DPO}}(\theta) = -\log\sigma\big(\hat r_\theta(x,y_w) - \hat r_\theta(x,y_l)\big).$$

它同时在做：提高 $y_w$ 相对参考模型的概率；降低 $y_l$ 相对参考模型的概率；
通过 KL 正则（隐含在 $\pi_\theta/\pi_{\text{ref}}$ 中）防止过度偏离。

### 6.5 两种路线对比

| | RLHF (RM + PPO) | DPO |
| --- | --- | --- |
| 奖励模型 | 需要单独训练 $r_\phi$ | 不需要，隐式 $\hat r_\theta$ |
| 训练方式 | 在线采样 + 策略梯度 | 离线监督式（类似分类损失） |
| 参考模型 | KL 惩罚中的 $\pi_{\text{ref}}$ | 损失中的 $\pi_{\text{ref}}$ |
| 稳定性 | 对超参、RM 质量较敏感 | 相对稳定、实现简单 |
| 本仓库 | **已实现**（`src/trainers/ppo.py`） | 未实现，可按上面公式扩展 |

---

## 7. 公式与代码对应关系

### 7.1 对应表

| 数学公式 | 代码位置 | 说明 |
| --- | --- | --- |
| $\mathcal{L}_{\text{SFT}} = -\sum_t \log\pi_\theta(y_t\mid\cdot)$ | `src/trainers/sft.py: train_sft` | `F.cross_entropy(..., ignore_index=-100)` |
| 因果错位（位置 $t$ 预测 $t+1$） | `src/trainers/sft.py: train_sft` | `logits[:, :-1]` / `labels[:, 1:]` |
| $\mathcal{L}_{\text{RM}} = -\log\sigma(r_w - r_l)$ | `src/trainers/rm.py: train_rm` | `-F.logsigmoid(r_chosen - r_rejected).mean()` |
| $r_\phi(x,y)$ 取最后有效 token | `src/models/reward_model.py: RewardModel.forward` | `last_valid_index(padding_mask)` |
| $\pi_{\text{ref}}$ 冻结 | `src/trainers/ppo.py: train_ppo` | `ref.requires_grad_(False)` |
| 逐 token KL 惩罚 $-\beta\,\text{kl}_t$ | `src/trainers/ppo.py: compute_rewards_and_advantages` | `rewards = -cfg.kl_coef * kl * resp_mask` |
| 终端奖励加到最后一个有效 token | 同上 | `rewards[i, cnt - 1] += rm_reward[i]` |
| GAE 递推 $A_t = \delta_t + \gamma\lambda A_{t+1}$ | 同上 | 倒序循环 `for t in reversed(range(cnt))` |
| 价值目标 $R_t = A_t + V_{\text{old}}$ | 同上 | `returns[i, t] = adv + old_values[i, t].item()` |
| 概率比 $\rho_t = \pi_\theta/\pi_{\text{old}}$ | `src/trainers/ppo.py: train_ppo` | `ratio = torch.exp(new_logprobs - old_logprobs)` |
| PPO 裁剪目标 | 同上 | `torch.min(surr1, surr2)` + `torch.clamp` |
| 价值损失 $\tfrac12(V-R)^2$ | 同上 | `0.5 * (((new_values - returns)**2) * resp_mask).sum() / mask_sum` |
| 熵正则 $H(\pi)$ | 同上 | `entropy = -(probs * log_prob_all).sum(dim=-1)` |
| 优势标准化 | 同上 | `(advantages - adv_mean) / adv_std` |
| 最优策略闭式解（理论） | 未直接实现 | PPO 隐式逼近 |
| DPO 损失（理论） | 未实现 | 见第 6 节 |

### 7.2 默认超参数（`src/config/settings.py`）

| 参数 | 值 | 对应数学量 |
| --- | --- | --- |
| `sft.epochs / lr` | 300 / 3e-3 | SFT 迭代轮数 / 学习率 |
| `rm.epochs / lr` | 300 / 3e-3 | RM 迭代轮数 / 学习率 |
| `ppo.steps` | 150 | rollout 轮数 |
| `ppo.ppo_epochs` | 4 | 每批数据的 PPO 更新次数 |
| `ppo.kl_coef` | 1.0 | $\beta$（KL 系数） |
| `ppo.clip_ratio` | 0.2 | $\varepsilon$（裁剪范围） |
| `ppo.gamma` | 1.0 | $\gamma$（折扣） |
| `ppo.lam` | 0.95 | $\lambda$（GAE 平滑） |
| `ppo.value_coef` | 0.5 | $c_v$ |
| `ppo.entropy_coef` | 0.0 | $c_E$ |
| `ppo.max_new_tokens` | 20 | 轨迹长度上限 $T$ |
| `ppo.temperature` | 1.0 | 采样温度 |

### 7.3 主流程伪代码

```text
ToyDataset()  ->  tokenizer, sft_examples, preference pairs, prompt_ids

# 阶段 1: SFT
pi_ref = TransformerLM()
for epoch in 1..300:
    loss = CE(pi_ref(y|x) vs labels)
save pi_ref

# 阶段 2: RM
r_phi = RewardModel()
for epoch in 1..300:
    loss = -logsigmoid(r_phi(x,y_w) - r_phi(x,y_l))
save r_phi

# 阶段 3: PPO
pi_theta = ActorCriticLM.from_sft(pi_ref)     # 策略+价值头
ref = frozen copy of pi_ref
for step in 1..150:
    # rollout
    trajectory = sample from pi_theta          # 记录 old_logprobs / old_values
    # reward
    r_t = -beta * (log pi_old - log pi_ref)     # 每 token KL 惩罚
    r_T += r_phi(x, y)                          # 终端 RM 奖励
    A, R = GAE(r, V_old, gamma, lambda)
    A = normalize(A)
    # PPO epochs
    for k in 1..4:
        ratio = exp(log pi_theta - log pi_old)
        Lp = -mean[min(ratio*A, clip(ratio,1-eps,1+eps)*A)]
        Lv = 0.5 * mean[(V_theta - R)^2]
        loss = Lp + c_v*Lv - c_E*H
        update(pi_theta)
```

### 7.4 本玩具任务的简化

- 字符级词表 + 8 个主题模板，数据在 `src/data/dataset.py` 中即时生成；
- 序列较短（prompt ~10 字符，回答 ~10 字符），CPU 即可跑通；
- 回答长度固定上界 `max_new_tokens=20`，遇到 EOS 后剩余位置 mask 为 0；
- 未实现奖励归一化、reward model ensemble、价值函数 warmup 等工程 trick；
- 未实现 DPO；公式已给出，可基于 `trainers/rm.py` 的结构自行扩展。
