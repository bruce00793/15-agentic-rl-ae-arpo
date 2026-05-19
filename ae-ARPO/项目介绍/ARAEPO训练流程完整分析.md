# ARAEPO 训练流程：从 Rollout 到 Policy Update

## 为什么需要熵平衡

Agent 任务的 token 熵分布是不均匀的。模型自己生成的流畅文本熵很低（对下一个 token 很确定），工具触发标签附近熵会跳高，工具返回的结果附近熵最高（因为外部信息引入的不确定性）。

如果所有 token 在训练中一视同仁——就像标准 GRPO 那样——高熵的工具结果会稀释低熵文本的梯度信号。更麻烦的是，模型可能在工具结果上过度反应导致训练不稳定。

ARAEPO 的思路很简单：高熵 = 高信息量 = 应该多学。具体做法是在三个环节分别处理。

## 三个环节的熵平衡

### 环节一：Rollout 阶段（Dynamic Entropy-Balanced Rollout）

vLLM 每步生成前，用一次额外的轻量采样来估计当前状态下的熵水平。如果预监测到高熵，就给这轮分配更多采样预算（多叉几个分支）。但如果连续多步都是高熵——说明 Agent 可能在不稳定地乱调工具——就触发分支惩罚，减少后续分支。

代码入口在 `tool_agent.py` 的 `step()` 里 Beam Branching 那一段。

### 环节二：Advantage 估计阶段（Entropy-Aware Advantage）

这是 ARAEPO 最核心的创新。标准 GRPO 的 advantage 计算跟熵毫无关系：

```python
# 标准 GRPO：管你高熵低熵，advantage 都一样
scores = (reward - group_mean) / group_std
```

ARAEPO 在 GRPO 归一化之前多加了一步：

```python
# 先提取有效位置的熵（刨掉 padding）
valid_entropy = entropy * response_mask
entropy_mean = valid_entropy_flat.mean()
entropy_std = valid_entropy_flat.std()
if entropy_std == 0:
    entropy_std = 1.0  # 防止除零

# 标准化后调整 advantage
entropy_normalized = (entropy - entropy_mean) / entropy_std
advantages = advantages * (1 + 0.2 * entropy_normalized.detach())
```

为什么要标准化？不同模型、不同层的熵绝对值范围差异很大——有的模型熵在 0.1-0.5 之间波动，有的在 1.0-3.0。不标准化就没法用一个统一的 0.2 系数。

`.detach()` 是关键。它断了梯度链路：熵只用来缩放 advantage，但梯度不会回传到 entropy 的计算里。如果不 detach，训练初期必炸——熵的波动会通过这个乘法放大梯度。

数学上很直觉：`entropy_normalized` 约等于 1（高熵）→ advantage 放大 1.2x → 模型更认真学；约等于 -1（低熵）→ advantage 缩小 0.8x → 模型不用大调。

### 环节三：Policy Update 阶段（Entropy Clipping-Balanced）

标准 PPO 的 ratio 裁剪范围是固定的：

```python
clamp(ratio, 1-ε, 1+ε)
```

这个固定范围不考虑不同 token 位置的特点。ARAEPO 把上界改成自适应的：

```python
min_bound = 1 - cliprange_low                     # 下界不动
max_bound = (1 + cliprange_high) / ratio.detach() * ratio  # 上界自适应
```

具体效果：

```
ratio = 1.5（模型在大幅增加某个 token 的概率）
  标准 PPO: clamp(1.5, 0.8, 1.2) = 1.2  → 截断了
  ARAEPO:   max_bound = 1.2 / 1.0 * 1.5 = 1.8
            clamp(1.5, 0.8, 1.8) = 1.5  → 不截断，允许增长

ratio = 0.5（模型在大幅降低概率）
  标准 PPO: clamp(0.5, 0.8, 1.2) = 0.8  → 截断到 0.8
  ARAEPO:   max_bound = 1.2 / 1.0 * 0.5 = 0.6
            clamp(0.5, 0.8, 0.6) = 0.6  → 更松，但下界 0.8 兜底
```

本质是非对称裁剪：正向变化（ratio > 1）给更多空间，负向变化（ratio < 1）由下界兜底。这适合 Agent 任务的特点——工具结果引入新信息后，策略往某个方向走是对的，应该允许它多走一些。

## 走一遍完整例子

以"查北京天气给出行建议"为例：

```
Step 1 — Rollout:
  vLLM 生成 "...我来查一下<search>北京今天天气</search>"
  检测到 </search> 触发工具调用
  BingSearchTool 返回 "晴天 15-25度"
  结果拼回序列，token 是 "<result>晴天 15-25度</result>"
  结果 token 的 mask=0，不参与 loss 计算

Step 2 — Reward:
  最终答案和标准答案比对，reward = 1.0

Step 3 — Advantage:
  工具结果附近 token 的 entropy_normalized ≈ 1.2
    → advantage *= 1.24（重点学）
  普通文本 token 的 entropy_normalized ≈ -0.8
    → advantage *= 0.84（不用大调）
  然后过 GRPO 组内归一化

Step 4 — Policy Update:
  工具结果后面某个 token 的 ratio=1.3
    → max_bound = 1.2/1.0*1.3 = 1.56
    → 不截断，梯度正常传播
  普通文本区域 ratio 在 [0.9, 1.1] 之间
    → 标准裁剪范围就够用了
```

## 和 AEARPO、标准 GRPO 的对比

| | 标准 GRPO | AEARPO | ARAEPO |
|---|---|---|---|
| Advantage | 组内归一化 | 同左 | 先熵感知调整，再归一化 |
| 裁剪 | 固定 [1-ε, 1+ε] | 同左 | 自适应上界 |
| Rollout | 标准采样 | Beam Branching | Beam Branching + 熵预监测 + 分支惩罚 |

可以理解为：AEARPO = GRPO + 分支探索，ARAEPO = AEARPO + 把熵信号用到 advantage 和裁剪上。

## 几个关键设计

### 熵标准化

`(entropy - mean) / std` 这个模式在整个项目里出现了两次——advantage 调整里一次，其他地方也是一样的思路。作用是把绝对熵值变成"相对这个 batch 来说高还是低"的比较值。

### detach 模式

项目里有两个 `.detach()` 的使用点，都是为了防止梯度通过非训练目标回传：
- `entropy_normalized.detach()` — 熵只缩放 advantage，不参与 loss 对 entropy 的求导
- `ratio.detach()` — 裁剪上界的计算不用梯度，否则 max_bound 的计算会引入额外梯度项

这两个 detach 如果漏掉，训练立刻不稳定——这是实际踩过的坑。

### 超参数

| 参数 | 值 | 说明 |
|------|-----|------|
| entropy_weight | 0.2 | 熵对 advantage 的调节强度。调大→更激进地区分高/低熵，但可能不稳定 |
| cliprange_low | 0.2 | 下界，保持标准 PPO 一致 |
| cliprange_high | 0.2 | 上界的基准值，可调到 0.3 |

## Agent 工程优化

在算法之外，Agent 执行层也做了五项优化（详见 `Agent优化说明.md`）：工具去重、循环检测、指数退避重试、增强监控、状态校验。这些优化不改变训练语义，只提升效率和鲁棒性。

## 排查指南

**熵平衡没效果**：确认两个开关都开了，entropy_weight 设的 0.2，训练日志里 entropy 值在合理范围（不是全零或全极大）。

**训练 loss NaN**：首先检查 entropy_std 是不是 0（代码有兜底但确认一下），然后看 ratio 是否极端（可能 max_bound 给太松了），最后可以降 cliprange_high 到 0.1 看是否缓解。

**advantage 全 0**：GRPO 组内至少需要 2 个样本才能归一化，确认 batch 配置正确。
