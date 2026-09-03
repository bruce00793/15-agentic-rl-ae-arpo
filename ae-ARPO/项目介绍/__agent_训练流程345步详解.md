# 训练流程第③④⑤步详解（log_prob + advantage + update_actor）

> 本文档基于 `core_algos.py`、`ray_trainer.py`、`dp_actor.py` 源码核实整理。
> 配合 `__agent_面试项目讲解.md` 第五部分和 `__agent_采样流程详解.md` 阅读。

---

## 训练 5 步循环总览

```
第①步 generate_sequences()  ← 采样（见 __agent_采样流程详解.md）
第②步 compute_reward()      ← 打分（见 __agent_面试项目讲解.md）
第③步 compute_log_prob()    ← 算旧策略概率（本文档）
第④步 compute_advantage()   ← 算优势（本文档）
第⑤步 update_actor()        ← 更新模型（本文档，ARAEPO 核心创新所在）
```

---

## 第③步：compute_log_prob（计算对数概率）

### 什么是 log_prob

模型每生成一个 token 都有一个概率。log_prob 就是这个概率取了对数（为了数值稳定，避免连乘下溢）。

> **log_prob = 模型生成这个 token 的概率的对数。log_prob 越高 = 模型越倾向于生成这个 token。**

### 为什么要算

第⑤步更新模型时，需要比较"旧策略"和"新策略"的概率差异，算 ratio：

```
ratio = exp(新log_prob - 旧log_prob) = 新策略概率 / 旧策略概率
```

- ratio = 1 → 新旧策略对这个 token 的看法没变
- ratio > 1 → 新策略更倾向于生成这个 token
- ratio < 1 → 新策略不那么倾向于生成这个 token

**第③步算的就是"旧策略的 log_prob"**——模型生成这些回答时每个 token 的对数概率。

### 为什么叫"旧"策略

```
生成回答时（第①步） → 模型是"旧"的（还没更新）
算 log_prob（第③步） → 用"旧"模型重新算一遍每个 token 的概率
更新模型（第⑤步）   → 模型变成"新"的
下一个 step 生成时   → "新"模型又变成"旧"的了
```

第①步用 vLLM 引擎生成（只负责生成，不保留概率信息），第③步用 Actor 模型（PyTorch，可算梯度）重新算一遍，保证数值一致性。

### 源码位置

`ray_trainer.py` 第 1043-1053 行：

```python
old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
entropys = old_log_prob.batch["entropys"]       # 同时算出了熵！
if "loss_mask" in batch.batch.keys():
    loss_mask = batch.batch["loss_mask"]         # 多轮：用 loss_mask（即 result_mask）
else:
    loss_mask = batch.batch["response_mask"]     # 单轮：用 attention_mask
entropy_loss = agg_loss(loss_mat=entropys, loss_mask=loss_mask, loss_agg_mode=loss_agg_mode)
metrics.update({"actor/entropy_loss": entropy_loss.detach().item()})
old_log_prob.batch.pop("entropys")               # 熵只做监控，用完丢掉
batch = batch.union(old_log_prob)
```

### 这一步做了两件事

| 产出 | 干什么用 |
|------|---------|
| `old_log_probs` | 存下来，第⑤步作为"旧策略概率"参与 ratio 计算 |
| `entropys` | 算 `entropy_loss` 记到 metrics（给 wandb 画图），然后丢掉 |

### 两处熵的区别

| | 第①步采样时的熵 | 第③步 compute_log_prob 的熵 |
|---|---|---|
| 谁算的 | vLLM 引擎 | Actor（PyTorch 模型） |
| 用来干嘛 | 决定要不要分叉 | 记录到 metrics 做监控 |
| 是否参与训练 | 间接参与（影响分叉） | 这里只做监控，不参与训练 |

### loss_mask 的作用

算 entropy_loss 时，只算模型自己生成的 token（mask=1），不算工具返回的 token（mask=0）。工具返回的 token 不是模型生成的，算它的熵没有意义。

---

## 第④步：compute_advantage（优势估计）

### 什么是 advantage

GRPO 的核心：**不算绝对分数，算"比同组平均好多少"。**

```
12 条 rollout 的分数: [1.1, 1.0, 0, 1.1, -1.0, 1.0, 0, 1.1, 0, 1.0, -1.0, 0]
平均分 = 0.275
标准差 = 0.82

advantage = (分数 - 平均) / 标准差
R1: (1.1 - 0.275) / 0.82 = +1.01  → 强化！
R5: (-1.0 - 0.275) / 0.82 = -1.55  → 强削弱！
```

### 为什么除以标准差

让不同难度的题有可比性：
- 一道题大家都答得差不多（标准差小），稍微好一点就给较大 advantage
- 一道题好坏分明（标准差大），好一点只是正常，advantage 不用太大

### 源码（core_algos.py 第 105-160 行）

```python
def compute_grpo_outcome_advantage(token_level_rewards, response_mask, index, ...):
    scores = token_level_rewards.sum(dim=-1)          # 取每条的总分

    # 按prompt分组
    id2score = defaultdict(list)
    for i in range(bsz):
        id2score[index[i]].append(scores[i])

    # 算每组的平均和标准差
    for idx in id2score:
        if len(id2score[idx]) == 1:                   # 只有1条
            id2mean[idx] = 0.0
            id2std[idx] = 1.0                          # 防除零
        elif len(id2score[idx]) > 1:
            id2mean[idx] = mean(id2score[idx])
            id2std[idx] = std(id2score[idx])

    # 算 advantage
    for i in range(bsz):
        scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)

    # 广播到每个token，工具token归零
    scores = scores.unsqueeze(-1) * response_mask
    return scores, scores
```

### 五个步骤

1. **取总分**：`scores = token_level_rewards.sum(dim=-1)`
2. **分组**：同 uid 的 rollout 为一组（同一道题的 12 条）
3. **算平均和标准差**：每组分别算
4. **算 advantage**：`(分数 - 组平均) / 组标准差`
5. **广播到每个 token**：标量 advantage → 每 token 一个值，工具 token（mask=0）归零

### advantage 的意义

| advantage 值 | 含义 | 训练时做什么 |
|-------------|------|------------|
| 大正数 | 远好于平均 | 强烈强化 |
| 小正数 | 略好于平均 | 轻微强化 |
| 0 | 等于平均 | 不动 |
| 小负数 | 略差于平均 | 轻微削弱 |
| 大负数 | 远差于平均 | 强烈削弱 |

**到这一步为止，和标准 GRPO 完全一样。** ARAEPO 的创新在下一步。

---

## 第⑤步：update_actor（更新模型）⭐ ARAEPO 核心

### 总览：这一步做了 5 件事

1. **算 ratio**：新旧策略的概率比
2. **熵感知 advantage**（创新一）：用熵缩放 advantage
3. **算 loss**：PPO loss 公式
4. **自适应裁剪**（创新二）：上界自适应
5. **Dual-Clip 保护** + **反向传播**

---

### 标准 PPO 基础

#### ratio

```python
ratio = exp(log_prob - old_log_prob)  # 新策略概率 / 旧策略概率
```

#### PPO loss

```python
loss = -advantage × ratio
```

- advantage 正 + ratio > 1 → loss 为负 → 增大这个 token 的概率
- advantage 正 + ratio < 1 → loss 为正 → 增大概率
- advantage 负 + ratio > 1 → loss 为正 → 降低概率

#### 标准 PPO 裁剪

```python
ratio_clamped = clamp(ratio, 0.8, 1.2)  # 固定范围 [1-ε, 1+ε]
loss = -advantage × ratio_clamped
```

防止 ratio 太大导致一次更新太猛。但**截断后梯度归零**，token 不再学习。

---

### 创新一：熵感知 advantage

#### 问题

标准 PPO 把 advantage 一视同仁。但：
- 低熵 token（模型确定）：loss 小且稳定，是有效学习信号
- 高熵 token（不确定）：ratio 波动大，loss 大且方向不稳定，会淹没低熵信号

**为什么高熵 ratio 波动大**：高熵 = 概率分布平坦 = 多个候选概率接近，参数稍微变化概率排序就洗牌，ratio 大幅波动。而 RL 把序列级 reward 广播给所有 token，"随机采到、非关键决策"的高熵 token 也被强化，概率被推来推去，梯度方向反复横跳。

#### 源码（core_algos.py 第 607-624 行）

```python
if enable_entropy_balanced_advantage and entropy is not None:
    # 1. 屏蔽工具返回的token
    valid_entropy = entropy * response_mask.float()
    valid_entropy_flat = valid_entropy[response_mask.bool()]

    # 2. 算熵的均值和标准差
    entropy_mean = valid_entropy_flat.mean()
    entropy_std = valid_entropy_flat.std()
    if entropy_std == 0:
        entropy_std = 1.0

    # 3. 标准化熵
    entropy_normalized = (entropy - entropy_mean) / entropy_std

    # 4. 用熵缩放 advantage
    advantages = advantages * (1 + 0.2 * entropy_normalized.detach())
```

#### 效果

| token 类型 | 标准化熵 | 缩放因子 | advantage 变化 |
|-----------|---------|---------|---------------|
| 高熵（不确定） | +1 | 1.2 | 放大 20% → 多学 |
| 平均熵 | 0 | 1.0 | 不变 |
| 低熵（确定） | -1 | 0.8 | 缩小 20% → 少调 |

#### 为什么是 `1 + 0.2 ×` 结构

- `1 +` 保证缩放因子恒正（0.8~1.2），不翻转 advantage 符号
- `0.2` 是温和调节（20%），不会太猛（0.5）也不会太弱（0.1）
- 标准化熵让一个 0.2 系数适用于所有模型（不同模型熵绝对值差异大）

#### 为什么用 `.detach()`

```
不 detach: 梯度通过 entropy 回传 → 模型为降 loss 直接压低熵 → "作弊"，训练初期梯度爆炸
detach:    熵只用来调 advantage 权重，梯度不回传 → 熵是"评分权重"不是"优化目标"
```

比喻：考试评分时，难度系数只用来调权重，老师不能改题目难度。

---

### 创新二：自适应裁剪

#### 问题

标准 PPO 固定裁剪 [0.8, 1.2]，ratio 超出后梯度归零，token 不学了，有效样本减少。Agent 任务里工具结果引入新信息后，策略往某方向走是对的，应该允许它多走。

#### 源码（core_algos.py 第 641-648 行）

```python
if enable_entropy_balanced_clipping:
    min_bound = torch.full_like(ratio, 1 - cliprange_low)           # 固定下界 0.8
    max_bound = (1 + cliprange_high) / ratio.detach() * ratio       # 自适应上界
    pg_losses2 = -advantages * torch.clamp(ratio, min_bound, max_bound)
else:
    # 标准 PPO：固定 [0.8, 1.2]
    pg_losses2 = -advantages * torch.clamp(ratio, 1-cliprange_low, 1+cliprange_high)
```

#### 下界固定，上界自适应

- 下界 = 0.8（固定，兜底防降低太多）
- 上界 = `1.2 / ratio.detach() × ratio`（自适应）

#### 自适应上界的梯度行为

`ratio.detach()` 是常数 C（当前 ratio 值），所以 `max_bound = (1.2/C) × ratio`，是 ratio 的线性函数。

```
标准 PPO 截断区域: 梯度 = 0（不学了）
ARAEPO 截断区域:  梯度 = -adv × (1.2/C)（有梯度，只是衰减了）
```

**即使 ratio 超出范围，ARAEPO 仍有梯度，token 继续学习但不失控。**

#### 为什么用 `ratio.detach()`

```
不 detach: 1.2/ratio × ratio = 1.2（常数）→ 退化成标准 PPO
detach:    1.2/ratio.detach() × ratio → 分母变常数，分子保留梯度 → 上界是线性函数
```

`ratio.detach()` 让分母变成常数（参考点），分子保留梯度，使上界成为 ratio 的线性函数。

---

### Dual-Clip PPO（额外保护）

源码第 654-660 行：

```python
pg_losses3 = -advantages * clip_ratio_c    # clip_ratio_c = 3.0
clip_pg_losses2 = torch.min(pg_losses3, clip_pg_losses1)
pg_losses = torch.where(advantages < 0, clip_pg_losses2, clip_pg_losses1)
```

advantage 为负时，额外限制防止 loss 爆炸。来自 Dual-clip PPO 论文。

---

### 完整 loss 计算流程

```python
# 1. 算 ratio
negative_approx_kl = log_prob - old_log_prob
ratio = exp(negative_approx_kl)

# 2. 熵感知 advantage（创新一）
advantages = advantages * (1 + 0.2 * entropy_normalized.detach())

# 3. 算 loss
pg_losses1 = -advantages * ratio                                    # 不裁剪
pg_losses2 = -advantages * clamp(ratio, 0.8, 自适应上界)             # 裁剪（创新二）
clip_pg_losses1 = max(pg_losses1, pg_losses2)                       # 取较大=较保守

# 4. Dual-Clip
pg_losses3 = -advantages * 3.0
clip_pg_losses2 = min(pg_losses3, clip_pg_losses1)
pg_losses = where(advantages < 0, clip_pg_losses2, clip_pg_losses1)  # 负advantage额外保护

# 5. 聚合 + 反向传播
loss = agg_loss(pg_losses, loss_mask)
loss.backward()
optimizer.step()
```

---

### ARAEPO vs 标准 GRPO 对比

| | 标准 GRPO | ARAEPO |
|---|---|---|
| advantage | (分数-平均)/标准差 | 先算标准advantage，再用熵缩放 |
| 裁剪 | 固定 [0.8, 1.2] | 下界固定0.8，上界自适应 |
| 截断后梯度 | 归零 | 仍有梯度（衰减） |
| 核心思想 | 一视同仁 | 高熵多学、低熵少调；正向变化给更多空间 |

---

### 关于"高熵放大 advantage 是否加重淹没"的讨论

#### 问题

> 高熵 token 本来就淹没低熵信号，放大高熵 advantage 不是更淹没吗？

#### 回答

**不矛盾。** 关键区分：

- "淹没"发生在 **loss 聚合**阶段（token-mean），高熵 token 的 loss 本身大（ratio 波动大），聚合后占主导
- "放大 advantage"发生在 **loss 计算**阶段，调整每个 token 的学习信号

高熵不全是噪声——工具结果后的高熵是有价值的信息。ARAEPO 做两件事配合：
1. 放大高熵 advantage：让有信息价值的位置多学
2. 自适应裁剪：控制 ratio 不跑飞，防止随机采样的高熵噪声被错误强化

**不是单纯放大高熵，而是"放大信号 + 控制噪声"，提高信噪比。**

---

## 关键源码索引

| 内容 | 文件位置 |
|------|---------|
| compute_log_prob 调用 | `ray_trainer.py:1043-1053` |
| GRPO advantage 计算 | `core_algos.py:105-160` |
| 熵感知 advantage | `core_algos.py:607-624` |
| 自适应裁剪 | `core_algos.py:641-648` |
| Dual-Clip PPO | `core_algos.py:654-660` |
| 完整 PPO loss | `core_algos.py:570-660` |
