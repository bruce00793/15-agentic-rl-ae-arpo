# ARAEPO 核心代码走读

从训练入口到策略更新，跟一遍 ARAEPO 的关键代码路径。

## 入口：DataParallelPPOActor 初始化

`verl/workers/actor/dp_actor.py`

Actor 初始化时读两个开关，决定走 ARAEPO 还是标准 PPO：

```python
class DataParallelPPOActor(BasePPOActor):
    def __init__(self, config, actor_module, actor_optimizer=None):
        ...
        self.enable_entropy_balanced_clipping = self.config.get(
            "enable_entropy_balanced_clipping", True
        )
        self.enable_entropy_balanced_advantage = self.config.get(
            "enable_entropy_balanced_advantage", True
        )
```

两个都 True → ARAEPO 全链路熵平衡。都 False → 退化到标准 GRPO。

## 策略更新入口

`dp_actor.py` — `update_policy()`

```python
def update_policy(self, data: DataProto):
    for mini_batch in data.make_iterator(mini_batch_size=self.ppo_mini_batch_size):
        output = self.compute_log_prob(mini_batch)
        entropy = output.batch.get("entropy", None)  # ARAEPO 需要 entropy

        loss, metrics = self.compute_loss(
            mini_batch,
            entropy=entropy,
            enable_entropy_balanced_clipping=self.enable_entropy_balanced_clipping,
            enable_entropy_balanced_advantage=self.enable_entropy_balanced_advantage,
        )

        self.actor_optimizer.zero_grad()
        loss.backward()
        clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
        self.actor_optimizer.step()
```

关键点是 `compute_log_prob` 除了返回 log_prob 还要返回 entropy——标准 PPO 不需要这个，ARAEPO 用它来做熵感知调整。

## 核心损失函数（Part 1）：熵感知优势估计

`verl/trainer/ppo/core_algos.py` — `compute_policy_loss_entropy_balanced_clipping()`

```python
def compute_policy_loss_entropy_balanced_clipping(
    old_log_prob, log_prob, entropy, advantages, response_mask,
    enable_entropy_balanced_clipping,   # ARAEPO 开关
    enable_entropy_balanced_advantage,  # ARAEPO 开关
    cliprange=None, cliprange_low=None, cliprange_high=None,
    clip_ratio_c=3.0, loss_agg_mode="token-mean",
):
    # ===== Part 1: 熵感知优势估计 =====
    if enable_entropy_balanced_advantage and entropy is not None:
        valid_entropy = entropy * response_mask.float()
        valid_entropy_flat = valid_entropy[response_mask.bool()]

        if len(valid_entropy_flat) > 0:
            entropy_mean = valid_entropy_flat.mean()
            entropy_std = valid_entropy_flat.std()
            if entropy_std == 0:
                entropy_std = 1.0

            entropy_normalized = (entropy - entropy_mean) / entropy_std
            advantages = advantages * (1 + 0.2 * entropy_normalized.detach())
```

逐行解释：
- `valid_entropy = entropy * response_mask` — 只保留 response 部分的熵，prompt 部分不参与
- `valid_entropy_flat[response_mask.bool()]` — 展平后取有效位置
- `entropy_std == 0 → 1.0` — 防止同 batch 内所有样本熵完全相同时的除零
- `entropy_normalized.detach()` — 断开梯度，熵只调节 advantage 的量级，不参与 backprop
- `1 + 0.2 * entropy_normalized` — 高熵位置 advantage 放大，低熵缩小

## 核心损失函数（Part 2）：自适应裁剪

```python
    # ===== Part 2: 计算 ratio 和裁剪 =====
    negative_approx_kl = log_prob - old_log_prob
    ratio = torch.exp(negative_approx_kl)

    pg_losses1 = -advantages * ratio  # 未裁剪

    if cliprange_low is None:
        cliprange_low = cliprange
    if cliprange_high is None:
        cliprange_high = cliprange

    if enable_entropy_balanced_clipping:
        min_bound = torch.full_like(ratio, 1 - cliprange_low)
        max_bound = (1 + cliprange_high) / ratio.detach() * ratio
        pg_losses2 = -advantages * torch.clamp(ratio, min_bound, max_bound)
    else:
        pg_losses2 = -advantages * torch.clamp(
            ratio, 1 - cliprange_low, 1 + cliprange_high
        )
```

`max_bound` 公式拆开看：`(1 + cliprange_high) / ratio.detach() * ratio`。`ratio.detach()` 是个常数（当前 ratio 的值但不带梯度），所以这个上界在数值上等于 `(1 + cliprange_high) * (ratio / ratio_old)`——因为 `ratio.detach() = ratio_old`。结果就是当 ratio 比 ratio_old 大时上界变宽，小时变窄。

```python
    # ===== Part 3: Dual-Clip PPO =====
    pg_losses3 = -advantages * clip_ratio_c
    clip_pg_losses2 = torch.min(pg_losses3, torch.maximum(pg_losses1, pg_losses2))

    pg_losses = torch.where(advantages < 0, clip_pg_losses2, pg_losses1)
    pg_loss = agg_loss(pg_losses, response_mask, loss_agg_mode)

    return pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower
```

Dual-Clip 来自 [Dual-Clip PPO 论文](https://arxiv.org/pdf/1912.09729)，做了一层额外的保护：当 advantage 为负时，用 `min(c * A, max(A*ratio, A*ratio_clipped))` 作为 loss，防止负 advantage 导致的 loss 爆炸。

## 完整流程（流程图）

```
输入: batch_data + entropy + old_log_prob
  │
  ├─→ Step 1: log_prob = actor(input_ids, attention_mask)
  │            entropy = get_entropy(logits)     ← ARAEPO 额外需要
  │
  ├─→ Step 2: [ARAEPO] entropy_normalized = (entropy - mean) / std
  │            advantages *= (1 + 0.2 * entropy_normalized.detach())
  │
  ├─→ Step 3: ratio = exp(log_prob - old_log_prob)
  │
  ├─→ Step 4: [ARAEPO] max_bound = (1+ε) / ratio.detach() * ratio
  │            pg_losses2 = -advantages * clamp(ratio, 1-ε, max_bound)
  │            [标准]   pg_losses2 = -advantages * clamp(ratio, 1-ε, 1+ε)
  │
  ├─→ Step 5: Dual-Clip → aggregate → pg_loss
  │
  └─→ backward() + optimizer.step()
```

## 配置怎么控制

Shell 脚本里通过命令行 override 来控制走 ARAEPO 还是标准 PPO：

```bash
# ARAEPO 模式
actor_rollout_ref.actor.enable_entropy_balanced_clipping=True
actor_rollout_ref.actor.enable_entropy_balanced_advantage=True
actor_rollout_ref.rollout.enable_dynamic_rollouts=True

# 退化到标准 GRPO：三个都设 False
```

也可以在 YAML 里直接写死。AEARPO 的配置就是三个都 False——它只有 Beam Branching，没有 Policy Update 阶段的熵平衡。

## 代码量

整个 ARAEPO 的核心改动集中在 `core_algos.py` 的 `compute_policy_loss_entropy_balanced_clipping()` 这一个函数里，约 100 行。其余都是标准 PPO/Dual-Clip PPO 的逻辑，ARAEPO 只是在上游调整了 advantage 和裁剪范围再传进来。
