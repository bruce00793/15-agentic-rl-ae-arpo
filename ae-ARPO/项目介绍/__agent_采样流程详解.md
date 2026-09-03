# Rollout 采样流程详解（熵预检测 + 熵感知 Beam Branching）

> 本文档基于 `vllm_rollout_with_tools.py` 源码核实整理，覆盖一个 Prompt 从预检测到采样的完整流程、熵计算细节、各种情况分析。
> 配合 `__agent_面试项目讲解.md` 第三部分"机制一"阅读。

---

## 一、整体概览

对一个 Prompt 的采样分两大阶段：

```
Phase 1: 熵预检测（可选，enable_dynamic_rollouts=True 时生效）
  → 试探这道题难不难，决定一开始分配几条 rollout

Phase 2: 正式采样（12 条预算）
  → 真正做题，中途根据熵变化决定要不要分叉
```

### 关键参数

| 参数 | 默认值 | 含义 |
|------|--------|------|
| `n` | 12 | 每个 Prompt 最多采样几条 rollout（硬预算） |
| `initial_rollouts` | 6 | 一开始同时启动几条（可被 Phase 1 动态覆盖） |
| `beam_size` | 2 | 每个分叉点最多分几条 |
| `branch_probability` | 0.5 | 分叉基准概率（prob > 0.5 才分叉） |
| `entropy_weight` | 0.2 | 熵对分叉概率的调节强度 |  每个活跃轨迹在一个分叉点能分出的新分支数 = min(beam_size - 1, 剩余预算)。
| `initial_entropy_tokens` | 50 | Phase 1 Step 1 生成的 token 数 |
| 取前 N 个 token 算熵 | 20 | 硬编码 `min(20, len(tokens))` |

> **注意**：14B 训练脚本中 `enable_dynamic_rollouts=False`，Phase 1 被跳过，直接用固定的 `initial_rollouts=6`。动态预检测主要在较小模型（3B/7B）上使用。

---

## 二、Phase 1：熵预检测

### 目的

在正式采样前，对每道题做一次"试探"，预判这道题值不值得多探索，从而决定一开始分配几条 rollout。

### Step 1：算初始熵 H_root（源码 245-285 行）

```
做法：让模型对这道题生成 50 个 token（n=1），取前 20 个 token 的 logprobs 算熵。每个位置拿 top-10 个 token 的 logprob（logprobs=10），把 20×10=200 个 logprob 拍平成一个列表，用 H = -Σ p·log p 算一次整体熵，再除以 log(vocab_size) 归一化到 [0,1]。
结果：H_root = 模型开头有多犹豫

Q：为什么取前 20 个 token？
A：因为一开始生成的几个 token 最能反映它对当前处境的犹豫程度
Q：为什么不只生成前 20 个 token？
理论上是等价的，但工程上多生成一些更稳。推理引擎在短序列下数值不够稳。 像 vLLM、SGLang 这类引擎，在序列很短、batch 很小的时候，受 kernel 启动开销和量化误差影响，logprobs 的数值会有微小漂移。多生成一些 token，相当于让引擎"跑稳定了"再取数据，精度更好；保留灵活性。 多生成的 token 还能用来做其他分析，比如对比前 20 和后 30 的熵，看模型在不同阶段的确定性变化。
数学上没有区别，因为自回归模型里，前 20 个 token 的 logprob 只依赖它前面的 token，和后面生成多少无关。所以生成 50 取前 20，和只生成 20，在数学上是完全一样的。多生成纯粹是工程上的防御性做法——防 EOS 截断、保数值稳定。
```

```python
# 源码核心
initial_entropy_tokens = 50
initial_outputs = generate(max_tokens=50, logprobs=True)

for j in range(min(20, len(token_ids))):   # 只取前20个token
    logprob_info = logprobs[j]
    ...

initial_entropy = _calc_entropy(logprobs) / entropy_norm_factor
# entropy_norm_factor = log(词表大小)，归一化到 0~1
```

**为什么取前 20 个 token？** 因为模型一开始生成的几个 token 最能反映它对当前处境的犹豫程度。

### Step 2：模拟完整工具调用，算过程平均熵 H_high（源码 287-509 行）

```
做法：让模型真的把这道题做一遍（n=1），走完整的多轮工具调用流程
     每做一步记录该步的熵，最后算所有步骤的平均熵
结果：H_high = 模型过程中平均有多犹豫
```

```python
# 源码核心
while active_indices:                    # 循环直到做完
    outputs = generate(...)              # 生成一段
    entropy = _calc_entropy(logprobs)    # 算这一步的熵
    step_entropies_list[i].append(entropy)  # 存起来

    if 遇到工具标签:
        执行工具，结果拼回去             # 真的会调工具
        继续下一轮

avg_step_entropy = sum(step_entropies) / len(step_entropies)  # 过程平均熵
```

工具"执行查询/运行代码"的过程 → 不产生熵，不计算
模型生成: "<search>什么是熵</search>"  → 熵 H1=0.3（被记录）
          工具执行搜索，返回结果                 → 无熵（不记录）

**为什么需要这步？** 因为问题难度会变化：
- 开头看起来很难，做到后面变简单
- 开头看起来简单，做到中间突然变难

只看开头（H_root）不够，还要看过程中（H_high）才知道全貌。

### Step 3：算出 initial_rollouts（源码 511-538 行）

```python
# 源码核心
entropy_diff = initial_entropies[i] - avg_step_entropy    # H_root - H_high
sigmoid_input = 0.5 * entropy_diff
sigmoid_value = 1 / (1 + math.exp(-sigmoid_input))        # 映射到 0~1

num_samples = 12
initial_rollouts = int(num_samples * sigmoid_value) + 1
initial_rollouts = max(1, min(initial_rollouts, num_samples))  # clamp [1, 12]，初始rollout数 clamp 到 1~12
```
具体映射用一个 sigmoid：把熵差乘 0.5，过 sigmoid 映射到 0 到 1 之间，再乘上总预算 12，向下取整加 1，最后 clamp 到 1 到 12。
为什么用 sigmoid？"
因为熵差可正可负，范围不固定，直接用没法映射到 rollout 数量。sigmoid 能把任意实数压缩到 0 到 1，天然适合做这种"把一个信号转成比例"的映射。乘 0.5 是为了调节灵敏度，让熵差的变化不要太剧烈。
为什么加 1？"
因为 int() 是向下取整，如果 sigmoid 值很小，比如 0.01，乘以 12 取整就是 0，加 1 保证至少有 1 条 rollout，不会出现一个 prompt 一条都不采的情况。

### 熵差与 initial_rollouts 的关系

| 情况 | H_root | H_high | entropy_diff | 含义 | initial_rollouts |
|------|--------|--------|-------------|------|-----------------|
| 开头迷茫，过程变确定 | 高（0.8） | 低（0.3） | +0.5 | 探索能收敛，值得多探索 | 多（≈9） |
| 开头确定，过程也确定 | 低（0.2） | 低（0.3） | -0.1 | 一直简单，不需要太多 | 中（≈7） |
| 开头确定，过程变迷茫 | 低（0.2） | 高（0.8） | -0.6 | 探索不收敛，少给 | 少（≈4） |
| 开头迷茫，过程也迷茫 | 高（0.8） | 高（0.8） | 0 | 一直难，探索也未必有用 | 中（≈7） |

**直觉理解**：
- entropy_diff 大 = 一开始迷茫但做着变确定 = 探索有价值 → 多给初始条数，因为它一开始分歧大，多采几条能覆盖更多可能性。
- entropy_diff 小/负 = 一开始就确定，或做着更迷茫 = 探索价值低 → 少给初始条数

---

## 三、Phase 2：正式采样

### 开局

同时启动 `initial_rollouts` 条 rollout，每条从同一个 Prompt 开始独立做题。

### 主循环（每轮做这些事）

```
1. vLLM 生成：每条活跃 rollout 各生成一段 token
2. 熵记录：取前 20 个 token 算当前熵，更新 current_entropy_dict
3. 工具执行：遇到 </search> 或 </python> → 执行工具 → 结果拼回序列（result_mask=0）
4. 熵感知分叉：根据熵变化决定要不要 fork 新分支
5. 名额回收：已结束的 rollout 的名额 → 从头补新的
6. 回到 1，直到 12 条名额用完或全部结束
```

占位符设计：
Prompt: "什么是熵？"
序列:                                                                     result_mask:
模型: "我来搜索一下<search>entropy</search>"                             →  [1,1,1,...,1]  (全部=1)
工具结果: " <result>Entropy is...</result>"                             →  [0,0,0,...,0]  (全部=0)
模型: "根据结果，熵是<python>import math; print(math.log(10))</python>"  →  [1,1,...,1]  (全部=1)
工具结果: " <result>2.302585</result>"                                  →  [0,0,...,0]  (全部=0)
模型: "所以熵约等于2.3<eos>"                                             →  [1,1,...,1]  (全部=1)

---

## 四、熵感知 Beam Branching（核心创新）

### 两个熵字典

| 字典 | 记录什么 | 何时更新 |
|------|---------|---------|
| `initial_entropy_dict` | 每条 rollout **第一次**生成的熵 | 第一轮记录，之后不变（基准） |
| `current_entropy_dict` | 每条 rollout **当前**这轮的熵 | 每轮生成都更新 |

### 分叉决策逻辑（源码 928-955 行）

```python
# 1. 算熵变化
entropy_now = current_entropy_dict[source_idx]       # 当前轮的熵
entropy_init = initial_entropy_dict[source_idx]      # 第一轮的熵
entropy_delta = entropy_now - entropy_init           # 熵变化量
这里的轮：指的是两次工具调用结果之间的token数S，计算min(S, 20)个token位置的熵。

# 2. 算分叉概率，本质上是随机分叉，用随机基底+熵调节
prob = random.random() + entropy_weight * entropy_delta
#      ↑ 随机基底(0~1)    ↑ 熵调节(0.2 × delta)

# 3. 连续分叉惩罚
consecutive_branches = self.consecutive_branches[orig_sample]
penalty_factor = 1.0 - 0.05 * consecutive_branches
penalty_factor = max(0.0, penalty_factor)     # 不为负
prob = prob * penalty_factor

# 4. 决定是否分叉
prob = max(0.0, min(1.0, prob))               # clamp [0, 1]
if prob < 0.5:       # branch_probability = 0.5
    continue          # 不分叉
# 否则 → fork 新分支
```

### 三种情况

| 情况 | entropy_delta | prob 变化 | 结果 |
|------|--------------|-----------|------|
| 熵升高（更迷茫了） | 正数（如 +0.5） | prob 增大 → 更容易 > 0.5 | **更可能分叉** |
| 熵降低（更确定了） | 负数（如 -0.5） | prob 减小 → 更难 > 0.5 | **更不可能分叉** |
| 熵没变 | 0 | prob = random() | 50% 概率（等同标准随机） |

### 连续分叉惩罚

```
连续分叉越多 → penalty_factor 越小 → 分叉概率越低

第1次分叉后: consecutive=1, penalty=0.95 (降5%)
第2次分叉后: consecutive=2, penalty=0.90 (降10%)
第3次分叉后: consecutive=3, penalty=0.85 (降15%)
...

如果某轮没分叉 → consecutive 重置为 0 → 下次不惩罚
```

**目的**：防止一条轨迹在某一两步疯狂分叉，把 12 条名额瞬间花光。让分支分散到不同步骤。

### 名额约束（源码 914-917 行）

```python
remaining_slots = num_samples - rollouts_per_sample[orig_sample]  # 12 - 已用
if remaining_slots <= 0:
    continue   # 名额用完，不能再分叉
```

**12 是硬预算**，用完即止，即使熵再高也不分叉。

---

## 五、名额回收机制（源码 966-989 行）

当某条 rollout 做完结束了（不再活跃），但所属原始样本的名额还没到 12，系统会从头补一条新的：

```python
for orig_sample in range(batch_size):
    if orig_sample not in active_by_sample and rollouts_per_sample[orig_sample] < num_samples:
        # 从头补一条新 rollout
        branches_to_add = min(1, num_samples - rollouts_per_sample[orig_sample])
        # 用初始 prompt 重新开始
        new_inputs.append(init_inputs[source_idx].copy())
        rollouts_per_sample[orig_sample] += 1
```

**目的**：不浪费名额。已结束的 rollout 占用的名额会被回收，从头补新的独立 rollout。

---

## 六、熵的计算细节

### 熵的计算单位

**不是按工具调用划分的，但效果上等同。** 熵的计算单位是"一次生成"（一轮 vLLM generate 调用），每次生成发生在两次工具调用之间。

```
第1轮生成 → 算熵 → 遇到工具标签 → 执行工具 → 结果拼回
第2轮生成 → 算熵 → 遇到工具标签 → 执行工具 → 结果拼回
第3轮生成 → 算熵 → 给出答案 → 结束
```

### 每次只取前 20 个 token

```python
for j in range(min(20, len(tokens))):   # 硬编码取前20个
    logprob_info = output.outputs[0].logprobs[j]
    ...
```

**原因**：前 20 个 token 最能反映模型对当前处境的犹豫程度。后面的 token 往往是前面决定的延续，熵的参考价值下降。

### 熵公式与归一化

```python
def _calc_entropy(self, logprobs):
    p_list = [math.exp(l) for l in logprobs]                  # log概率 → 概率
    entropy = -sum(p * l for p, l in zip(p_list, logprobs))   # H = -Σ p·logp
    return entropy

# 归一化
entropy_norm_factor = math.log(vocab_size)    # log(词表大小)
entropy = _calc_entropy(logprobs) / entropy_norm_factor   # 归一化到 0~1
```

- **标准信息熵公式**：`H = -Σ p·log(p)`
- **归一化**：除以 `log(词表大小)`，让熵落在 0~1 之间
  - 0 = 完全确定（只有一个候选 token）
  - 1 = 完全随机（所有 token 概率均等）
- **为什么归一化**：不同模型词表大小不同（3万 vs 15万），不归一化熵的绝对值没法跨模型比较

---

## 七、完整示例

### 设定

- Prompt: "法国现任总统的出生年份？"
- n=12, beam_size=2, branch_probability=0.5, entropy_weight=0.2

### Phase 1

```
Step 1: 生成50 token，取前20个算熵 → H_root = 0.8（开头很犹豫）
Step 2: 走完整工具流程，每步记熵 → H_high = 0.45（做着变确定了）
Step 3: entropy_diff = 0.8 - 0.45 = 0.35
        sigmoid(0.5×0.35) = 0.54
        initial_rollouts = int(12×0.54) + 1 = 7
        → 一开始分配 7 条
```

### Phase 2

```
开局：R1~R7 同时开始

第1轮：
  R1:  搜索法国总统 → 熵0.7（记为initial）→ 去搜索
  R2:  直接猜1977 → 结束
  R3:  搜索马克龙 → 熵0.5（记为initial）→ 去搜索
  R4:  搜索法国总统出生年份 → 去搜索
  R5:  直接猜1955 → 结束（答错）
  R6:  搜索法国总统 → 去搜索（和R1重复，命中去重缓存）
  R7:  Python计算 → 去算代码

  名额已用：7，剩余：5

第2轮：
  R1: 熵0.3（变确定了）→ delta=-0.4 → 不分叉
  R3: 熵0.9（更迷茫了）→ delta=+0.4 → 分叉！→ R3a, R3b
  R4: 熵0.4 → delta≈0 → 50%随机
  R6: 熵0.3 → 不分叉
  R7: 熵0.6 → delta≈0 → 50%随机

  名额：7+1=8，剩余：4
  consecutive_branches[R3] = 1

第3轮：
  R3a 想分叉 → penalty=0.95 → 概率降低5%
  ...

名额回收：
  R2、R5 已结束 → 从头补 R8、R9

最终：凑齐 12 条 → 送去打分
```

---

## 八、各种情况汇总

### 情况一：题目简单（模型一直确定）

```
Phase 1: H_root 低, H_high 低 → initial_rollouts 少（如4）
Phase 2: 每步熵都低 → delta≈0 → 分叉概率≈50%（基本随机）
         → 分叉少，多数一条路走到底
         → 12 条靠从头补新的独立 rollout 凑齐
```

### 情况二：开头难，做着变简单（最值得探索）

```
Phase 1: H_root 高, H_high 低 → entropy_diff 大 → initial_rollouts 多（如9）
Phase 2: 初始9条，剩3条名额
         → 开头熵高可能分叉，做着变确定后不分叉
         → 探索集中在前半段
```

### 情况三：开头简单，中途变难

```
Phase 1: H_root 低, H_high 高 → entropy_diff 负 → initial_rollouts 少（如4）
Phase 2: 初始4条，剩8条名额
         → 中途熵升高 → delta正 → 倾向分叉
         → 名额留给中途真正需要探索的地方
         → 连续分叉惩罚防止一步花光
```

### 情况四：一直很难（模型始终迷茫）

```
Phase 1: H_root 高, H_high 高 → entropy_diff≈0 → initial_rollouts 中等（≈7）
Phase 2: 每步熵都高 → delta≈0 → 分叉概率≈50%
         → 分叉也未必找到好答案
         → 连续分叉惩罚限制过度分叉
```

### 情况五：中途名额用完

```
Phase 2: 12 条在某步全用完 → remaining_slots=0 → 不再分叉
         → 这个 prompt 的所有活跃轨迹都结束了，但累计启动的轨迹数还没到 12，就从原始 prompt 重新启动一条新的。
         → 12 是硬预算，极端情况限制探索（有意权衡）

12是计算预算的硬约束。如果不设上限，高熵 prompt 可能无限分叉，导致：
显存爆炸（每条轨迹都要存 KV cache）
一个 prompt 占满整个 batch，其他 prompt 没资源
训练时间不可控
```

---

## 九、关于"12 条上限是否限制探索"的讨论

### 问题

> 如果熵预检测给少了初始条数，中途熵突然升高想分叉，但 12 条名额不够了，岂不是限制了探索？

### 回答

**确实存在这个限制，但是有意为之的 trade-off，设计上做了三层缓解：**

| 缓解机制 | 怎么做 |
|---------|--------|
| ① 熵预检测提前预判 | Phase 1 通过模拟完整工具流程，预判题目探索价值，给"值得探索的题"多分配初始条数 |
| ② 名额回收 | 已结束的 rollout 的名额不浪费，从头补新条 |
| ③ 连续分叉惩罚 | 让分支分散到不同步骤，而不是某一两步就把名额花光 |

**为什么必须设上限：** 12 条 × 每条 8K token × 多轮工具调用已经是巨大计算量（rollout 占训练 70-80% 时间）。不设上限会导致 rollout 膨胀，训练不可行。

**面试回答**：
> "12 条是计算预算的硬约束。熵预检测会提前预判题目的探索价值来分配初始条数，中途的熵感知分支在剩余名额内做局部探索，连续分支惩罚让名额分散使用。这确实是个 trade-off，我们选择了计算可控，因为不设上限 rollout 会膨胀导致训练不可行。"
初始条数不是简单地"越多越好"，它和中途分叉预算是此消彼长的关系。Phase 1 的熵差机制就是来判断这道题是"开头需要广度探索"还是"中途需要深度分叉"——熵差为正说明开头纠结后面想通，多给初始条数；熵差为负说明开头确定中途迷茫，少给初始条数、留预算给中途分叉。所以不是初始分配最重要，而是根据题目的不确定性分布，把有限的 12 条预算分配到最需要探索的阶段。

---

## 十、流程图总结

```
Phase 1: 熵预检测（可选）
  │
  ├─ Step1: 生成50 token，取前20个算 H_root（开头犹豫度）
  ├─ Step2: 走完整工具流程，每步记熵，算 H_high（过程平均犹豫度）
  └─ Step3: initial_rollouts = int(12 × sigmoid(0.5×(H_root-H_high))) + 1
            → 决定一开始几条（1~12）
  │
  ▼
Phase 2: 正式采样（12条预算）
  │
  ├─ 开局：同时启动 initial_rollouts 条
  │
  └─ 循环（直到12条用完或全部结束）：
       │
       ├─ 每条活跃 rollout 生成一段
       ├─ 取前20 token 算熵，更新 current_entropy_dict
       ├─ 遇到工具标签 → 执行工具 → 结果拼回（result_mask=0）
       │
       ├─ 熵感知分叉：
       │    entropy_delta = 当前熵 - 初始熵
       │    prob = random + 0.2 × delta
       │    prob × (1 - 0.05 × 连续分叉次数)   ← 连续惩罚
       │    prob > 0.5 → 分叉（复制一份走不同路）
       │    名额用完 → 不分叉
       │
       ├─ 名额回收：已结束 rollout 的名额 → 从头补新的
       │
       └─ 连续分叉计数更新：分了+1，没分归0
  │
  ▼
输出：最多12条 rollout → 送去打分（第②步 compute_reward）
```

---

## 十一、关键源码索引

| 内容 | 文件位置 |
|------|---------|
| 熵计算函数 `_calc_entropy` | `vllm_rollout_with_tools.py:185-190` |
| Phase 1 熵预检测 | `vllm_rollout_with_tools.py:192-551` |
| Phase 2 主循环熵记录 | `vllm_rollout_with_tools.py:706-729` |
| 熵感知分叉决策 | `vllm_rollout_with_tools.py:913-964` |
| 名额回收补充 | `vllm_rollout_with_tools.py:966-989` |
| 连续分叉惩罚更新 | `vllm_rollout_with_tools.py:1011-1022` |
| 两个熵字典初始化 | `vllm_rollout_with_tools.py:119` |
