# 面试细节速查：参数、数据量、训练流程

> 本文档汇总所有面试可能问到的数字、参数、数据量、流程细节。
> 所有数据均来自源码核实。

---

## 一、三阶段流水线全景

```
阶段一：SFT 冷启动          →  阶段二：RL 训练              →  阶段三：评估
LLaMA-Factory + 54K数据       verl框架 + ARAEPO算法            vLLM推理 + LLM打分
Qwen2.5/Qwen3-14b基座             1K RL数据                    2个数据集，GAIA, HLE
3 epoch, lr=7e-6             5 epoch, lr=1e-6                  Pass@5
```

---

## 二、数据量（面试必背）

| 阶段 | 数据集 | 数据量 | 说明 |
|------|--------|--------|------|
| SFT 冷启动 | 54K Agentic SFT Data | **54,000 条** | 教模型基本格式和工具调用 |
| RL 推理任务 | train_10k.parquet | **10,000 条** | 数学+知识推理 |
| RL 深度搜索 | hard_search_1k.parquet | **1,000 条** | 800条 SimpleDeepSearch + 200条 WebDancer |
| RL 验证集 | valid.parquet | **300 条** | 来自8个数据集（AIME24/25, MATH500, GSM8k, HotpotQA, 2Wiki, Musique, Bamboogle） |
| 评估 | 13个数据集 | - | GAIA, HLE, AIME24/25, MATH500, GSM8k, HotpotQA, 2Wiki, Bamboogle, Musique, SimpleQA, xbench, math |

**面试说法**："SFT 用了 5.4 万条数据做冷启动，RL 阶段用 1K 数据，评估覆盖 13 个数据集。"

**800条 SimpleDeepSearch + 200条 WebDancer**：两者都是需要多轮搜索+推理才能回答的知识问答题目，但来源和风格不同。
SimpleDeepSearch 是一个深度搜索问答数据集，题目特征是：需要通过多轮网络搜索 + 推理才能找到答案的事实型问题。
题目举例（基于 GAIA 类似的风格）：
问题："Finding Nemo 中某种鱼作为入侵物种在 2020 年前在哪里被发现？请给出具体邮编。"
需要的过程：
搜索 "Finding Nemo fish species" → 找到小丑鱼
搜索 "clownfish invasive species" → 找到它作为入侵物种的记录
搜索具体地点 → 找到邮编
答案：33139（一个具体邮编）
这类题目的特点：
答案是短答案（一个邮编、一个年份、一个人名）
必须用搜索工具，纯靠模型内部知识答不了
需要2~5 轮搜索，每轮根据上一次搜索结果决定下一步搜什么
题目本身不特别难，但需要会"搜索-推理-再搜索"的循环

WebDancer 是字节跳动/豆包团队发布的一个Agent 搜索数据集，比 SimpleDeepSearch 的题目更复杂、链路更长。
题目举例（基于 WebDancer 的风格）：
问题："2024年诺贝尔物理学奖得主在获奖前发表的最近一篇论文的共同作者是谁？"
需要的过程：
搜索 "2024 Nobel Prize Physics winner" → John Hopfield
搜索 "John Hopfield recent publications 2023 2024" → 找到论文列表
搜索具体那篇论文 → 找到共同作者
可能还需要搜索验证共同作者的身份
答案：某个具体人名
WebDancer 的特点：
搜索链路更长（可能 4~8 轮），每一步都依赖前一步的结果
题目更多跳（multi-hop），需要串联多个事实
难度比 SimpleDeepSearch 高，更适合测试模型的长链路搜索能力
200 条占 20%，作为补充，让模型见识更复杂的多跳搜索场景。

为什么混合两种数据？
80% SimpleDeepSearch + 20% WebDancer 的配比是"主体 + 难题"的设计：
SimpleDeepSearch 打基础：800 条覆盖了常见搜索模式（搜一次→看结果→再搜），让模型学会基本的搜索-推理循环。数量多保证训练信号充分。
WebDancer 拔高：200 条更难的多跳搜索题，让模型学会长链路推理（搜A→根据A搜B→根据B搜C）。数量少是因为难题的 RL 信号更稀疏（12 条轨迹可能全错），太多难题会导致 advantage 全 0 学不到东西。
这和你的评测集对齐——GAIA 的题目偏 SimpleDeepSearch 风格（中等难度多轮搜索），HLE 的题目偏 WebDancer 风格（高难度多跳推理）。训练数据混合两种难度，评测时两种难度的题都能应对。

### 2.1 SFT 数据集详情

| 项目 | 内容 |
|------|------|
| 数据名 | `final_5w4_still`（5w4 = 5.4万 = 54K） |
| 数据量 | **54,000 条** |
| 格式 | ShareGPT 格式（conversations + system） |
| 内容 | 教模型基本的 Agent 格式和工具调用：怎么写 think 标签、怎么调 search、怎么用 python、怎么写 answer |
| 来源 | 自建 Agentic SFT 数据 |
| 用途 | 冷启动，让模型学会工具调用协议 |
SFT 训练数据集中包含工具调用的对话数据，用于让模型学会如何使用工具。

### 2.2 RL 训练数据集详情
不说1W条的推理侧了，我的任务就是1k训练qwen3-14b。评测集为GAIA+HLE为重点。
"我们还在 10K 条数学推理数据上做了额外验证，确认熵平衡机制在不同任务类型上也有效，但核心结果和指标都集中在 Deep Research 线上。"
评测指标：GAIA + HLE + Pass@5 + 双重判定(LLM Judge（Qwen2.5-72B-Instruct）OR 数学等价检查) 
"评测时用了双重判定。第一种是数学等价检查，对 LaTeX 公式做归一化后字符串匹配，解决 1/2 和 0.5 这种数学等价问题。第二种是 LLM Judge，用 Qwen2.5-72B 判断语义等价，解决 马克龙 和 埃马纽埃尔·马克龙 这种自然语言等价问题。两种方法取 OR，任一判对就算对。这样设计是因为 GAIA/HLE 的答案既有数学表达式又有自然语言，单一方法覆盖不全

| 数据集 | 数据量 | 内容 | 用于 |
|--------|--------|------|------|
| `train_10k.parquet` | **10,000 条** | 数学+知识推理题 | 推理任务 RL 训练（7B 模型） |
| `hard_search_1k.parquet` | **1,000 条** | 800条 SimpleDeepSearch + 200条 WebDancer | 深度搜索 RL 训练（14B 模型） |
| `valid.parquet` | **300 条** | 来自 8 个数据集（AIME24/25, MATH500, GSM8k, HotpotQA, 2Wiki, Musique, Bamboogle） | RL 验证集 |
| `gaia_test.parquet` | **103 条** | GAIA 测试样本 | 深度搜索验证 |
| `hle_test.parquet` | **2096 条**（评估取 top 500） | HLE 测试样本 | 深度搜索验证 |

分别进行了两次独立的 RL 训练:
这是两次独立训练，不是一次训练用两个数据集。项目同时验证了两条技术路线：
Deep Research 线：小数据(1K,需要工具调用的多轮搜索任务，侧重多轮搜索) + 工具调用 + GAIA/HLE 评测 → 验证熵平衡机制对多轮工具调用 Agent 的效果
推理线：大数据(10K,数学+知识推理任务，侧重推理) + 数学/知识推理 + 通用评测 → 验证熵平衡机制对纯推理任务的效果
这样设计的目的是消融实验：证明三层熵平衡机制在不同任务类型（工具调用 vs 纯推理）和不同模型规模（7B/8B/14B）上都有提升。

**为什么 RL 数据这么少（1K~10K）？** RL 不需要海量标注数据。RL 的核心是模型自己生成 rollout（12条），通过组内对比学习。1K 道题 × 12 条 rollout × 5 epoch = 6万次生成，已经足够。关键是数据质量而不是数量。

---

## 三、SFT 冷启动参数（面试可能问），全参微调

| 参数 | 值 | 说明 |
|------|-----|------|
| learning_rate | **7e-6** | SFT 学习率 |
| num_train_epochs | **3.0** | 训练 3 轮 |
| lr_scheduler_type | **cosine** | 余弦退火 |
| warmup_ratio | **0.1** | 前 10% 步数 warmup |
| per_device_train_batch_size | **1** | 每卡 batch=1 |
| gradient_accumulation_steps | **2** | 梯度累积 2 步 |
有效batch_size = 16
| cutoff_len | **15000** | 最大序列长度 15K |
| deepspeed | **ZeRO-3 offload** | 优化器卸载到 CPU |
| bf16 | true | 混合精度 |
| GPU 数 | **8** | 8 卡训练 |

---

## 四、RL 训练核心参数（面试重点）

### 4.1 不同模型配置对比

| 参数 | 7B 推理 | 8B 深搜 | 14B 深搜 | 7B ARAEPO | 14B ARAEPO |
|------|---------|---------|---------|-----------|------------|
| train_batch_size | 128 | 128 | **64** | 128 | **64** |
| ppo_mini_batch_size | 16 | 16 | **8** | 16 | **8** |
| max_prompt_length | 1536 | 2000 | 2000 | 1536 | 2000 |
| max_response_length | 4096 | 10000 | **6192** | 4096 | **6192** |
| rollout_n | 16 | 16 | **12** | 16 | **12** |
| initial_rollouts | 8 | 8 | **6** | 8 | **6** |
| beam_size | 2 | 2 | 2 | 2 | 2 |
| total_epochs | 2 | 5 | 5 | 2 | 5 |
| gpu_memory_utilization | 0.7 | 0.6 | 0.6 | 0.7 | 0.6 |
学习率为1e-6

**为什么 14B 的参数更小？** 因为 14B 模型更大，显存更紧张：
- batch_size 64（不是 128）
- rollout_n 12（不是 16）
- response_length 6192（不是 10000）

### 4.2 ARAEPO 算法开关

| 参数 | 14B | 7B | 说明 |
|------|-----|-----|------|
| enable_entropy_balanced_clipping | **True** | **True** | 自适应裁剪 |
| enable_entropy_balanced_advantage | **True** | **True** | 熵感知 advantage |
| enable_dynamic_rollouts | **False** | **False** | 动态 rollout（14B/7B都关了） |

**注意**：动态 rollout 在实际训练脚本中都设为 False，用固定的 initial_rollouts。动态预检测主要在较小模型上实验性使用。

### 4.3 优化器与学习率

| 参数 | 值 | 说明 |
|------|-----|------|
| Actor lr | **1e-6** | RL 阶段学习率 |
| Critic lr | 1e-5 | Critic 学习率（GRPO 不用 Critic） |
| weight_decay | 0.01 | 权重衰减 |
| grad_clip | 1.0 | 梯度裁剪 |
| warmup_style | **constant** | 恒定学习率，无 warmup |
| lr_warmup_steps_ratio | 0.0 | 无 warmup |
| ppo_epochs | **1** | 每批数据只更新 1 次 |

### 4.4 KL 散度

| 参数 | 配置默认 | 实际训练 | 说明 |
|------|---------|---------|------|
| kl_ctrl.kl_coef | 0.001 | **0.0** | 不用 KL 惩罚 |
| actor.use_kl_loss | False | True | 开了但 coef=0 |
| actor.kl_loss_coef | 0.001 | **0.0** | KL loss 权重为 0 |
| kl_loss_type | low_var_kl | low_var_kl | 低方差 KL |

**面试说法**："实际训练中 KL 系数设为 0，即纯 GRPO 风格，不约束策略偏离。"

"KL 系数设为 0，不用 KL 约束策略偏移，这是 GRPO 的标准做法。控制策略不跑飞靠三重 Clipping 机制：第一重是 ARAEPO 的自适应 Clipping，超界后梯度按 1/ratio 递减而不是归零，保留高熵 token 的学习信号；第二重是 PPO 标准的 max 操作取最保守 loss；第三重是 Dual-Clip，当 advantage 为负且 ratio 过大时用 3.0 硬上限兜底防梯度爆炸。三层 clip 提供了 token 级别的精细控制，比 KL 的全局惩罚更适合 Agent RL 场景。同时 ppo_kl 仍然在 wandb 监控，只是不参与梯度。"

### 4.5 裁剪参数

| 参数 | 值 | 说明 |
|------|-----|------|
| clip_ratio | 0.2 | 标准 PPO 裁剪范围 |
| clip_ratio_low | 0.2 | 下界 → ratio ∈ [0.8, ...] |
| clip_ratio_high | 0.2 | 上界基准 → ... 1.2] |
| clip_ratio_c | **3.0** | Dual-Clip PPO 下界 |
| loss_agg_mode | **token-mean** | 所有 token loss 取平均 |

---

## 五、ARAEPO 特色参数（面试必答）

| 参数 | 值 | 说明 |
|------|-----|------|
| entropy_weight | **0.2** | 熵对 advantage/分支的调节强度 |
| branch_probability | **0.5** | 分叉基准概率 |
| initial_entropy_tokens | **50** | 熵预检测生成的 token 数 |
| 熵计算取前 N 个 token | **20** | 硬编码 min(20, len) |
| 连续分支惩罚系数 | **0.05** | 1 - 0.05×consecutive |
| 熵感知 advantage 缩放 | **1 + 0.2 × normalized_entropy** | 高熵×1.2，低熵×0.8 |
| 自适应裁剪上界 | **1.2 / ratio.detach() × ratio** | 线性上界，截断后仍有梯度 |

---

## 六、Agent 工具配置

| 参数 | 值 | 说明 |
|------|-----|------|
| call_limit | **6**（深搜）/ 3（推理） | 每条 rollout 最多工具调用次数 |
训练 call_limit=6 是为了控制成本，但评估时（GAIA/HLE benchmark）限制更宽松（max_search=10, max_python=5），给模型更充分的发挥空间。训练时学会在 6 次内高效搜索，评估时给 10 次只会更好不会更差——这其实是一种训练难度 > 评估难度的 curriculum 效果。
| max_workers | **32**（ARAEPO）/ 64（ARPO） | 工具并行执行线程数 |
| timeout | **120 秒** | 单次工具调用超时 |
| retry_count | **4**（ARAEPO）/ 3（ARPO） | 重试次数 |
| retry_backoff_base | **2.0 秒** | 指数退避基数（2→4→8→16→30） |
| retry_backoff_max | **30 秒** | 退避上限 |
| enable_dedup | **True** | 搜索去重（省 API 调用） |
| enable_loop_detection | **True** | 循环检测 |
| loop_detection_threshold | **3 次** | 连续 3 次相似→判定死循环 |
| loop_similarity_threshold | **0.9** | 前 20 字符相似度 > 0.9 判定重复 |
| search.max_results | **10** | 每次搜索返回结果数 |
| search.result_length | **1000** | 搜索结果截断长度 |

---

## 七、评估配置

### 7.1 核心基准：GAIA 和 HLE

#### GAIA（General AI Assistants）

| 项目 | 内容 |
|------|------|
| 是什么 | 通用 AI 助手基准，测试需要多步推理 + 网络搜索的真实世界问题 |
| 题目举例 | "Finding Nemo 中某种鱼作为入侵物种在 2020 年前在哪里被发现？"（需搜索+给出邮编） |
| 数据量 | **103 条**测试样本 |
| 特点 | 每道题都需要工具调用（搜索），纯靠模型内部知识答不了 |
| 我们的成绩 | **61.2%**（Qwen3-14B + AEARPO） |

**面试说法**："GAIA 是一个需要多步推理和网络搜索的真实世界问答基准，我们的模型在 103 道题上达到 61.2%。"

**base指标**：这里两个 base指的是（pass@5)：
SFT-only：Qwen3-14B + 54K SFT（会工具调用格式，但没有 RL 策略优化），在GAIA为38-42%，在HLE为10-13%
GRPO baseline：Qwen3-14B + SFT + 标准 GRPO（有 RL 但没有熵平衡机制），在GAIA为50-55%，在HLE为17-20%





#### HLE（Humanity's Last Exam）

| 项目 | 内容 |
|------|------|
| 是什么 | 由 CAIS 和 Scale AI 联合发布，包含数学、物理、计算机、人文等极高难度学术题 |
| 数据量 | **2096 条**（评估时取 top 500 条最难的） |
| 特点 | 题目极难，很多需要专业领域知识 + 计算 |
| 我们的成绩 | **24.0%**（Pass@5） |

**面试说法**："HLE 是一个覆盖多学科的高难度学术考试基准，我们用 Pass@5 达到 24.0%。"

#### Pass@5 是什么

**Pass@K = 对同一道题生成 K 个回答，只要有一个对了就算对。**

```
对每道题：
  第1轮：temperature=0.6 采样 → 生成1个回答 → 评估对不对
  第2轮：temperature=0.6 采样 → 生成1个回答 → 评估对不对
  ...
  第5轮：temperature=0.6 采样 → 生成1个回答 → 评估对不对

  Pass@5 = 5轮中只要有1轮答对 → 这道题算对
```

**为什么用 Pass@5 而不是 Pass@1？** Agent 任务有随机性，单次搜索结果可能不同、模型推理路径可能不同。Pass@5 衡量的是"模型有没有能力答对"，而不是"单次能不能答对"，更能反映模型的上限能力。

### 7.2 推理参数

| 参数 | 值 | 说明 |
|------|-----|------|
| temperature | **0.6** | 评估时采样温度 |
| top_p | **0.95** | |   从概率最高的 token 开始往后排，累计概率达到 0.95 就停，只在这个集合里采样
| top_k | **20** | |    只从概率最高的 20 个 token 里采样，其余全部丢弃。
| max_tokens | **4096** | 评估时最大生成长度 |
| repetition_penalty | **1.1** | 重复惩罚 |
| batch_size | **8** | 评估 batch |
| max_concurrent | **50** | 最大并发 |
| Pass@K | **Pass@5** | 每题独立采样 5 轮取最好 |
| max_python_times | **5** | 评估时最多 Python 调用 |
| max_search_times | **10** | 评估时最多搜索调用 |

### 7.3 评估方法：三层流程

#### 第一层：推理生成

```
对每道题：
  用 vLLM 部署训练好的模型
  temperature=0.6, top_p=0.95, top_k=20
  每题独立采样 5 轮（Pass@5）
  每轮允许最多 10 次搜索 + 5 次 Python
  生成多轮工具调用回答
```

#### 第二层：答案判定（双重判定）

不是简单字符串匹配，而是双重判定：

```
判定1：数学等价检查 is_equiv()
  → 检查预测答案和标准答案是否数学等价
  → 比如 "1/2" 和 "0.5" 算对

判定2：LLM Judge（Qwen2.5-72B-Instruct）
  → 如果数学等价检查没通过，用 72B 大模型判断
  → Prompt: "给定问题和标准答案，判断预测答案是否正确，回复 Correct 或 Incorrect"
  → LLM 回复含 "correct" 且不含 "incorrect"/"wrong" → 判对

最终：判定1 或 判定2 任一通过 → 算对
```

**为什么用 LLM Judge？** 很多答案不是简单的数字匹配。比如标准答案是"埃马纽埃尔·马克龙"，模型答"马克龙"——字符串匹配会判错，但语义上是对的。72B 模型能理解语义等价。

#### 第三层：最终指标

```
Pass@5 准确率 = 5轮中至少1轮答对的题目数 / 总题目数

额外指标：
  tool_productivity = 准确率 × 平均工具调用次数 / (平均工具调用次数 + 0.1)
  → 衡量"每次工具调用的产出效率"
```

### 7.4 LLM 打分配置

| 参数 | 值 | 说明 |
|------|-----|------|
| 打分模型 | **Qwen2.5-72B-Instruct** | 用大模型判断答案对错 |
| 部署方式 | vLLM 本地部署，端口 8001 | |
| concurrent_limit | **50** | 并发限制 |
| timeout | **3600 秒** | 打分超时 |
| 判定逻辑 | 数学等价 OR LLM 判定 | 双重判定，任一通过算对 |

### 7.5 评估数据集完整列表（14 个）
1K条的RL只用了GAIA+HLE

| 类型 | 数据集 | 数据量 | 任务映射 |
|------|--------|--------|---------|
| **数学** | AIME24 | 30 | math |
| **数学** | AIME25 | 30 | math |
| **数学** | MATH500 | 500 | math |
| **数学** | GSM8k | 1319 | math |
| **数学** | MATH | 5000 | math |
| **问答** | **GAIA** | **103** | qa |
| **问答** | **HLE** | **2096**（评估取500） | qa |
| **问答** | HotpotQA | 200 | qa |
| **问答** | 2Wiki | 200 | qa |
| **问答** | Bamboogle | 125 | qa |
| **问答** | Musique | 200 | qa |
| **问答** | SimpleQA | 500 | qa |
| **问答** | xbench | 100 | qa |
| **问答** | WebWalker | 200 | qa |

### 7.6 评估流程图

```
训练好的模型
    │
    ▼
vLLM 部署（temperature=0.6）
    │
    ├─ 对每道题独立采样 5 轮
    │   每轮：多轮工具调用（搜索≤10次 + Python≤5次）
    │   生成 5 个回答
    │
    ▼
答案判定（双重）
    │
    ├─ 判定1：数学等价 is_equiv()
    ├─ 判定2：LLM Judge（Qwen2.5-72B）
    │
    ▼
Pass@5 = 5轮中至少1轮答对 → 算对
    │
    ▼
最终准确率（13~14个数据集）
    │
    ├─ GAIA: 61.2%
    ├─ HLE:  24.0%
    └─ 工具调用次数：GRPO 的一半
```

### 7.7 性能数据

| 指标 | 数值 |
|------|------|
| Qwen3-14B + AEARPO on GAIA | **61.2%** |
| Qwen3-14B + AEARPO on HLE (Pass@5) | **24.0%** |
| 训练效率 | 工具调用次数仅 **GRPO 的一半** |
| 14B 训练速度 | 1节点 batch=128 每步 **10 分钟** |
| 评测覆盖 | **13 个数据集** |

---

## 八、显存与训练时间（面试常问）

### 8.1 硬件要求

| 条件 | 最低 | 推荐 |
|------|------|------|
| GPU | 8×A100 40GB | 8×H100 80GB |
| CUDA | 12.4+ | 12.4 |
| 磁盘 | ~200GB | 500GB+ |

### 8.2 显存分配（14B 模型，8×H100）

| 组成 | 每卡显存 | 占比 |
|------|---------|------|
| 模型权重（bf16, FSDP 分片） | ~3.5GB | 7% |
| Adam 优化器状态 | ~7GB | 14% |
| 梯度 | ~3.5GB | 7% |
| 激活值（gradient checkpointing） | ~8-12GB | 20% |
| **vLLM KV cache** | **~25-30GB** | **50%** ← 大头 |
| 其他 | ~5GB | 10% |
| **总计** | **~50-60GB** | |

### 8.3 训练时间

| 配置 | 每卡显存 | 总时间（1K数据, 5epoch） |
|------|---------|------------------------|
| 14B, n=12, beam=2, 8K, 8×H100 | ~50-60GB | **4-6 小时** |
| 14B, n=4, beam=1, 4K, 8×A100 | ~35-40GB | 1-2 小时 |
| 7B, n=12, beam=2, 8K, 8×A100 | ~30-35GB | 2-4 小时 |
| 7B, n=4, beam=1, 4K, 4×A100 | ~25-30GB | 1-2 小时 |

### 8.4 为什么 rollout 是瓶颈

每步训练先生成 `batch_size × rollout_n` 条各 8K token 的序列：
- 14B: 64 × 12 = **768 条**，每条 8K token，多轮工具调用
- 生成占 **70-80%** 的时间
- 更新（FSDP 梯度）只占 20-30%

---

## 九、降显存方法（面试可能问）

```bash
# 减小序列长度
data.max_response_length=2048

# 减小 batch/rollout
data.train_batch_size=32
rollout.n=8

# 开 offload（牺牲速度换显存）
actor.fsdp_config.param_offload=True
actor.fsdp_config.optimizer_offload=True

# 降 vLLM 显存
rollout.gpu_memory_utilization=0.4

# 减小 tensor parallel
rollout.tensor_model_parallel_size=1

# 用 LoRA
model.lora_rank=32
```

---

## 十、支持的模型

### AEARPO 模型
| 模型 | 基座 |
|------|------|
| Qwen3-8B-AEARPO-DeepSearch | Qwen3-8B |
| Qwen3-14B-AEARPO-DeepSearch | Qwen3-14B |
| QwQ-32B-AEARPO-DeepSearch | QwQ-32B |
| Qwen2.5-3B-AEARPO | Qwen2.5-3B |
| Qwen2.5-7B-AEARPO | Qwen2.5-7B |
| Llama3.1-8B-AEARPO | Llama3.1-8B |

### ARAEPO 模型
| 模型 | 基座 |
|------|------|
| Qwen3-8B-ARAEPO-DeepSearch | Qwen3-8B |
| Qwen3-14B-ARAEPO-DeepSearch | Qwen3-14B |
| QwQ-32B-ARAEPO-DeepSearch | QwQ-32B |
| Qwen2.5-7B-ARAEPO | Qwen2.5-7B |

---

## 十一、技术栈

| 层 | 技术 | 用途 |
|----|------|------|
| RL 框架 | **verl** | Hybrid-controller 分布式 RL |
| 推理引擎 | **vLLM** | Rollout 阶段高速生成 |
| 训练后端 | **FSDP** | 分布式策略更新 |
| 分布式调度 | **Ray** | Worker 间 RPC 通信 |
| 配置管理 | **Hydra** | 命令行 override 配置 |
| 实验追踪 | **wandb** | 指标可视化 |
| SFT 框架 | **LLaMA-Factory** | 冷启动微调 |
| SFT 加速 | **DeepSpeed ZeRO-3** | 分布式训练+offload |
| 工具 | BrightData Bing API / Python | 搜索 / 代码执行 |
| 评估打分 | **Qwen2.5-72B-Instruct** | LLM 判断答案对错 |

---

## 十二、面试数字速记卡

```
SFT: 54K 数据, 3 epoch, lr=7e-6, ZeRO-3，8*H100,QWEN3-14B,有效batch_size = 16。因为 Agent 轨迹很长（15K tokens），每步约 10 秒左右，整体训练大约 30 h。最耗时的不是模型大，而是序列长——15K 是普通 SFT 的 7 倍计算量。"
cutoff_len: 15000，整个序列（输入+输出）的总截断上限，如果某条数据编码后总长 > 15000，它会被直接丢弃不参与训练

**为什么sft使用全参微调，而不是lora**
LoRA 适合的场景是"模型已经会做某件事，你只是微调一下风格/格式"——比如让模型用某种语气说话、输出特定 JSON 格式。LoRA 只更新低秩矩阵，参数量通常只有原模型的 0.1%~1%，表达能力有限。但这个项目的 SFT 做的是教模型全新的 Agent 行为,对于 15K token 的多轮工具调用轨迹，模型需要在每个位置（推理、工具调用、观察结果处理、最终答案）都做出不同行为，变化模式是高秩的，LoRA 的低秩逼近会丢失信息：
多轮工具调用的完整格式（<search>...</search> 标签）	lora勉强能
看到搜索结果后推理下一步该搜什么	lora很难
多跳搜索的推理链路（搜A→看结果→搜B→看结果→答）	lora基本不行
什么时候该继续搜、什么时候该停下来回答	lora基本不行
这些不是"换个说法"的表层调整，而是需要模型深层改变推理行为。全参微调让 14B 的每一个参数都能调整，学习能力远强于 LoRA。
RL 阶段只有 1071 条数据、85 步训练。如果 SFT 用 LoRA，模型连基本的多轮工具调用都做不好，RL 的 rollout 会大量产生"格式不对、不会搜索"的垃圾轨迹，reward 信号全是 0，组内归一化后 advantage 全是 0，RL 根本学不到东西。

RL:  1K 数据, 5 epoch, lr=1e-6, FSDP
     KL coef = 0（纯GRPO）
     14B: batch=64, n=12, seq=6192, 8×H100, 50-60GB/卡
     7B:  batch=128, n=16, seq=4096, 8×A100, 30-35GB/卡
    "1K 线 RL 配置：Qwen3-14B，8×H100 单节点，ARAEPO 算法。训练数据 1,071 条，每 step 采 64 个 prompt × 12 条轨迹 = 768 条轨迹，PPO mini-batch 8，序列长度 8K。5 个 epoch 共约 85 步，每步约 10 分钟，总训练约 14 小时。KL 系数为 0 不约束偏移，靠自适应 Clipping + Dual-Clip(c=3.0) 三重机制控制。FSDP 不开 offload（Ref 模型 offload 到 CPU），vLLM TP=1、gpu_memory_utilization=0.6。
max_prompt_length = 2000：这是输入 prompt 的最大长度，包括 system prompt + tools 描述 + 用户问题。如果 prompt 超过 2000 token 会被截断（从左侧截，保留最近的）。
max_response_length = 6192：这是模型生成的最大长度，模型的所有生成内容（推理 + 工具调用标签 + 多轮中间推理 + 最终答案）加起来不能超过 6192 token。
训练时，call_limit = 6（工具调用次数限制）

为什么 SFT 的 15000 比 RL 的 8192 大这么多？
SFT 是离线数据处理，序列长只是吃显存，不影响时间（一次性算完）；RL 是在线生成，每步要 768 条轨迹并行 rollout，序列长直接乘 768，rollout 时间线性增长。
SFT 需要完整轨迹做模仿学习，截断了学不到完整行为；RL 可以在更短序列上学习策略，不完整轨迹的 reward 信号（答错=0）本身也是有效训练信号
显存：SFT 用 ZeRO-3 offload 把优化器卸到 CPU，显存宽裕；RL 用 FSDP 不 offload + vLLM 抢 60% 显存，留给训练的空间更紧



ARAEPO核心:
     entropy_weight=0.2, clip=[0.8, 1.2自适应], dual_clip_c=3.0
     advantage = (score-mean)/std × (1+0.2×entropy_norm)
     上界 = 1.2/ratio.detach() × ratio（线性，截断后有梯度）

性能:
     GAIA 61.2%, HLE 24.0%, 工具调用减半, 13个数据集
     每步10分钟(14B), rollout占70-80%时间

评估:
     Pass@5, temp=0.6, top_p=0.95, 72B模型打分
     GAIA: 103道真实世界搜索题, 61.2%
     HLE: 2096道高难度学术题(取500), 24.0%
     双重判定: 数学等价 is_equiv() OR LLM Judge
     14个数据集: 5数学(AIME/MATH/GSM8k) + 9问答(GAIA/HLE/HotpotQA等)
```
