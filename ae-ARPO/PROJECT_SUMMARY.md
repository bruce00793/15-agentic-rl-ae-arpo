# AEARPO 项目结构总结

## 项目概述

**AEARPO** (Agentic Entropy-Balanced Reinforcement Optimization) 是一个基于强化学习的 LLM Agent 训练框架，包含两个核心算法：

- **AEARPO** (Agentic Entropy-Balanced Reinforcement Optimization)
- **ARAEPO** (Agentic Entropy-Balanced Policy Optimization)

## 目录结构

```
ae-ARPO/
├── ARAEPO/                    # ARAEPO 算法实现
│   └── verl_araepo_entropy/   # 基于 verl 框架的 ARAEPO
│       ├── verl/             # verl 核心模块
│       │   ├── models/       # 模型支持 (Qwen, Llama, VLMs)
│       │   ├── single_controller/  # 单控制器
│       │   ├── workers/     # 工作节点
│       │   ├── tools/       # Agent 工具 (search, python, sandbox)
│       │   └── third_party/ # 第三方集成 (vLLM, SGLang)
│       └── recipe/          # ARAEPO 训练配方
│
├── AEARPO/                  # AEARPO 算法实现
│   └── verl_arpo_entropy/   # 基于 verl 框架的 AEARPO
│       └── (similar structure to ARAEPO)
│
├── LLaMA-Factory/          # SFT 微调框架
│   └── aearpo_train_sft/      # AEARPO SFT 训练配置
│
├── evaluation/              # 评估流程
│   ├── vllm_scripts/        # vLLM 推理服务
│   └── src/                # 评估源代码
│
└── assets/                 # 项目资源
```

### AEARPO (Agentic Entropy-Balanced Reinforcement Optimization)

**核心思想**: 鼓励策略模型在高熵工具调用轮次中自适应地进行分支采样

**关键机制**:
- Branch Sampling (分支采样)
- Tool-call entropy monitoring
- Adaptive branching probability

### ARAEPO (Agentic Entropy-Balanced Policy Optimization)

**核心思想**: 在 rollout 和 policy update 两个阶段都平衡熵

**关键机制**:
1. **Dynamic Entropy-Balanced Rollout Mechanism**
   - 通过熵预监测自适应分配全局和分支采样预算
   - 对连续高熵工具调用步骤施加分支惩罚

2. **Entropy-Balanced Policy Optimization**
   - 在高熵裁剪项中插入 stop-gradient 操作
   - Entropy Clipping-Balanced Mechanism
   - Entropy-aware Advantage Estimation

## 训练流程

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│   Cold-Start│    │  RL Training│    │ Evaluation  │
│   SFT (可选)│    │  AEARPO/ARAEPO │    │             │
└─────────────┘    └─────────────┘    └─────────────┘
      │                   │                   │
      ▼                   ▼                   ▼
┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│ LLaMA-Fac- │    │   Rollout   │    │  vLLM Inf.  │
│   tory     │    │   + Tools   │    │   Service   │
└─────────────┘    └─────────────┘    └─────────────┘
                        │
                        ▼
                 ┌─────────────┐
                 │Policy Update│
                 │  (GRPO/PPO) │
                 └─────────────┘
```

### 1. verl 框架 (/verl)

**核心特性**:
- Hybrid-controller 编程模型
- 灵活的设备映射
- 高效的 actor model resharding (3D-HybridEngine)

**支持的算法**:
- PPO, GRPO, SPPO, DAPO, REINFORCE++, RLOO, PRIME

**支持的训练后端**:
- FSDP / FSDP2
- Megatron-LM

**支持的推理引擎**:
- vLLM
- SGLang
- HuggingFace Transformers

### 2. 工具 (Tools)

| 工具 | 功能 |
|------|------|
| Search Tool | Bing 搜索 (Bright Data API) |
| Python Tool | Python 代码执行 |
| Sandbox Tool | 沙盒执行环境 |

### 3. 支持的模型

- **Qwen**: Qwen2.5, Qwen3 (3B, 7B, 8B, 14B, 32B)
- **Llama**: Llama3.1 (8B)
- **VLMs**: Qwen2.5-VL, Kimi-VL

### 4. 数据集

| 数据集 | 用途 |
|--------|------|
| AEARPO-SFT-54K | 54K Agentic SFT 数据 |
| AEARPO-RL-Reasoning-10K | 10K 推理 RL 数据 |
| AEARPO-RL-DeepSearch-1K | 1K 深度搜索 RL 数据 |

### 5. 评估基准

| 基准 | 说明 |
|------|------|
| GAIA | General AI Assistants |
| HLE | Humanity's Last Exam |
| AIME | 数学竞赛 |
| MATH500 | 数学基准 |
| GPQA | 科学问题 |

## 性能亮点

- **Qwen3-14B + AEARPO**: GAIA 61.2%, HLE 24.0% (Pass@5)
- **训练效率**: 仅需约一半的工具调用次数 (vs GRPO)
- **Qwen3-14B 训练**: 1 节点 batch size 128 每步仅需 10 分钟
- **动态缓存机制**: 实时保存工具调用结果

## 技术栈

| 组件 | 技术 |
|------|------|
| RL 框架 | verl |
| 推理引擎 | vLLM, SGLang |
| 训练后端 | FSDP2, Megatron-LM |
| 分布式 | Ray |
| 工具调用 | Bright Data Search API |
| 评估 | 自定义评估流程 |

## 相关项目

- **Tool-Star**: 端到端 TIR 后训练框架
- **DeepAgent**: 基于记忆折叠机制的深度推理 Agent

## 交互式图谱

打开 `interactive_graph.html` 可视化查看项目结构和组件关系。
