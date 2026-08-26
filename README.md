# agentic-rl-central-dispatcher

基于 **Agentic RL（GRPO）** 的网约车动态调度系统 —— 单 LLM Central Dispatcher 范式（项目二）。

让 Qwen3-4B-Instruct-2507 作为中央调度器：观测全局状态（车辆位置、订单队列）的
自然语言描述，输出 JSON 调度指令（接单 / 空驶 / 等待），在轻量仿真环境中通过
GRPO 试错学习动态调度策略。

> 对应计划文档：`../project2_agentic_rl_central_dispatcher.md`
> 开发全过程实录（设计决策 / 报错 / 调试）：[`docs/DEVLOG.md`](docs/DEVLOG.md)
> 服务器执行手册（开训照着敲）：[`docs/server_runbook.md`](docs/server_runbook.md)

---

## 1. Pipeline 总览

```
┌────────────── 数据层 ──────────────┐
│ NYC TLC 2024-01 (Top10 热点 zone)   │
│ → 泊松到达率 λ(zone,hour)           │
│ → OD 行程时长中位数 → 距离矩阵(min)  │
│ → OD 中位数费用矩阵                  │
└──────────────┬─────────────────────┘
               ▼
┌── LightDispatchEnv ────────────────┐   ┌── SFT 冷启动 ──────────┐
│ 10 zones × 5 车 × 60 步             │   │ Greedy 轨迹 50 条       │
│ 状态文本化 ← 观测马尔可夫性          │──▶│ (system,obs)→action     │
│ 动作 JSON 化 + 两阶段提交校验        │   │ ≈3000 条单轮样本        │
└──────────────┬─────────────────────┘   └───────────┬─────────────┘
               ▼                                      ▼
┌── GRPO 强化 (TRL 主/verl 备) ───────────────────────────────────┐
│ rollout: LLM 出第一步动作 + Greedy 补齐 episode                   │
│ reward: 收入.35+等待罚.25+空驶.20+完成率.15+超时罚.05             │
│         非法JSON -1.0 / 漏车 -0.05·n                             │
└──────────────┬──────────────────────────────────────────────────┘
               ▼
评估: 六指标 vs Greedy/Random/Fixed-Zone 三基线
      + 需求冲击鲁棒性测试 + 可视化(热力图/reward曲线)
```

## 2. 目录结构

```
├── configs/            集中配置（环境规模/LoRA超参/reward权重与归一化常数）
├── data/               preprocess_nyc.py（真实数据→仿真参数）+ SFT 数据构建
├── env/                LightDispatchEnv：纯 Python 仿真，独立 RNG 保证可复现重放
├── baselines/          Greedy / Random / Fixed-Zone 三对照 + 统一 runner
├── reward/             episode-level 多目标奖励 + 格式分级惩罚 + verl 适配器
├── training/           sft_train.py / grpo_train_trl.py（common 复用 P1 模式）
├── evaluation/         六指标评估器（first_step/full 两种 rollout）+ 可视化
├── tests/              pytest 单测（本地 CPU 全部可跑）
├── scripts/            服务器脚本（setup/download_models/train_grpo_verl.sh）
├── docs/               DEVLOG 开发实录 / server_runbook
├── data/raw/           NYC 原始数据（gitignore，手动下载放入）
├── outputs/            checkpoint（gitignore）
└── logs/               运行日志（*.log 不入库，关键摘录进 DEVLOG）
```

## 3. 快速开始

### 本地开发机（Mac / 无 GPU；复用项目一的 .venv）

```bash
# 本仓库不建 venv，直接借用相邻项目一的 CPU 训练栈（见 DEVLOG D0-P2-2）
PY=../or-optimization-post-training/.venv/bin/python
$PY -m pytest tests/ -v                          # 全部单测
$PY data/preprocess_nyc.py --synthetic           # 无原始数据时的合成模式
$PY data/preprocess_nyc.py                       # data/raw/ 放好官方数据后跑真实版
$PY baselines/run_baseline.py --episodes 20      # 三基线指标表
$PY training/sft_train.py --smoke-test --cpu     # 微型随机模型验证训练接线
$PY training/grpo_train_trl.py --smoke-test --cpu
```

### 训练服务器（A800 80G，Ubuntu 22.04 + CUDA 12.4）

```bash
bash scripts/setup_server.sh                     # torch + vllm + trl(+verl备) 一键装
bash scripts/download_models.sh                  # modelscope 拉 Qwen3-4B-Instruct-2507
# NYC 数据手动下载后放 data/raw/，然后按 docs/server_runbook.md 从上往下敲
```

## 4. 关键设计决策（详见 DEVLOG）

| 决策 | 选择 | 一句话理由 |
|:---|:---|:---|
| GRPO 框架 | TRL 为主，verl 备份（与 P1 相反）| episode-level 自定义 reward 最自然的载体是 TRL callable；verl 保底 |
| 环境随机性 | env 内置 `default_rng(seed)`，禁用全局 np.random | GRPO 组内对比要求同一初始局面 bit-exact 重放 |
| SFT 样本形态 | 单轮化 `(system,obs)→action` | 观测是马尔可夫的，历史上下文冗余；换 8 倍序列长度余量 |
| rollout 评估 | LLM 第一步动作 + Greedy 补齐 episode | 同一初始状态下不同首步 → 不同结局，信用分配干净 |
| 空驶口径 | 接客途中的 approach 段也算空驶 | 对齐行业 deadhead 口径，让 reward 抑制「接远单」 |

## 5. 里程碑

- [x] M0: 骨架 + 配置源 + DEVLOG 立项
- [x] M1: 仿真环境 + 三基线 + reward（pytest 22/22，基线层级健康）
- [x] M2: 数据层（NYC 真实预处理 + 合成 fallback + SFT 3000 条构建）
- [x] M3: 训练脚本（SFT/GRPO TRL 主 + verl 备；CPU 冒烟通过）
- [x] M4: 评估器 + 可视化（policy/model 双后端本地链路全通）
- [x] M5: 真实 NYC 数据端到端复跑（39.7% 覆盖率验证；两轮环境标定；基线基准见文末）
- [ ] M6: 服务器实跑（照 `docs/server_runbook.md` 从上往下执行）

> 真实数据基准（50 episodes，seeds=[1000,1050) 评估段，待 GRPO 打破）：
> Greedy income $101.5 / 完成率 44.1% ｜ Fixed-Zone $77.7 / 29.4% ｜ Random $65.5 / 27.5%
> （review-fix 后基线与模型评估共用同一种子段，配对比较口径干净）
