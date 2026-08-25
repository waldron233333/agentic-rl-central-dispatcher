# -*- coding: utf-8 -*-
"""
pipeline_config.py —— 项目二全项目唯一的配置源（Single Source of Truth）
=======================================================================

与项目一同款设计（为什么用 Python 模块而不是 yaml/json，见 P1 configs 同名文件）：
    1) 训练/数据/评估脚本 import 同一份配置，天然带类型检查；
    2) 注释和参数写在一起 —— 本仓库的核心诉求是「注释即教材」；
    3) 改一处、全 pipeline 生效。

⚠️ 与项目一的重要差异：本项目的「环境」是一个纯 Python 仿真器，
   所以这里多出一整块 EnvConfig —— 环境参数（zone 数/车数/时长）
   和 reward 权重一样，都是「改了就会让旧 checkpoint 作废」的强耦合参数，
   必须集中管理，禁止在脚本里随手写魔法数字。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# 路径约定：一切相对仓库根目录，避免 "在哪个目录下运行" 引发的经典事故
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"                 # NYC TLC 原始 parquet（gitignore，用户手动下载）
PROCESSED_DIR = DATA_DIR / "processed"     # zone_rates.json / 距离费用矩阵等（入库）
OUTPUT_DIR = REPO_ROOT / "outputs"
LOG_DIR = REPO_ROOT / "logs"
FIGURE_DIR = REPO_ROOT / "figures"

# 服务器上的模型缓存目录（A800 那台机器的数据盘，与项目一共用同一台机器规格）。
# 本地开发用不到这个路径，只有 scripts/download_models.sh 会写它。
SERVER_MODEL_DIR = "/mnt/agents/models/Qwen3-4B-Instruct-2507"


@dataclass
class DataConfig:
    """NYC TLC 数据层配置。对应计划文档 §2。"""

    # 原始文件名（用户从 TLC 官网手动下载后放进 data/raw/，见 server_runbook §2）
    yellow_parquet: str = "yellow_tripdata_2024-01.parquet"
    zone_lookup_csv: str = "taxi_zone_lookup.csv"

    # 取订单量 Top-N 的 pickup zone。计划文档写 Top10 覆盖 ~40% 订单量；
    # N 是环境规模的一部分，改动会让已训练 checkpoint 的动作空间失效。
    top_zones: int = 10

    # 预处理的月度→小时粒度换算：2024-01 有 31 天，泊松 lambda 按「单/分钟」计
    days_in_month: int = 31

    # SFT 冷启动数据量（§6.4）：50 条 Greedy 轨迹。
    # 注意实际训练样本数 = 轨迹数 × 每步一条（见 build_sft_data 的单轮化决策）
    sft_trajectories: int = 50

    # 💡 D0-P2-16 需求-运力配平（首次基线跑分暴露的问题）：
    # 全 zone 的 λ 之和会被归一化到这个目标值（单位=单/分钟）。
    # 为什么必须配平：Top10 热区真实高峰 λ 总量可达 16 单/分钟以上（D0-P2-22 实测），
    # 而 5 辆车 × 平均 20-40 分钟服务一圈 ≈ 0.2-0.25 单/分钟的运力上限——
    # 不配平的话 95% 订单注定超时，reward 对动作几乎无区分度，GRPO 无从学起。
    #
    # 💡 D0-P2-23 二次标定（真实数据到位后）：0.5 时 Greedy 完成率仅 33%——
    # 运力天花板决定完成率上限，等待窗口调多大都没用。三档实测：
    #   λ=0.50 → done 33%（重度过饱和，选单压力最大但奖励信号稀薄）
    #   λ=0.35 → done 48%（中度稀缺：选单仍有分量，服务循环充分转动）← 取此档
    #   λ=0.25 → done 65%（轻度稀缺：收入总量下滑，决策边际影响变小）
    target_demand_per_step: float = 0.35


@dataclass
class EnvConfig:
    """仿真环境参数（§4.3 表）。⚠️ 这些数字定义了任务的 MDP 本身：
    改任何一个 = 换了一个新任务 = 旧 reward 归一化常数/checkpoint 全部失效。
    """

    num_zones: int = 10            # Top-10 热点 zone，映射到 0-9
    num_vehicles: int = 5          # 单卡显存约束下的车队规模
    max_steps: int = 60            # 1 步=1 分钟，60 步=1 小时晚高峰
    max_pending_display: int = 10  # 观测文本最多展示的待处理订单数（按等待时间降序）
                                   # 💡 D0-P2-9：计划文档只展示前5个但动作可索引全部
                                   #    订单 —— 观测与动作空间不一致是隐蔽 bug，这里修正
    # 订单最长等待分钟数。💡 D0-P2-23 真实数据校准：计划文档的 uniform(3,8)
    # 是按手造距离(1-8min)设计的；真实曼哈顿区间行车就要 6-15min，
    # (3,8) 意味着跨区单物理不可服务。实测 (4,12) 让近区单可服务、
    # 远区单仍是需要权衡的诱惑（JFK $70 但 approach 40min+）。
    order_max_wait_range: tuple = (4, 12)

    # 💡 D0-P2-25 热身订单流（review 发现的设计缺口）：
    # λ 配平后单分钟期望只有 0.35 单 ⇒ 74% 的初始局面是空队列——
    # 任务过度偏向「空载起步」，且 GRPO prompt 多样性塌缩。
    # reset 时先模拟 N 分钟的到达+超时（淘汰不计入 episode 统计：
    # 它们发生在开表之前），调度器接手时面对的是「继承的队列」，
    # 既符合现实也让空载 reposition 与带队列调度两类决策都有覆盖。
    warmup_minutes: int = 5

    # 需求冲击测试（§7.2 鲁棒性）：指定 step 之后某 zone 的 lambda 翻倍。
    # ⚠️ 默认关闭：冲击是"考卷外的加试题"，常开会让所有指标都带着应激偏差，
    # 只在 evaluate.py --shock 时注入。
    enable_shock: bool = False
    shock_zone: int = 0
    shock_start_step: int = 30
    shock_multiplier: float = 2.0


@dataclass
class ModelConfig:
    """基座与 LoRA 配置。与项目一完全复用（技术栈复用是本项目的时间线根基）。"""

    model_name_or_path: str = SERVER_MODEL_DIR
    # 🔴 沿用 P1 review-R9 结论："Qwen/Qwen3-4B-Instruct" 在 HF 上不存在，
    #    两项目统一用 Qwen3-4B-Instruct-2507（2026-08 实测核实）。
    hf_fallback: str = "Qwen/Qwen3-4B-Instruct-2507"

    lora_r: int = 64                # §4.3 训练配置表
    lora_alpha: int = 128           # alpha = 2r 是常见配比
    lora_dropout: float = 0.05
    lora_target_modules: tuple = ("q_proj", "k_proj", "v_proj", "o_proj")

    max_length_sft: int = 2048      # 单轮样本（system+obs+action JSON）远短于 P1 的轨迹
    max_prompt_length: int = 2048   # GRPO prompt 上限（§4.3）
    max_completion_length: int = 256  # 一个 JSON 动作指令用不了多少 token


@dataclass
class SFTConfig:
    """SFT 冷启动超参。冷启动目标只有一个：JSON 格式合规 + 基本调度语法。
    所以 epochs 不用多 —— 过拟合到 Greedy 反而会压掉 GRPO 阶段的探索空间。"""
    output_dir: Path = OUTPUT_DIR / "sft_model"
    num_epochs: int = 2
    per_device_batch_size: int = 4
    grad_accum: int = 4               # 有效 batch = 16
    learning_rate: float = 2e-4       # LoRA 标配 lr（P1 同款）
    lr_scheduler: str = "cosine"
    warmup_steps: int = 20
    logging_steps: int = 10
    save_steps: int = 100


@dataclass
class GRPOConfig:
    """GRPO 超参（§4.3 表）。num_generations=4：单卡 80GB 的显存红线
    （8 个采样 vLLM 前缀缓存直接 OOM，§6.4 技巧表）。"""
    output_dir: Path = OUTPUT_DIR / "grpo_model"
    total_steps: int = 300            # §9 时间线：200-500 步区间取中
    per_device_batch_size: int = 1
    grad_accum: int = 8               # 有效 batch = 8 prompts/步
    learning_rate: float = 1e-5
    kl_coef: float = 0.01             # 对 reference 模型的 KL 约束，防策略崩塌
    num_generations: int = 4          # 每 prompt 采 4 个动作做组内对比（§6.4）
    fallback_num_generations: int = 2 # OOM 应急（§10 风险表第一行）
    temperature: float = 0.7
    top_p: float = 0.85
    num_prompts: int = 200            # GRPO 训练用的初始状态数量（不同 seed → 不同局面）


@dataclass
class RewardConfig:
    """
    episode-level 多目标奖励权重（§5.1）。五个分量全部归一化后再加权求和。

    ⚠️ 权重设计的含义（面试高频题）：
    - income 最大(.35)：平台视角的第一目标是营收；
    - wait (.25)：乘客体验，且等待会级联成超时拒单，必须单独罚；
    - idle (.20)：空驶成本——没有这项，模型会学出「随便派车乱跑」的退化策略；
    - complete (.15)：完成率与 income 高度相关，权重低避免双重计分；
    - reject (.05)：已被 wait 部分覆盖，象征性保留口径完整。

    💡 D0-P2-10：计划文档公式分母用「当前 time_step」，早期步长分母小 →
       reward 剧烈膨胀，组内方差不稳定。改为固定 T=max_steps 归一化，
       保证不同 step/不同 checkpoint 的 reward 可比。
    """
    w_income: float = 0.35
    w_wait: float = 0.25
    w_idle: float = 0.20
    w_complete: float = 0.15
    w_reject: float = 0.05
    # ⚠️ 归一化常数必须与上面的权重一起看：norm_reject 的意思是「满负荷时
    # 每步拒 2 单已算很多」。这些数字没有真理，训练不收敛时第一优先级就是回来调它们
    norm_reject_per_step: float = 2.0

    invalid_json_penalty: float = -1.0   # 解析失败的强惩罚（§6.4：快速淘汰格式错误）
    missing_vehicle_penalty: float = 0.05  # JSON 合法但漏掉某辆车的扣分/车
                                         # （分级惩罚：比整条 -1 温和，给格式部分错误留梯度）

    # ---- 归一化常数（与 EnvConfig.max_steps 强耦合，改环境必改这里）----
    norm_T: int = 60            # 固定时长归一化（见上 D0-P2-10）
    norm_income_per_step: float = 20.0   # 经验满负荷每步收入上限（元/步）
    norm_wait_per_step: float = 100.0    # 每步累计等待时间的软上限
    norm_idle_per_step: float = 20.0     # 每步空驶距离软上限（zone 距离单位）
    norm_complete_per_step: float = 5.0  # 每步完成单数上限 ≈ 车队规模


DEFAULT_DATA = DataConfig()
DEFAULT_ENV = EnvConfig()
DEFAULT_MODEL = ModelConfig()
DEFAULT_SFT = SFTConfig()
DEFAULT_GRPO = GRPOConfig()
DEFAULT_REWARD = RewardConfig()

# ---------------------------------------------------------------------------
# 训练/评测种子隔离（数据卫生，沿用 P1 D0-26 的泄漏教训）：
# SFT/GRPO 只允许用 [offset, offset+n) 的局面；评估从 EVAL_SEED_OFFSET 起。
# 两段相距足够远，即使环境参数微调也不会重叠。
# ---------------------------------------------------------------------------
SFT_SEED_OFFSET = 0
GRPO_SEED_OFFSET = 100
EVAL_SEED_OFFSET = 1000


def ensure_dirs() -> None:
    """启动时调用：把所有输出目录建好（幂等）。"""
    for d in (RAW_DIR, PROCESSED_DIR, OUTPUT_DIR, LOG_DIR, FIGURE_DIR):
        d.mkdir(parents=True, exist_ok=True)
