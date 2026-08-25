# -*- coding: utf-8 -*-
"""
dispatch_reward.py —— episode 级多目标奖励（§5.1）
==================================================

reward = 0.35·收入 + 0.25·等待罚 + 0.20·空驶罚 + 0.15·完成率 + 0.05·超时罚

与计划文档公式的两处刻意偏离（都记录在 DEVLOG，面试可主动讲）：

1) 💡 D0-P2-10 固定分母：原式分母是「当前 time_step」，第 1 步分母极小，
   reward 剧烈膨胀。GRPO 的组内相对优势要求 reward 尺度稳定——
   组里 4 个样本如果因为「跑的步数不同」而尺度不同，对比就失真了。
   改为固定 norm_T=60 与配套常数（configs.RewardConfig，每个常数都有
   物理含义注释）。副作用是数值变小（÷60），不影响组内相对序。

2) 💡 D0-P2-12 等待口径：原式每步把所有在途订单的累计等待加进 total_wait_time，
   同一个订单被重复计费多次（等 5 分钟的单贡献 1+2+3+4+5）。
   改为「订单离开队列时一次性记账」：完成单记下单→上车的等待，
   拒单记下单→取消的等待。语义清晰、总量可控。

格式惩罚不在这里 —— 本模块只对「世界的结果」打分；
「模型输出的格式质量」（非法 JSON -1 / 漏车扣分）是 GRPO 层的事，
见 training/grpo_train_trl.py 的 rollout_reward。职责分离让本模块可以被
基线评估复用而不掺入任何格式因素。
"""
from __future__ import annotations

from typing import Any, Dict

from configs import pipeline_config as cfg


def episode_reward_from_stats(s: Dict[str, Any]) -> float:
    """纯函数：从统计字典算 episode 奖励。
    参数 s 需要的字段 = LightDispatchEnv 的同名属性。
    设计成纯函数的原因：GRPO 重放层和单测可以不构造 env 直接调用，
    也强制「reward 只依赖统计量」这一干净接口。"""
    rcfg = cfg.DEFAULT_REWARD
    T = rcfg.norm_T                       # 固定时长归一化（D0-P2-10）

    # 各分量先归一化到 [~-1, 1] 再加权。分母常数的物理含义见 configs 注释。
    r_income = s["total_income"] / (T * rcfg.norm_income_per_step)
    total_wait = s["wait_of_completed"] + s["wait_of_rejected"]
    r_wait = -total_wait / (T * rcfg.norm_wait_per_step)
    r_idle = -s["idle_distance"] / (T * rcfg.norm_idle_per_step)
    served = s["completed_orders"] + s["rejected_orders"]
    r_complete = s["completed_orders"] / (T * rcfg.norm_complete_per_step)
    r_reject = -s["rejected_orders"] / (T * rcfg.norm_reject_per_step)

    return (rcfg.w_income * r_income + rcfg.w_wait * r_wait +
            rcfg.w_idle * r_idle + rcfg.w_complete * r_complete +
            rcfg.w_reject * r_reject)


def compute_running_reward(env) -> float:
    """step() 每步返回的「滚动版」episode 奖励：用当前累计统计套同一个公式。
    因为分母固定，这个值会随 episode 推进单调收敛到最终值——
    训练日志里能看到一条平滑爬升的曲线，而不是锯齿状的逐步噪声。"""
    return episode_reward_from_stats({
        "total_income": env.total_income,
        "wait_of_completed": env.wait_of_completed,
        "wait_of_rejected": env.wait_of_rejected,
        "idle_distance": env.idle_distance,
        "completed_orders": env.completed_orders,
        "rejected_orders": env.rejected_orders,
    })


# ---------------------------------------------------------------------------
# GRPO 层的格式惩罚（分级设计，DEVLOG D0-P2-14）
# ---------------------------------------------------------------------------

def format_shaping(json_ok: bool, coverage: float) -> float:
    """输出格式的 shaped penalty：
      - JSON 解析失败 → invalid_json_penalty(-1.0)：整条废掉，强负梯度；
      - 合法但漏车     → -missing_vehicle_penalty × 漏掉的车数：温和扣分，
                          给「格式基本对但覆盖不全」的中间态留学习梯度。

    为什么分两级？GRPO 靠组内差异产生梯度。如果合法/非法只有 -1/正常 两档，
    「漏了一辆车的合法 JSON」和「完美 JSON」拿同样的组内排名信号，
    模型永远学不到"要把五辆车都写全"。连续的 shaping 让坏程度可排序。"""
    rcfg = cfg.DEFAULT_REWARD
    if not json_ok:
        return rcfg.invalid_json_penalty
    missed = max(0.0, 1.0 - coverage) * cfg.DEFAULT_ENV.num_vehicles
    return -rcfg.missing_vehicle_penalty * missed
