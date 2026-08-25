# -*- coding: utf-8 -*-
"""
test_reward.py —— 奖励口径测试
奖励函数的每个分量都要有「数学性质」级别的断言，而不是只测不崩溃。
"""
from __future__ import annotations

import pytest


def _stats(**over):
    """构造一份标准统计量（数值取自真实跑分的中位水平），允许逐字段覆盖。"""
    base = dict(total_income=300.0, wait_of_completed=80.0,
                wait_of_rejected=40.0, idle_distance=120,
                completed_orders=45, rejected_orders=10)
    base.update(over)
    return base


def test_reward_positive_for_healthy_episode():
    from reward.dispatch_reward import episode_reward_from_stats as R
    assert R(_stats()) > 0, "健康episode(高收入低等待)应为正奖励"


def test_more_income_higher_reward():
    from reward.dispatch_reward import episode_reward_from_stats as R
    assert R(_stats(total_income=400)) > R(_stats(total_income=300))


def test_idle_penalty_bites():
    """空驶翻倍必须让 reward 变差——没有这条，模型会学出乱跑策略（D0-P2-12）。"""
    from reward.dispatch_reward import episode_reward_from_stats as R
    assert R(_stats(idle_distance=120)) > R(_stats(idle_distance=240))


def test_rejection_penalty_bites():
    from reward.dispatch_reward import episode_reward_from_stats as R
    assert R(_stats(rejected_orders=5)) > R(_stats(rejected_orders=25))


def test_fixed_denominator_linearity():
    """💡D0-P2-10 核心性质（修正版）：公式对累计量是线性的、分母固定，
    所以「半个 episode 的统计量」恰好得到「一半的 reward」——
    即 reward 随进度线性累积，不会像 md 原版那样因分母缩小而早期爆炸。
    （🔧 首版这里写成『缩放不变』，那是非线性才有的性质，线性函数下根本
    不成立也不该成立——写测试前先想清楚要断言的数学性质是什么。）"""
    from reward.dispatch_reward import episode_reward_from_stats as R
    full = R(_stats())
    half = R({k: v * 0.5 for k, v in _stats().items()})
    assert half == pytest.approx(full * 0.5, rel=1e-9)


def test_reward_bounded_for_sane_episodes():
    """固定分母的第二个收益：正常局面的 reward 天然有界（|r| 远小于 1），
    GRPO 组内优势不会被个别极端样本主导。"""
    from reward.dispatch_reward import episode_reward_from_stats as R
    assert abs(R(_stats())) < 0.5
    worst = R(_stats(total_income=0, wait_of_completed=6000,
                     wait_of_rejected=3000, idle_distance=1200,
                     completed_orders=0, rejected_orders=120))
    assert abs(worst) < 2.0, "极端差局面也不该产生失控的负奖励"


def test_format_shaping_graded():
    """格式惩罚分级：非法JSON=-1；合法但漏车 → 按漏车数线性扣（D0-P2-14）。"""
    from reward.dispatch_reward import format_shaping
    n_v = 5
    full = format_shaping(True, 1.0)
    partial = format_shaping(True, 0.8)      # 漏了1辆车
    invalid = format_shaping(False, 0.0)
    assert full == 0.0
    assert invalid == -1.0
    assert full > partial > invalid, "惩罚必须可排序：完美>漏车>垃圾"
    assert abs(partial - (-0.05 * 1)) < 1e-9   # 漏1辆 = 0.05
