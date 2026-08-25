# -*- coding: utf-8 -*-
"""
test_preprocess.py —— 数据层测试：合成参数的结构契约 + 基线冒烟
环境读的是这份 json，所以它的 schema 就是数据层的「公共协议」。
"""
from __future__ import annotations

import numpy as np

from data.preprocess_nyc import build_synthetic


def test_synthetic_schema_contract():
    d = build_synthetic()
    # env/light_dispatch_env.py 直接索引这些 key —— 缺一个下游全崩
    for key in ("meta", "zone_rates", "zone_distances_min", "zone_fares"):
        assert key in d, f"schema 缺 {key}"
    n = 10
    assert len(d["zone_rates"]) == n
    dist = np.array(d["zone_distances_min"])
    fare = np.array(d["zone_fares"])
    assert dist.shape == (n, n) and fare.shape == (n, n)
    assert (np.diag(dist) == 0).all(), "自身距离必须是0"
    assert (dist >= 0).all() and (fare > 0).sum() > 0
    # 经济结构 sanity：最远的 OD 对平均票价应高于最近的 OD 对
    off_diag = ~np.eye(n, dtype=bool)
    near = fare[off_diag][dist[off_diag] <= np.percentile(dist[off_diag], 20)]
    farz = fare[off_diag][dist[off_diag] >= np.percentile(dist[off_diag], 80)]
    assert farz.mean() > near.mean(), "远区应更贵（否则reward的权衡结构不成立）"


def test_synthetic_deterministic():
    """合成模式固定种子：两次生成必须完全一致（联调结果才可复现）。"""
    assert build_synthetic() == build_synthetic()


def test_three_baselines_smoke(env):
    """三条基线各跑一局：无异常 + 动作统计齐全 + 指标在界内。
    这是 §10 风险表『Day2 必须先跑通 Greedy baseline』的自动化版本。"""
    from baselines.policies import get_policy, run_actions

    for name in ("greedy", "random", "fixed_zone"):
        env.reset(seed=100)
        final_r = run_actions(env, get_policy(name, seed=0))
        m = env.get_metrics()
        assert len(env.action_stats_log) == env.max_steps, f"{name}: 步数不对"
        assert m["completed_orders"] + m["rejected_orders"] > 0
        assert np.isfinite(final_r)


def test_baseline_actions_always_parseable(env):
    """基线输出的动作必须 100% 合法可执行（unknown/invalid 计数=0）。
    基线是「标准答案的出题人」（SFT 数据源），自己都不能写出脏动作。"""
    from baselines.policies import greedy_policy, run_actions

    env.reset(seed=55)
    run_actions(env, greedy_policy)
    bad = sum(s["unknown_action"] + s["invalid_vehicle"] + s["vehicle_not_idle"]
              + s["unknown_order"] for s in env.action_stats_log)
    assert bad == 0, f"greedy 产生了 {bad} 个无效动作"
