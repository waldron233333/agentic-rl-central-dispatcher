# -*- coding: utf-8 -*-
"""
test_grpo_rollout.py —— GRPO rollout 层测试：重放确定性与组内区分度
====================================================================
这两个性质是 GRPO 能学东西的数学前提：
  确定性：同 seed + 同动作 ⇒ 同 reward（否则组内对比是噪声）
  区分度：同 seed + 不同动作 ⇒ 不同 reward（否则没有梯度信号）
"""
from __future__ import annotations

import json


GOOD = '{"vehicle_0": "accept_order_0", "vehicle_1": "accept_order_1",' \
       ' "vehicle_2": "wait", "vehicle_3": "move_to_zone_0", "vehicle_4": "wait"}'
GARBAGE = "我觉得应该让所有车都去接单！"


def test_same_seed_same_action_same_reward(env):
    """确定性：两次完全相同的 (seed, completion) 必须得到完全相同的分数。
    这是 D0-P2-5 独立 RNG 设计的直接验证。"""
    from training.grpo_train_trl import rollout_first_step_reward as R
    a = R(GOOD, 100)
    b = R(GOOD, 100)
    assert a == b, f"同seed同动作得分不同: {a} vs {b} —— 重放失败，GRPO 组内对比将失效"


def test_different_actions_different_rewards(env):
    """区分度：好动作和垃圾动作在同一局面下必须拉开分差。"""
    from training.grpo_train_trl import rollout_first_step_reward as R
    r_good = R(GOOD, 100)
    r_bad = R(GARBAGE, 100)
    assert r_good > r_bad, "合法JSON应严格优于乱码"
    assert r_good - r_bad > 0.1, "分差过小说明 reward 没有梯度信号"


def test_garbage_gets_format_penalty_floor(env):
    """乱码输出应吃到 -1 格式惩罚兜底（世界分微小，总分接近 -1）。"""
    from training.grpo_train_trl import rollout_first_step_reward as R
    r = R(GARBAGE, 100)
    assert r < 0, "乱码动作不应得到正奖励"
    assert abs(r - (-1.0)) < 0.15, f"格式惩罚未生效？r={r}"


def test_extract_json_span_rescue():
    """markdown 围栏/废话包裹的 JSON 要能被抢救出来——
    训练早期的真实输出长这样，一刀切判死会浪费大量可用梯度。"""
    from training.grpo_train_trl import extract_json_span
    wrapped = '```json\n{"vehicle_0": "wait"}\n```\n以上是我的调度方案。'
    assert extract_json_span(wrapped) == '{"vehicle_0": "wait"}'


def test_verl_adapter_signature():
    """verl 适配器签名兼容性：ground_truth 是 JSON 字符串（parquet 存储形态），
    返回 float——与 verl custom_reward_function 契约一致。"""
    from reward.verl_adapter import verl_compute_score
    r = verl_compute_score("dispatch", GOOD, json.dumps({"seed": 100}))
    assert isinstance(r, float)
