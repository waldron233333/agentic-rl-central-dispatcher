# -*- coding: utf-8 -*-
"""
verl_adapter.py —— verl custom_reward_function 适配器（备份链路专用）
=====================================================================
verl 的自定义奖励签名（v0.7.1，见 P1 review-R8 的版本契约）：
    def verl_compute_score(data_source, solution_str, ground_truth,
                           extra_info=None) -> float

solution_str 是模型补全文本；ground_truth 是 parquet 里存的 JSON 字符串。
内部直接复用 TRL 主链路的同一个评估函数 rollout_first_step_reward——
**两个框架必须共享同一份 reward 逻辑**，否则"verl 分数"和"TRL 分数"
不可比，备份方案就失去了意义。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def verl_compute_score(data_source: str, solution_str: str, ground_truth: str,
                       extra_info=None) -> float:
    from training.grpo_train_trl import extract_json_span, rollout_first_step_reward
    seed = int(json.loads(ground_truth)["seed"])
    return rollout_first_step_reward(solution_str, seed)


# 防呆：直接执行本文件时自测一条 Greedy 动作的得分（应显著优于 -1）
if __name__ == "__main__":
    demo = '{"vehicle_0": "wait", "vehicle_1": "wait", "vehicle_2": "wait",' \
           ' "vehicle_3": "wait", "vehicle_4": "wait"}'
    r = verl_compute_score("dispatch", demo, json.dumps({"seed": 100}))
    print(f"greedy-wait 首步动作的 episode 得分 = {r:+.4f}")
