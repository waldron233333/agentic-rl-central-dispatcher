# -*- coding: utf-8 -*-
"""
policies.py —— 三条对照基线策略（§7.2）
=======================================

基线不是陪跑，是「学习到的策略」的标尺（DEVLOG D0-P2-13）：
  Greedy      就近接单，无单时去最热 zone —— SFT 冷启动的老师，GRPO 的第一对手
  Random      随机动 —— 证明策略不是"随便动动"就能达到的
  Fixed-Zone  每车固定巡逻一个 zone —— 代表静态经验主义，反衬动态调度的价值

统一接口：policy(obs_text, env) -> {f"vehicle_{vid}": action_str}
obs_text 参数保留但不用——基线直接读 env 的结构化状态（它们是"上帝视角"的
规则程序），只有 LLM 才需要从文本观测里解析状态。这个不对称是刻意的：
**基线要回答的是"这个任务本身能做好到什么程度"，不该被文本解析能力拖累。**

所有策略都只通过展示列表索引订单（D0-P2-9 协议），
与 LLM 遵守同一份动作语法 —— 对照实验的唯一变量必须是决策逻辑。
"""
from __future__ import annotations

import json
from typing import Dict

import numpy as np


def is_busy(v: dict) -> bool:
    """统一的「忙碌」判定：接客中/载客中/**空驶在途**都算忙。
    空驶在途（idle + dest 非空）容易被漏判——车还在路上就给它派新动作，
    会造成瞬移和重复计里程。基线与环境的校验层用同一份定义。"""
    return v["status"] != "idle" or v["dest"] is not None


# ---------------------------------------------------------------------------
# Greedy：就近接单（计划文档 §6.2 的修正版）
# ---------------------------------------------------------------------------

def greedy_policy(obs_text: str, env) -> Dict[str, str]:
    """Greedy 规则：
      - idle 车：接「距离最近」的可接展示订单；无单可接时去历史需求最高的 zone；
      - 忙车：wait（继续当前行程）。

    对计划文档版的两处修正：
    1) 多辆 idle 车按顺序贪心时，先被选中的订单要从候选里划掉
       （原版每辆车独立扫全队列，会两辆车写同一个 accept_order_X，
        看似无害——反正环境会冲突消解——但会让"就近"失真）；
    2) 无单时的 reposition 目的地排除车辆所在 zone（原版靠 `z != v.zone`
       在执行层兜底，策略层就该给出合法动作，否则 SFT 教出来的是脏动作）。"""
    disp = env.get_display_orders()
    claimed = set()                       # 已被前面车辆认领的订单下标
    actions: Dict[str, str] = {}
    for vid, v in enumerate(env.vehicles):
        if is_busy(v):
            actions[f"vehicle_{vid}"] = "wait"
            continue
        best_oi, best_dist = None, float("inf")
        for oi, o in enumerate(disp):
            if oi in claimed:
                continue
            d = int(env.distances[v["zone"]][o["pickup"]])
            # 平手时保持先见者优先：严格小于 ⇒ 后面等距的单不会顶掉前面的，
            # 而列表已按 wait 降序，所以等距时自动偏向等待更久的单
            if d < best_dist:
                best_dist, best_oi = d, oi
        if best_oi is not None:
            claimed.add(best_oi)
            actions[f"vehicle_{vid}"] = f"accept_order_{best_oi}"
        else:
            # 无单可接 → 去需求最高的 zone 泊位（reposition 是 Greedy 唯一的"远见"）
            hot = max(range(env.num_zones),
                      key=lambda z: env.order_rates.get(z, 0.0))
            actions[f"vehicle_{vid}"] = (
                f"move_to_zone_{hot}" if hot != v["zone"] else "wait")
    return actions


# ---------------------------------------------------------------------------
# Random：受控随机（rng 注入保证可复现）
# ---------------------------------------------------------------------------

def make_random_policy(seed: int = 0):
    """Random 基线。为什么是工厂函数而不是裸函数：随机策略需要自己的 rng，
    且不同 episode 要不同的种子——闭包把 rng 藏起来，对外仍是统一接口。
    动作分布：idle 车 50% 接随机展示单 / 30% 随机移动 / 20% wait。"""
    rng = np.random.default_rng(seed)

    def random_policy(obs_text: str, env) -> Dict[str, str]:
        disp = env.get_display_orders()
        actions: Dict[str, str] = {}
        for vid, v in enumerate(env.vehicles):
            if is_busy(v):
                actions[f"vehicle_{vid}"] = "wait"
                continue
            u = rng.random()
            if disp and u < 0.5:
                oi = int(rng.integers(len(disp)))
                actions[f"vehicle_{vid}"] = f"accept_order_{oi}"
            elif u < 0.8:
                z = int(rng.integers(env.num_zones))
                # 目的地=当前 zone 时直接 wait：不产生无意义的零距离动作
                actions[f"vehicle_{vid}"] = (
                    f"move_to_zone_{z}" if z != v["zone"] else "wait")
            else:
                actions[f"vehicle_{vid}"] = "wait"
        return actions

    return random_policy


# ---------------------------------------------------------------------------
# Fixed-Zone：静态分区巡逻
# ---------------------------------------------------------------------------

def make_fixed_zone_policy():
    """Fixed-Zone 基线：车辆 i 巡逻「需求第 i 高」的 zone。
      - 在自己 zone 有单 → 只接自己 zone 的单（分区纪律）；
      - 不在巡逻区 → 移动回去；
      - 否则原地等。

    它模拟的是「排班表式」的传统调度。如果 LLM 学到了跨区动态调度，
    指标差距就量化了"动态 vs 静态"的价值——这是面试叙事的关键对照。"""
    def fixed_zone_policy(obs_text: str, env) -> Dict[str, str]:
        disp = env.get_display_orders()
        # 需求排名 → 每辆车的巡逻区（车多区少时循环复用）
        ranked = sorted(range(env.num_zones),
                        key=lambda z: -env.order_rates.get(z, 0.0))
        actions: Dict[str, str] = {}
        for vid, v in enumerate(env.vehicles):
            patrol = ranked[vid % len(ranked)]
            if is_busy(v):
                actions[f"vehicle_{vid}"] = "wait"
                continue
            mine = [oi for oi, o in enumerate(disp) if o["pickup"] == patrol]
            if mine:
                nearest = min(mine,
                              key=lambda oi: env.distances[v["zone"]]
                                                             [disp[oi]["pickup"]])
                actions[f"vehicle_{vid}"] = f"accept_order_{nearest}"
            elif v["zone"] != patrol and v["dest"] is None:
                actions[f"vehicle_{vid}"] = f"move_to_zone_{patrol}"
            else:
                actions[f"vehicle_{vid}"] = "wait"
        return actions

    return fixed_zone_policy


# ---------------------------------------------------------------------------
# 统一出口：按名字拿策略（runner / 评估器都用这个工厂，避免字符串散落）
# ---------------------------------------------------------------------------

def get_policy(name: str, seed: int = 0):
    name = name.lower()
    if name == "greedy":
        return greedy_policy
    if name == "random":
        return make_random_policy(seed)
    if name == "fixed_zone":
        return make_fixed_zone_policy()
    raise ValueError(f"未知策略 '{name}'，可选: greedy / random / fixed_zone")


def run_actions(env, policy) -> float:
    """跑完一个 episode 的公共循环：渲染→决策→步进。
    runner 和评估器共用它——防止「基线用了旧版环境」这类版本漂移事故。"""
    obs = obs_text = ""          # obs 文本对规则策略无用，但保持调用形态一致
    done = False
    reward = 0.0
    while not done:
        actions = policy(obs_text, env)
        obs_text, reward, done, _info = env.step(json.dumps(actions))
    return reward
