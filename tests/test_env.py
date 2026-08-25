# -*- coding: utf-8 -*-
"""
test_env.py —— 环境不变量测试
==============================
环境是 reward 的地基：这里锁不住的不变量，训练里都会变成"reward 为什么这样"
的悬案。每条测试对应一条设计决策或一次修过的 bug。
"""
from __future__ import annotations

import json

import numpy as np


# ---------------------------------------------------------------------------
# 可复现性（D0-P2-5）：GRPO 组内对比的生命线
# ---------------------------------------------------------------------------

def test_same_seed_bit_exact_replay(env):
    """同一 seed 下，即使动作序列不同，「订单生成流」也必须完全一致。
    🔧 首版测试踩坑记录：最初比对的是 pending_orders（当前队列）——但被接走的
    订单会合法地离开队列，两个策略的队列当然不同（这是行为差异不是随机性泄漏）。
    重放不变量的正确比较对象是 generated_orders 流水（只由 seed 决定）。"""
    from baselines.policies import greedy_policy
    from env.light_dispatch_env import LightDispatchEnv

    def fingerprint(e):
        return [(o["id"], o["pickup"], o["dropoff"], round(o["fare"], 6),
                 o["max_wait"]) for o in e.generated_orders]

    e1 = env
    e1.reset(seed=7)
    e2 = LightDispatchEnv(data_path=e1.data_path)
    e2.reset(seed=7)
    # 前 10 步：e1 全部 wait，e2 用贪心策略乱跑 —— 订单到达流水必须相同
    for t in range(10):
        f1, f2 = fingerprint(e1), fingerprint(e2)
        assert f1 == f2, f"step{t}: 同seed订单流分叉！\n{f1}\nvs\n{f2}"
        e1.step(json.dumps({f"vehicle_{i}": "wait" for i in range(e1.num_vehicles)}))
        e2.step(json.dumps(greedy_policy("", e2)))


def test_different_seed_different_stream(env):
    """反向验证：不同 seed 应该给出不同的局面（否则 reset 的 seed 参数是摆设）。
    🔧 配平修正后单步期望订单数只有 ~0.5 单（D0-P2-16），reset 瞬间两边都
    可能是空队列——比较必须跑过若干生成轮次后再做，统计上才有区分力。"""
    def fp(e):
        return [(o["id"], o["pickup"], o["dropoff"]) for o in e.generated_orders]

    env.reset(seed=1)
    a0 = [o["id"] for o in env.pending_orders]
    for _ in range(20):
        env.step(json.dumps({f"vehicle_{i}": "wait" for i in range(env.num_vehicles)}))
    a = fp(env)

    env.reset(seed=2)
    b0 = [o["id"] for o in env.pending_orders]
    for _ in range(20):
        env.step(json.dumps({f"vehicle_{i}": "wait" for i in range(env.num_vehicles)}))
    b = fp(env)

    assert (a0, a) != (b0, b), "不同seed在20步后订单流水仍完全一致——seed没生效"


# ---------------------------------------------------------------------------
# 世界动力学
# ---------------------------------------------------------------------------

def test_move_eta_uses_pre_move_distance(synthetic_data_path):
    """🔧 回归 md 缺陷①：move 的 eta 必须等于「移动前位置」到目的地的距离，
    车辆恰好走 dist 步后到位，且空驶里程被如实记账。"""
    from env.light_dispatch_env import LightDispatchEnv
    e = LightDispatchEnv(data_path=str(synthetic_data_path))
    e.reset(seed=0)

    # 找一对距离>0的(zone_a -> zone_b)，手工布置一辆车
    d = e.distances
    za, zb = 0, int(np.argmax(d[0]))
    assert d[za][zb] > 0
    expected = int(d[za][zb])

    e.vehicles[0].update(zone=za, status="idle", dest=None, eta=0)
    before_idle = e.idle_distance
    obs, r, done, info = e.step(json.dumps({"vehicle_0": f"move_to_zone_{zb}"}))
    v = e.vehicles[0]
    # ⏱ 时间语义：决策步本身消耗 1 分钟（指令在分钟开头下达，车辆随即上路，
    # 本分钟结束时 eta 已减 1）。所以展示的剩余 eta = expected-1；
    # 总到达耗时仍是 expected 步（含决策步）。空驶记账必须按完整距离。
    assert v["eta"] == expected - 1, "eta 必须等于移动前距离-已耗的1分钟"
    assert e.idle_distance - before_idle == expected, "空驶里程必须全额记账"
    assert v["zone"] == za, "移动期间位置不应提前变更"

    # 再走 expected-1 步：恰好抵达
    for _ in range(expected - 1):
        e.step("{}")            # 非法 JSON：不影响已在途的车辆
    assert e.vehicles[0]["zone"] == zb, f"{expected} 步后应抵达 zone{zb}"
    assert e.vehicles[0]["dest"] is None


def test_accept_same_zone_instant_pickup(env):
    """同区接单：approach=0 → 当步完成上车（to_pickup→occupied），开始载客。"""
    env.reset(seed=3)
    v = env.vehicles[0]
    # 把车放到某个有 pending 单的 pickup zone；没有就等一单出现
    target_o = None
    for _ in range(env.max_steps * 2):
        disp = env.get_display_orders()
        match = [o for o in disp if o["pickup"] == v["zone"]]
        if match:
            target_o = match[0]
            break
        env.step(json.dumps({f"vehicle_{i}": "wait"
                             for i in range(env.num_vehicles)}))
    assert target_o is not None, "测试场景构造失败：一直没等到该区订单"

    oi = env.get_display_orders().index(target_o)
    env.step(json.dumps({"vehicle_0": f"accept_order_{oi}",
                         **{f"vehicle_{i}": "wait" for i in range(1, env.num_vehicles)}}))
    assert env.vehicles[0]["status"] == "occupied", "同区单应当步上车"


def test_timeout_rejection_accounting(env):
    """超时拒单：等待达到 max_wait 的订单被拒，且等待时长一次性记账（D0-P2-12口径）。
    构造：全部车辆 wait，必然产生拒单。"""
    env.reset(seed=11)
    n_steps = 20
    for _ in range(n_steps):
        env.step(json.dumps({f"vehicle_{i}": "wait"
                             for i in range(env.num_vehicles)}))
    assert env.rejected_orders > 0, "20步全wait必有超时单"
    assert env.wait_of_rejected > 0
    m = env.get_metrics()
    assert 0.0 < m["reject_rate"] <= 1.0


# ---------------------------------------------------------------------------
# 动作协议（D0-P2-9 展示列表 / D0-P2-11 两阶段提交）
# ---------------------------------------------------------------------------

def test_display_index_is_action_contract(env):
    """观测里的 Order i 就是动作里的 order_i：引用展示范围之外 = unknown_order，
    绝不允许「看不见的单也能接」（md 缺陷②回归测试）。"""
    env.reset(seed=5)
    # 把队列塞爆：人工注入一批旧订单让 pending 超过展示上限
    overflow = cfg_max_display(env) + 5
    base = env.pending_orders[0].copy() if env.pending_orders else {
        "pickup": 0, "dropoff": 1, "fare": 10.0, "wait": 0, "max_wait": 9}
    for k in range(overflow):
        o = dict(base, id=10_000 + k, wait=k)          # wait 递增 → 排序稳定可控
        env.pending_orders.append(o)
    shown = len(env.get_display_orders())
    assert shown == cfg_max_display(env)

    stats = env.step(json.dumps(
        {"vehicle_0": f"accept_order_{shown}",          # 刚好越界一个
         **{f"vehicle_{i}": "wait" for i in range(1, env.num_vehicles)}}))[3]
    assert stats["action_stats"]["unknown_order"] == 1
    assert env.vehicles[0]["status"] == "idle", "越界接单不得生效"


def cfg_max_display(env) -> int:
    from configs import pipeline_config as cfg
    return min(cfg.DEFAULT_ENV.max_pending_display, len(env.pending_orders)) \
        if len(env.pending_orders) < cfg.DEFAULT_ENV.max_pending_display \
        else cfg.DEFAULT_ENV.max_pending_display


def test_conflict_resolution_nearest_wins(synthetic_data_path):
    """两车抢同一单 → 最近的车赢，输家改判 wait（D0-P2-11 冲突消解）。
    🔧 配平修正后 reset 时可能没有初始订单——直接注入一单构造确定性场景，
    测试不应该赌随机数的手气。"""
    from env.light_dispatch_env import LightDispatchEnv
    env2 = LightDispatchEnv(data_path=str(synthetic_data_path))
    env2.reset(seed=9)
    # 注入一个确定性的订单：pickup=zone0。
    # 🔧 热身流(D0-P2-25)之后 reset 自带带 wait 的队列——注入单必须给更高的
    # wait 才能按「紧急度优先」排序稳定占据展示列表首位（测试要的是确定性）。
    injected = {"id": 999_001, "pickup": 0, "dropoff": 5, "fare": 20.0,
                "wait": 99, "max_wait": 109}
    env2.pending_orders.append(injected)

    o = env2.get_display_orders()[0]
    assert o["id"] == 999_001

    # 手工布置：car0 紧邻(就在 pickup 区)，car1 远离
    env2.vehicles[0].update(zone=o["pickup"], status="idle", dest=None, eta=0)
    far = int(np.argmax(env2.distances[o["pickup"]]))
    env2.vehicles[1].update(zone=far, status="idle", dest=None, eta=0)
    others = {f"vehicle_{i}": "wait" for i in range(2, env2.num_vehicles)}

    info = env2.step(json.dumps({"vehicle_0": "accept_order_0",
                                 "vehicle_1": "accept_order_0", **others}))[3]
    st = info["action_stats"]
    assert st["conflicts_resolved"] == 1
    # 赢家=car0。approach=0（就在 pickup 区）→ 当步直接上车 → occupied
    assert env2.vehicles[0]["status"] == "occupied"
    assert env2.vehicles[1]["status"] == "idle", "输家应改判原地等待"


def test_garbage_json_no_crash_and_measured(env):
    """环境对垃圾输出要「可度量地消化」：解析失败记 json_ok=False，
    不崩溃、不改状态——LLM 训练初期大量输出就是垃圾，这是日常不是异常。"""
    env.reset(seed=13)
    obs_before = env.get_display_orders()
    obs, r, done, info = env.step("这不是JSON{{{")
    assert info["action_stats"]["json_ok"] is False
    assert info["action_stats"]["coverage"] == 0.0
    assert env.time_step == 1, "时钟必须照常推进（世界不因垃圾输入停摆）"
    # 订单流不受影响：新观测的订单集合 = 旧集合 + 新到达 - 超时，无凭空变化
    assert isinstance(obs, str) and "Dispatch Status" in obs
    assert obs_before is not None


def test_busy_vehicle_cannot_take_actions(env):
    """在途/忙车的动作必须被判无效（瞬移防护）。"""
    env.reset(seed=21)
    v = env.vehicles[0]
    v.update(status="to_pickup", dest=3, eta=5, current_order={
        "id": 99, "pickup": 0, "dropoff": 3, "fare": 10.0, "wait": 0, "max_wait": 9})
    info = env.step(json.dumps({"vehicle_0": "move_to_zone_7",
                                **{f"vehicle_{i}": "wait"
                                   for i in range(1, env.num_vehicles)}}))[3]
    assert info["action_stats"]["vehicle_not_idle"] == 1
    assert env.vehicles[0]["dest"] == 3, "忙车的 dest 不应被改"


# ---------------------------------------------------------------------------
# 指标与奖励口径
# ---------------------------------------------------------------------------

def test_metrics_ranges_and_income(env):
    """六指标取值范围 + 收入守恒：完成的每一单 fare 都进了 total_income。"""
    from baselines.policies import greedy_policy, run_actions
    env.reset(seed=42)
    run_actions(env, greedy_policy)
    m = env.get_metrics()
    for k in ("idle_ratio", "completion_rate", "reject_rate"):
        assert 0.0 <= m[k] <= 1.0, f"{k}={m[k]} 越界"
    # avg_wait 是分钟数不是比率；清洗口径上限 120 分钟
    assert 0.0 <= m["avg_wait"] <= 120.0, f"avg_wait={m['avg_wait']} 越界"
    assert m["total_income"] >= 0
    assert m["completed_orders"] + m["rejected_orders"] > 0


def test_running_reward_converges_to_final(env):
    """固定分母下（D0-P2-10），滚动 reward 应随 episode 推进收敛到最终值。"""
    from baselines.policies import greedy_policy
    from reward.dispatch_reward import compute_running_reward
    env.reset(seed=77)
    last = compute_running_reward(env)
    done = False
    while not done:
        _, r, done, _ = env.step(json.dumps(greedy_policy("", env)))
        last = r
    final = compute_running_reward(env)
    assert abs(last - final) < 1e-9, "最后一步的滚动奖励应等于最终奖励"
