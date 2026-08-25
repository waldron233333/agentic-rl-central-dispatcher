# -*- coding: utf-8 -*-
"""
light_dispatch_env.py —— 轻量网约车调度仿真环境（Central Dispatcher 的世界）
===========================================================================

设计原则（对应计划文档 §3.1/§3.2，含三处对原示例代码的修正）：

1) 状态文本化：全局状态渲染成自然语言，LLM 直接读——不需要状态编码器，
   这是「LLM as Agent」与经典 RL 最大的接口差异；
2) 动作 JSON 化：LLM 输出 {"vehicle_0": "accept_order_0", ...}，
   环境负责解析、校验、执行、并把「垃圾输出」转化为可度量的统计而非崩溃；
3) 独立 RNG（💡DEVLOG D0-P2-5）：所有随机性走 self.rng=default_rng(seed)。
   GRPO 需要「同一初始局面 bit-exact 重放」来对比不同第一步动作，
   全局 np.random 做不到这一点。

对计划文档示例的三处修正（⚠️DEVLOG D0-P2-6，面试可讲）：
  缺陷① move_to_zone 先改位置再算距离 → eta 恒为0（空驶瞬移）
         → 本实现统一用 dist(当前位置, 目的地)，再更新位置；
  缺陷② 观测只展示前5单但动作可索引全部订单（观测≠动作空间）
         → 展示列表重索引协议（D0-P2-9）：动作只允许引用展示列表下标；
  缺陷③ 多车并发抢同一单时 pop 行为未定义
         → 两阶段提交协议（D0-P2-11）：先校验出意向表，冲突就近消解，再执行。

时间语义：1 步 = 1 分钟。距离矩阵的单位就是分钟（预处理时由 km 折算），
所以 eta 直接等于距离值——单位统一是消灭 off-by-one bug 的第一利器。
"""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Any, Dict, List, Optional

import numpy as np

from configs import pipeline_config as cfg


# ---------------------------------------------------------------------------
# 仿真参数加载（带缓存）
# ---------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _load_sim_data(path: str) -> dict:
    """⚡ review 补的性能修复：GRPO 的 reward 每次重放都要构造 env，
    训练一步 = num_generations×batch 次构造 = 上千次磁盘读同一个 JSON。
    参数文件在训练期间不可变，lru_cache 一层就够。
    返回的 dict 被多个 env 共享——安全的前提是「只读不写」，
    env 在 __init__ 里对它做的全是拷贝（np.array/新 dict）。"""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# 环境主体
# ---------------------------------------------------------------------------

class LightDispatchEnv:
    """
    一个 episode = 晚高峰 60 分钟（max_steps 步），每步：
      1. 中央调度器（LLM 或 baseline 策略）看观测文本，给出全车队动作 JSON；
      2. 环境两阶段提交动作（校验 → 冲突消解 → 执行）；
      3. 世界推进：车辆移动 / 到达 / 接客 / 送客；
      4. 订单等待计时 + 超时拒单；
      5. 泊松过程生成新订单；
      6. 渲染下一步观测文本 + 返回累计奖励。

    用法：
        env = LightDispatchEnv(data_path="data/processed/zone_rates.json")
        obs = env.reset(seed=42)
        obs2, reward, done, info = env.step('{"vehicle_0": "wait", ...}')
    """

    def __init__(self, num_zones: Optional[int] = None,
                 num_vehicles: Optional[int] = None,
                 max_steps: Optional[int] = None,
                 data_path: Optional[str] = None,
                 enable_shock: Optional[bool] = None):
        ecfg = cfg.DEFAULT_ENV
        self.num_zones = num_zones or ecfg.num_zones
        self.num_vehicles = num_vehicles or ecfg.num_vehicles
        self.max_steps = max_steps or ecfg.max_steps

        # ---- 加载仿真参数（到达率/距离/费用）。合成 fallback 见 D0-P2-4 ----
        path = data_path or str(cfg.PROCESSED_DIR / "zone_rates.json")
        self.data_path = path                 # 留档：测试/日志需要重建同源环境
        try:
            data = _load_sim_data(path)
        except FileNotFoundError:
            # 数据还没生成？给一条可执行的报错而不是裸 traceback ——
            # 「报错信息要指向下一步动作」是最便宜的用户体验优化。
            raise FileNotFoundError(
                f"找不到仿真参数文件 {path}。先运行:\n"
                f"  python data/preprocess_nyc.py            # 有真实 NYC 数据时\n"
                f"  python data/preprocess_nyc.py --synthetic # 无数据时的合成模式")

        self.meta_source = data.get("meta", {}).get("source", "unknown")
        # 泊松 λ：每 zone 每分钟的期望订单数（key 是字符串，JSON 没有 int key）
        self.order_rates: Dict[int, float] = {
            int(k): float(v) for k, v in data["zone_rates"].items()}
        # 距离矩阵单位=分钟；费用矩阵单位=美元。np.array 化后支持矩阵式索引
        self.distances: np.ndarray = np.array(data["zone_distances_min"], dtype=np.int64)
        self.fares: np.ndarray = np.array(data["zone_fares"], dtype=np.float64)
        assert self.distances.shape == (self.num_zones, self.num_zones), \
            f"距离矩阵形状 {self.distances.shape} 与 num_zones={self.num_zones} 不符"

        # 需求冲击参数（鲁棒性测试 §7.2）：默认关闭，evaluate.py --shock 打开
        self.enable_shock = (enable_shock if enable_shock is not None
                             else ecfg.enable_shock)
        self.shock_zone = ecfg.shock_zone
        self.shock_start_step = ecfg.shock_start_step
        self.shock_multiplier = ecfg.shock_multiplier

        self.reset()

    # ------------------------------------------------------------------
    # reset / 观测
    # ------------------------------------------------------------------

    def reset(self, seed: Optional[int] = None) -> str:
        """重置环境。seed 相同 ⇒ 订单流完全相同（bit-exact 重放，见 D0-P2-5）。"""
        # 💡 default_rng 是 numpy 新一代 Generator API，序列稳定性有官方契约保证；
        #    旧的 np.random.seed 全局状态在多进程下会互相污染。
        self.rng = np.random.default_rng(seed)
        self.seed = seed

        self.time_step = 0
        self._next_order_id = 0

        # 车辆初始随机分布（注意：rng 消耗顺序固定 ⇒ 不影响订单流的可复现性）
        self.vehicles: List[Dict[str, Any]] = [
            {"zone": int(self.rng.integers(self.num_zones)),
             "status": "idle", "dest": None, "eta": 0, "current_order": None}
            for _ in range(self.num_vehicles)
        ]

        # ---- 统计口径（reward 与评估指标的唯一数据源）----
        self.pending_orders: List[Dict[str, Any]] = []
        # 全量订单流水（含被接走/被拒的）：可复现性测试与需求分析的数据源。
        # 注意与 pending_orders 的分工：pending 是"当前队列"（随动作变化），
        # generated 是"历史总量"（只由 seed 决定）——重放不变量的比较对象是后者。
        self.generated_orders: List[Dict[str, Any]] = []
        self.total_income = 0.0            # 平台总收入（完成单的 fare 之和）
        self.completed_orders = 0          # 完成单数
        self.rejected_orders = 0           # 超时被拒单数
        self.wait_of_completed = 0.0       # 完成单的乘客等待时间总和（下单→上车）
        self.wait_of_rejected = 0.0        # 拒单的乘客等待时间总和（下单→取消）
        self.idle_distance = 0             # 无客行驶总里程（reposition + approach，D0-P2-12）
        self.loaded_distance = 0           # 载客行驶总里程（pickup→dropoff）
        self.action_stats_log: List[Dict[str, Any]] = []  # 每步动作解析诊断（JSON合规率的数据源）

        # 开局先生成一批订单：否则第一步观测为空，LLM 只能干等，浪费一个决策点。
        # 💡 D0-P2-25 热身流：模拟 warmup_minutes 分钟的「历史需求」——
        # 每模拟一分钟，队列全体等待+1、超时者淘汰。⚠️ 热身期的超时**不计入**
        # rejected_orders：episode 的统计从调度器接手那一刻才开始（口径干净），
        # 但它们仍留在 generated_orders 流水里（需求分析可见）。
        for _ in range(cfg.DEFAULT_ENV.warmup_minutes):
            self.pending_orders.extend(self._generate_orders())
            survived = []
            for o in self.pending_orders:
                o["wait"] += 1
                if o["wait"] < o["max_wait"]:
                    survived.append(o)
            self.pending_orders = survived
        return self._render_obs()

    def _generate_orders(self) -> List[Dict[str, Any]]:
        """泊松过程生成新订单。rng 调用次数只取决于 zone 数和抽到的订单数，
        与动作无关 ⇒ 同一 seed 下订单流恒定（GRPO 重放的基石）。"""
        orders = []
        lo, hi = cfg.DEFAULT_ENV.order_max_wait_range
        for z in range(self.num_zones):
            # 缺失 zone 的回退必须是 0（无数据=无需求）。🔴 review 修正：
            # 曾写 0.3 —— 那是标定前（总预算≈3单/分）的陈旧数字；现在总预算
            # 才 0.35 单/分，一个缺失 zone 回退 0.3 就能吃掉几乎全部预算，
            # 且只在 JSON 缺 key 时触发，是最阴险的那类「配置不全才现形」的地雷。
            lam = self.order_rates.get(z, 0.0)
            # 需求冲击：开启时指定步之后某 zone 的 λ 翻倍（测策略的动态适应能力）
            if (self.enable_shock and z == self.shock_zone
                    and self.time_step >= self.shock_start_step):
                lam *= self.shock_multiplier
            n = int(self.rng.poisson(lam))
            for _ in range(n):
                # 目的地均匀随机——真实 OD 分布更偏向机场/商业区，
                # 但对本项目验证「调度学习」这一目标，均匀目的地已足够且更可控
                dropoff = int(self.rng.integers(self.num_zones))
                if dropoff == z:  # 同区单跳过：距离为0没有调度意义
                    continue
                order = {
                    "id": self._next_order_id,          # 全局唯一 id（日志追溯用）
                    "pickup": z,
                    "dropoff": dropoff,
                    "fare": float(self.fares[z][dropoff]),
                    "wait": 0,                          # 已等待分钟数
                    "max_wait": int(self.rng.integers(lo, hi)),  # 超时即取消
                }
                self.generated_orders.append(order)     # 流水记账（见 reset 注释）
                orders.append(order)
                self._next_order_id += 1
        return orders

    # ------------------------------------------------------------------
    # 观测渲染（LLM 的「眼睛」）
    # ------------------------------------------------------------------

    def get_display_orders(self) -> List[Dict[str, Any]]:
        """展示列表 = pending 按 wait 降序（最紧急在前）截前 N 条。
        ⚠️ 这是观测与动作共享的「契约列表」（D0-P2-9）：
        动作里 Order i 一律指本列表下标，step() 校验时也用本函数取同一份。"""
        ranked = sorted(self.pending_orders,
                        key=lambda o: (-o["wait"], o["id"]))
        return ranked[: cfg.DEFAULT_ENV.max_pending_display]

    def _render_obs(self) -> str:
        """把全局状态渲染成 LLM 可读的自然语言。
        写观测格式的三原则：
          1) 决策所需字段一个不能少（位置/状态/eta/等待时间/费用）；
          2) 一行一个实体（车/单），方便模型逐行扫描对齐；
          3) 结尾明确输出协议（JSON schema + 合法动作清单），少一次格式试错。"""
        disp = self.get_display_orders()
        lines = [f"=== Dispatch Status (Step {self.time_step}/{self.max_steps}) ==="]

        total = len(self.pending_orders)
        lines.append(f"Pending Orders: {total} total"
                     + (f" (showing {len(disp)} most urgent)" if total > len(disp) else ""))
        for i, o in enumerate(disp):
            lines.append(
                f"  Order{i}: zone{o['pickup']}->zone{o['dropoff']}, "
                f"${o['fare']:.1f}, waited {o['wait']}min"
                f" (cancel in {max(o['max_wait'] - o['wait'], 0)}min)")

        lines.append("Vehicle Status:")
        for vid, v in enumerate(self.vehicles):
            loc = f"zone{v['zone']}"
            if v["dest"] is not None:
                loc += f" (heading to zone{v['dest']}, {v['eta']}min left)"
            lines.append(f"  Car{vid}: {loc}, {v['status']}")

        # 输出协议内嵌在观测里：SFT 冷启动前模型不知道要吐什么格式
        lines.append(
            "\nOutput dispatch decisions as JSON covering ALL "
            f"{self.num_vehicles} vehicles:")
        lines.append('{"vehicle_0": "<action>", "vehicle_1": "<action>", ...}')
        lines.append("Valid actions per vehicle:")
        lines.append("  accept_order_X  (only if idle; X = index above)")
        lines.append("  move_to_zone_X  (only if idle; X = zone index 0-"
                     f"{self.num_zones - 1})")
        lines.append("  wait            (always valid)")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # step：动作解析 → 两阶段提交 → 世界推进
    # ------------------------------------------------------------------

    def step(self, action_json: str):
        # ---------- 阶段〇：JSON 解析 ----------
        stats = {"json_ok": False, "n_actions": 0, "dup_keys": 0,
                 "invalid_vehicle": 0, "vehicle_not_idle": 0,
                 "unknown_action": 0, "unknown_order": 0,
                 "conflicts_resolved": 0, "coverage": 0.0}
        actions: Dict[int, str] = {}
        raw = (action_json or "").strip()
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                stats["json_ok"] = True
        except (json.JSONDecodeError, ValueError):
            parsed = {}
        if not isinstance(parsed, dict):
            parsed = {}

        # ---------- 阶段一：校验（不修改任何状态，只产意向表） ----------
        disp = self.get_display_orders()
        for k, act in parsed.items():
            try:
                vid = int(str(k).replace("vehicle_", ""))
            except ValueError:
                continue                      # 键名都不是 vehicle_N，直接丢弃
            if not (0 <= vid < self.num_vehicles):
                stats["invalid_vehicle"] += 1
                continue
            if vid in actions:
                stats["dup_keys"] += 1        # 同一辆车给了两个动作，取后者
            actions[vid] = str(act).strip()
        stats["n_actions"] = len(actions)

        intents: Dict[int, Dict[str, Any]] = {}   # vid -> {type, target, ...}
        for vid, act in actions.items():
            v = self.vehicles[vid]
            # 「可调度」判定与基线策略的 is_busy 保持同一份语义：
            # 空驶在途的车（idle 但 dest 非空）不接受新指令，否则会瞬移+重复计程
            schedulable = v["status"] == "idle" and v["dest"] is None
            if act == "wait":
                intents[vid] = {"type": "wait"}
            elif act.startswith("accept_order_"):
                if not schedulable:
                    stats["vehicle_not_idle"] += 1    # 忙车接单 = 无效动作
                    continue
                try:
                    oi = int(act.split("_")[-1])
                except ValueError:
                    stats["unknown_action"] += 1
                    continue
                if not (0 <= oi < len(disp)):
                    stats["unknown_order"] += 1       # 引用了展示列表之外的单
                    continue
                intents[vid] = {"type": "accept", "order_idx": oi}
            elif act.startswith("move_to_zone_"):
                if not schedulable:
                    stats["vehicle_not_idle"] += 1
                    continue
                try:
                    z = int(act.split("_")[-1])
                except ValueError:
                    stats["unknown_action"] += 1
                    continue
                if not (0 <= z < self.num_zones):
                    stats["unknown_action"] += 1
                    continue
                intents[vid] = {"type": "move", "zone": z}
            else:
                stats["unknown_action"] += 1          # 语法学了但没学对的动作

        # ---------- 冲突消解：多车抢一单 → 给最近的车（平手给小编号） ----------
        claims: Dict[int, List[int]] = {}             # order_idx -> [vid, ...]
        for vid, it in intents.items():
            if it["type"] == "accept":
                claims.setdefault(it["order_idx"], []).append(vid)
        for oi, vids in claims.items():
            if len(vids) > 1:
                winner = min(vids, key=lambda v_: (
                    self.distances[self.vehicles[v_]["zone"]][disp[oi]["pickup"]], v_))
                for loser in vids:
                    if loser != winner:
                        intents[loser] = {"type": "wait"}   # 输家改判原地等待
                        stats["conflicts_resolved"] += 1

        stats["coverage"] = len(intents) / self.num_vehicles  # JSON 覆盖率（漏车惩罚的依据）

        # ---------- 阶段二：提交（唯一改状态的地方） ----------
        for vid, it in sorted(intents.items()):
            v = self.vehicles[vid]
            if it["type"] == "accept":
                # 从 pending 里摘掉这单（展示列表只是 pending 的视图，按 id 删除最稳）
                order = disp[it["order_idx"]]
                self.pending_orders.remove(order)
                approach = int(self.distances[v["zone"]][order["pickup"]])
                self.idle_distance += approach          # 接客途中的空驶（D0-P2-12）
                v["status"] = "to_pickup"
                v["dest"] = order["pickup"]
                v["eta"] = approach
                v["current_order"] = order
                order["assigned_vehicle"] = vid
            elif it["type"] == "move":
                z = it["zone"]
                if z != v["zone"]:
                    # 🔧 修正 md 缺陷①：必须用「移动前的位置」查距离，再更新位置。
                    travel = int(self.distances[v["zone"]][z])
                    self.idle_distance += travel
                    v["status"] = "idle"                # 保持 idle，但进入移动状态
                    v["dest"] = z                       # dest 非 None 时观测会显示在途
                    v["eta"] = travel
            # wait：什么都不做

        # ---------- 世界推进：移动/到达/接驳/送达 ----------
        for v in self.vehicles:
            if v["dest"] is None:
                continue
            if v["eta"] > 0:
                v["eta"] -= 1
            if v["eta"] <= 0:
                v["zone"] = v["dest"]
                v["dest"] = None
                if v["status"] == "to_pickup":
                    # 到达上车点：乘客上车（此刻记录等待时长——口径=下单到上车）
                    order = v["current_order"]
                    self.wait_of_completed += order["wait"]
                    v["status"] = "occupied"
                    v["dest"] = order["dropoff"]
                    v["eta"] = int(self.distances[order["pickup"]][order["dropoff"]])
                elif v["status"] == "occupied":
                    # 到达目的地：收入入账、完成数 +1
                    self.total_income += v["current_order"]["fare"]
                    self.loaded_distance += int(
                        self.distances[v["current_order"]["pickup"]]
                                      [v["current_order"]["dropoff"]])
                    self.completed_orders += 1
                    v["status"] = "idle"
                    v["current_order"] = None

        # ---------- 等待计时 + 超时拒单 ----------
        still_pending = []
        for o in self.pending_orders:
            o["wait"] += 1
            if o["wait"] >= o["max_wait"]:
                self.rejected_orders += 1
                self.wait_of_rejected += o["wait"]      # 乘客等到取消为止的时间
            else:
                still_pending.append(o)
        self.pending_orders = still_pending

        # ---------- 新订单到达（出现在下一帧观测里） ----------
        self.pending_orders.extend(self._generate_orders())

        # ---------- 推进时钟 & 收尾 ----------
        self.time_step += 1
        done = self.time_step >= self.max_steps
        self.action_stats_log.append(stats)

        from reward.dispatch_reward import compute_running_reward
        reward = compute_running_reward(self)
        info = {"action_stats": stats}
        return self._render_obs(), reward, done, info

    # ------------------------------------------------------------------
    # 评估指标聚合（评估层与 reward 层共用同一份口径）
    # ------------------------------------------------------------------

    def get_metrics(self) -> Dict[str, float]:
        """episode 结束后的六指标（§7.1 表）。全部基于本环境的统计字段，
        不引入第二个计数来源——指标打架是最难查的事故。"""
        served = self.completed_orders + self.rejected_orders
        total_dist = self.idle_distance + self.loaded_distance
        total_wait = self.wait_of_completed + self.wait_of_rejected
        return {
            "total_income": round(self.total_income, 2),
            "avg_wait": round(total_wait / served, 3) if served else 0.0,
            # 空驶率 = 无客里程 / 总里程（D0-P2-12 口径）
            "idle_ratio": round(self.idle_distance / total_dist, 4) if total_dist else 0.0,
            # 完成率分母=完成+拒单（还在队列里的既没完成也没拒，不算失败也不算成功）
            "completion_rate": round(
                self.completed_orders / served, 4) if served else 0.0,
            "reject_rate": round(self.rejected_orders / served, 4) if served else 0.0,
            "completed_orders": self.completed_orders,
            "rejected_orders": self.rejected_orders,
        }
