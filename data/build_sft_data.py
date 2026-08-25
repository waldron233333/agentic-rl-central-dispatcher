# -*- coding: utf-8 -*-
"""
build_sft_data.py —— Greedy 轨迹 → SFT 冷启动数据（§6.2）
==========================================================

冷启动要教给模型两件事：
  1) 输出协议：合法的 JSON 动作格式（这是硬前提，格式错了 reward 直接 -1）；
  2) 调度语法的"词汇"：accept_order_X / move_to_zone_X / wait 怎么组合使用。

老师就是 baselines/greedy_policy——它完成率 87%，动作永远合法，
是现成的「格式正确 + 行为尚可」的示范者。GRPO 之后再去学"比 Greedy 更好"。

💡 D0-P2-8 单轮化落地：每条轨迹拆成逐步样本 (system, obs_t) → action_t。
   观测是马尔可夫的（含决策所需的全部状态），历史上下文是冗余的。
   50 条轨迹 × ~60 步 = ~3000 条单轮样本，序列长度只有多轮对话的 1/8。

数据卫生（沿用 P1 D0-26 的教训）：SFT 用 train 种子段 [0, sft_trajectories)，
评估用 [1000, ...) 段——**训练和评测永远不共享局面**，写死在两个脚本的默认值里。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baselines.policies import get_policy                   # noqa: E402
from configs import pipeline_config as cfg                  # noqa: E402
from env.light_dispatch_env import LightDispatchEnv         # noqa: E402

SYSTEM_PROMPT = """You are an expert ride-hailing dispatcher.
Your task is to output global dispatch decisions based on current vehicle and order status.

Rules:
1. Each vehicle can only perform one action:
   - accept_order_X: accept order X (X is the order index shown in Pending Orders)
   - move_to_zone_X: drive empty to zone X (X is the zone index)
   - wait: stay idle or continue current trip
2. Prioritize orders that have been waiting longer to avoid timeout cancellation.
3. Empty driving incurs cost; let vehicles accept nearby orders or move to high-demand zones.
4. Output MUST be valid JSON covering ALL vehicles.

Example output:
{"vehicle_0": "accept_order_0", "vehicle_1": "move_to_zone_3",
 "vehicle_2": "wait", "vehicle_3": "wait", "vehicle_4": "wait"}"""


def collect_trajectories(n_traj: int):
    """跑 n_traj 条 Greedy 完整轨迹，收集全部 (obs, action_json) 步级对。
    返回 list[(seed, step, obs_text, action_json)]。"""
    policy = get_policy("greedy")
    steps = []
    for seed in range(n_traj):
        env = LightDispatchEnv()
        obs = env.reset(seed=cfg.SFT_SEED_OFFSET + seed)
        done = False
        while not done:
            action_json = json.dumps(policy(obs, env))
            steps.append((seed, env.time_step, obs, action_json))
            obs, _, done, _ = env.step(action_json)
    return steps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trajectories", type=int,
                    default=cfg.DEFAULT_DATA.sft_trajectories)
    ap.add_argument("--out", type=Path,
                    default=cfg.PROCESSED_DIR / "sft_dispatch.jsonl")
    args = ap.parse_args()

    steps = collect_trajectories(args.trajectories)

    # 动作类型分布统计：如果 move/wait/accept 严重失衡，说明 Greedy 或环境有偏
    act_types = Counter()
    for _, _, _, aj in steps:
        for act in json.loads(aj).values():
            act_types[act.split("_")[0] if act != "wait" else "wait"] += 1

    cfg.ensure_dirs()
    with open(args.out, "w", encoding="utf-8") as f:
        for seed, t, obs, action_json in steps:
            row = {
                # messages 格式与 P1 的 SFTDataset 兼容：最后一轮是 assistant 目标
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": obs},
                    {"role": "assistant", "content": action_json},
                ],
                # 元数据不入训练，但排查数据问题时救命
                "meta": {"episode_seed": cfg.SFT_SEED_OFFSET + seed, "step": t},
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    total = len(steps)
    print(f"✅ SFT 数据: {args.out}")
    print(f"   {args.trajectories} 条轨迹 → {total} 条单轮样本")
    print(f"   动作分布: {dict(act_types)}")
    print("   下一步: python training/sft_train.py --smoke-test --cpu")


if __name__ == "__main__":
    main()
