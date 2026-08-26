# -*- coding: utf-8 -*-
"""
run_baseline.py —— 三基线批量跑分（§7.2 Baseline对比 的落地）
=============================================================

跑什么：Greedy / Random / Fixed-Zone 各跑 N 个 episode（seeds=[EVAL_SEED_OFFSET, EVAL_SEED_OFFSET+N)，
聚合六指标的均值±标准差，存 JSON + 打表。种子段与 evaluate.py 的模型评估完全一致 ——
「model vs Greedy」必须是同一批局面上的配对比较（review-fix，见 DEVLOG）。

为什么值得单独一个脚本：
  1) 基线数字是 GRPO 成效的「分母」——训练完说"收入比 Greedy 高 x%"，
     这个 x% 从这里来；
  2) 它是环境的最严格冒烟测试：三个策略 × N 个 episode 全程无异常，
     比任何单测都更能暴露状态机漏洞（P1 的经验：Day 2 必须先有基线基准再训练，
     §10 风险表第二行）；
  3) 所有策略共用同一批 seeds——对照实验的唯一变量是策略本身。

用法：
    python baselines/run_baseline.py --episodes 20 --tag synthetic
    python baselines/run_baseline.py --episodes 50 --tag nyc_real   # 真实数据到位后
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs import pipeline_config as cfg                  # noqa: E402
from baselines.policies import get_policy, run_actions      # noqa: E402
from env.light_dispatch_env import LightDispatchEnv         # noqa: E402


def evaluate_policy(name: str, episodes: int) -> dict:
    """单策略 N episode 跑分。返回 {指标: {mean, std}} + 原始逐局数据。"""
    policy = get_policy(name)
    per_episode = []
    for seed in range(episodes):
        env = LightDispatchEnv()
        # 🔴 review-fix：原写 seed=seed（[0,N) 段），而 evaluate.py 的模型评估
        #    用 [EVAL_SEED_OFFSET, ...) 段 —— 两边不在同一批考卷上，跨种子比
        #    "收入高 x%" 会被 episode 间方差(±$30)污染；且旧段与 SFT 轨迹的
        #    种子重叠，基线数字有"在训练局面上自测"的嫌疑。统一到评估段。
        env.reset(seed=cfg.EVAL_SEED_OFFSET + seed)
        run_actions(env, policy)
        m = env.get_metrics()
        # JSON 合规率对基线无意义（它们天然输出合法 JSON），置 None 以示区分
        m["json_compliance"] = None
        per_episode.append(m)

    keys = ["total_income", "avg_wait", "idle_ratio",
            "completion_rate", "reject_rate"]
    agg = {}
    for k in keys:
        vals = [e[k] for e in per_episode]
        agg[k] = {"mean": round(statistics.mean(vals), 4),
                  "std": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0}
    return {"aggregate": agg, "per_episode": per_episode}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--tag", default="run", help="输出文件名后缀，如 synthetic/nyc_real")
    ap.add_argument("--policies", nargs="+",
                    default=["greedy", "random", "fixed_zone"])
    args = ap.parse_args()

    results = {}
    for name in args.policies:
        print(f"\n=== {name} × {args.episodes} episodes ===")
        results[name] = evaluate_policy(name, args.episodes)
        a = results[name]["aggregate"]
        print(f"  income={a['total_income']['mean']:8.2f} ± {a['total_income']['std']:.2f}   "
              f"wait={a['avg_wait']['mean']:6.3f} ± {a['avg_wait']['std']:.3f}")
        print(f"  idle%  ={a['idle_ratio']['mean']*100:7.2f} ± {a['idle_ratio']['std']*100:.2f}   "
              f"done% ={a['completion_rate']['mean']*100:6.2f} ± {a['completion_rate']['std']*100:.2f}"
              f"   reject%={a['reject_rate']['mean']*100:6.2f}")

    out = cfg.OUTPUT_DIR / f"baseline_metrics_{args.tag}.json"
    cfg.ensure_dirs()
    out.write_text(json.dumps(
        {"episodes": args.episodes, "results": results},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n✅ 已保存: {out}")


if __name__ == "__main__":
    main()
