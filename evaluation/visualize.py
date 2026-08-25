# -*- coding: utf-8 -*-
"""
visualize.py —— 结果可视化（§7.3）：四张图 + 自动汇总
======================================================
1) baseline_comparison.png  三基线+模型的六指标对比（简历/报告主图）
2) training_reward_curve.png GRPO 训练 reward 曲线（从 trainer_state.json 提取）
3) zone_heatmap.png          车辆-zone 驻留热力图（策略是否学会"蹲热点"的直觉证据）
4) shock_robustness.png      需求冲击下各策略的收入保持率（若跑了 --shock 评估）

设计原则：任何输入缺失就跳过对应图并告警，绝不因缺文件整批失败——
评估产物是逐日累积的，图应该跟着数据长出来。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib                                          # noqa: E402
matplotlib.use("Agg")                                      # 无显示环境出图
import matplotlib.pyplot as plt                            # noqa: E402
import numpy as np                                         # noqa: E402

from configs import pipeline_config as cfg                 # noqa: E402
from env.light_dispatch_env import LightDispatchEnv        # noqa: E402

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC",
                                   "Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def _load_json(path: Path):
    if not path.exists():
        print(f"⚠️ 跳过（缺 {path.name}）")
        return None
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 图1：基线对比
# ---------------------------------------------------------------------------

def plot_baseline_comparison() -> None:
    """把 outputs/baseline_metrics_*.json 与 eval_model*.json 汇成一张分组柱状图。
    🔴 review 修正两处数据卫生问题：
      ① 不同 tag（synthetic/nyc_real）的结果键名都是 greedy/random/fixed_zone，
         直接合并会互相覆盖 —— 系列名必须带 tag；
      ② eval_model_smoke_first_step.json 是链路冒烟的乱码模型结果，
         混进正式对比图会把图毁掉 —— 按 'smoke' 关键字过滤。"""
    series = {}
    for f in sorted(cfg.OUTPUT_DIR.glob("baseline_metrics_*.json")):
        d = _load_json(f)
        if not d:
            continue
        tag = f.stem.replace("baseline_metrics_", "")
        for pol, r in d["results"].items():
            series[f"{pol}[{tag}]"] = r
    for f in sorted(cfg.OUTPUT_DIR.glob("eval_model*.json")):
        d = _load_json(f)
        if d and not d.get("shock") and "smoke" not in f.stem:
            series[d.get("name", f.stem)] = d["results"]
    if len(series) < 2:
        print("⚠️ 对比数据不足（需要 ≥2 个后端的结果），跳过图1")
        return

    metrics = [("total_income", "平台总收入"),
               ("completion_rate", "订单完成率"),
               ("idle_ratio", "空驶率"),
               ("avg_wait", "平均等待(min)")]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    names = list(series)
    for ax, (key, label) in zip(axes, metrics):
        means = [series[n]["aggregate"][key]["mean"] for n in names]
        stds = [series[n]["aggregate"][key].get("std", 0) for n in names]
        ax.bar(range(len(names)), means, yerr=stds, capsize=4,
               color=plt.cm.tab10(np.arange(len(names)) % 10))
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([n.replace("model_", "") for n in names],
                           rotation=30, ha="right", fontsize=9)
        ax.set_title(label)
    fig.suptitle("调度策略对比（误差棒=episode间标准差）")
    fig.tight_layout()
    out = cfg.FIGURE_DIR / "baseline_comparison.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"✅ {out}")


# ---------------------------------------------------------------------------
# 图2：训练曲线
# ---------------------------------------------------------------------------

def plot_training_reward_curve() -> None:
    """从最新 checkpoint 的 trainer_state.json 提取 log_history 画 reward 曲线。
    TRL 把每步 logging 的 rewards/.../mean 都写进 log_history——
    不用自己埋点，读现成的就行（找日志先看 trainer_state 是个好习惯）。"""
    ckpts = sorted(cfg.DEFAULT_GRPO.output_dir.glob("checkpoint-*"),
                   key=lambda p: int(p.name.split("-")[-1]))
    state_file = None
    if ckpts:
        state_file = ckpts[-1] / "trainer_state.json"
    final_state = cfg.DEFAULT_GRPO.output_dir / "final" / "trainer_state.json"
    if final_state.exists():
        state_file = final_state
    d = _load_json(state_file) if state_file else None
    if not d:
        print("⚠️ 跳过图2（没找到 trainer_state.json——GRPO 还没在服务器跑过）")
        return

    hist = [h for h in d.get("log_history", []) if "reward" in h]
    if not hist:
        print("⚠️ log_history 里没有 reward 字段，跳过图2")
        return
    steps = [h["step"] for h in hist]
    rewards = [h["reward"] for h in hist]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(steps, rewards, alpha=0.35, label="per-log")
    win = max(len(rewards) // 20, 1)
    smooth = np.convolve(rewards, np.ones(win) / win, mode="valid")
    ax.plot(steps[win - 1:], smooth, lw=2, label=f"moving-avg({win})")
    ax.set_xlabel("trainer step")
    ax.set_ylabel("episode reward (world+format)")
    ax.set_title("GRPO 训练奖励曲线")
    ax.legend()
    fig.tight_layout()
    out = cfg.FIGURE_DIR / "training_reward_curve.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"✅ {out}")


# ---------------------------------------------------------------------------
# 图3：车辆-zone 驻留热力图
# ---------------------------------------------------------------------------

def plot_zone_heatmap(episodes: int = 10, seed_offset: int = 2000) -> None:
    """Greedy vs Fixed-Zone 的车辆驻留分布。
    叙事点：如果 LLM 学会『热点预调度』，它的热力图应更像 Greedy 且更集中；
    Fixed-Zone 则是机械的均匀分块。用规则策略画参考系，LLM 版服务器上补。"""
    from baselines.policies import get_policy

    def dwell(policy_name):
        # 🔴 review 修正：车辆数从配置读，不再硬编码 5——改 EnvConfig 不用改这里
        n_v = cfg.DEFAULT_ENV.num_vehicles
        heat = np.zeros((n_v, cfg.DEFAULT_ENV.num_zones))
        policy = get_policy(policy_name)
        from baselines.policies import run_actions
        for s in range(episodes):
            env = LightDispatchEnv()
            env.reset(seed=seed_offset + s)

            done = False
            obs = ""
            while not done:
                # 每步记录当前各车位置（在途车记目的地）
                for vid, v in enumerate(env.vehicles):
                    z = v["dest"] if v["dest"] is not None else v["zone"]
                    heat[vid, z] += 1
                actions = policy(obs, env)
                obs, _, done, _ = env.step(json.dumps(actions))
        return heat / heat.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
    for ax, name in zip(axes, ["greedy", "fixed_zone"]):
        im = ax.imshow(dwell(name), aspect="auto", cmap="YlOrRd")
        ax.set_title(f"{name} 车辆-zone 驻留分布")
        ax.set_xlabel("zone")
        ax.set_ylabel("vehicle")
        fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    out = cfg.FIGURE_DIR / "zone_heatmap.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"✅ {out}")


# ---------------------------------------------------------------------------
# 图4：需求冲击鲁棒性（可选）
# ---------------------------------------------------------------------------

def plot_shock_robustness() -> None:
    """收入保持率 = 冲击局收入 / 正常局收入。越接近 1 越稳健。
    只有当同一后端同时有正常与冲击两份结果时才有意义。"""
    pairs = {}
    for f in sorted(cfg.OUTPUT_DIR.glob("eval_*_shock.json")):
        base_name = f.stem.replace("_shock", "")
        normal = cfg.OUTPUT_DIR / f"{base_name}.json"
        d_s, d_n = _load_json(f), _load_json(normal)
        if d_s and d_n:
            key = base_name.replace("eval_", "")
            r_s = d_s["results"]["aggregate"]["total_income"]["mean"]
            r_n = d_n["results"]["aggregate"]["total_income"]["mean"]
            if r_n > 0:
                pairs[key] = r_s / r_n
    if not pairs:
        print("⚠️ 跳过图4（没有成对的 shock/normal 评估结果）")
        return

    fig, ax = plt.subplots(figsize=(6.5, 4))
    names = list(pairs)
    vals = [pairs[n] for n in names]
    ax.bar(names, vals, color=plt.cm.tab10(np.arange(len(names)) % 10))
    ax.axhline(1.0, ls="--", c="gray", label="无影响基准")
    ax.set_ylabel("收入保持率 (shock/normal)")
    ax.set_title("需求冲击下的鲁棒性")
    ax.legend()
    fig.tight_layout()
    out = cfg.FIGURE_DIR / "shock_robustness.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"✅ {out}")


if __name__ == "__main__":
    cfg.ensure_dirs()
    plot_baseline_comparison()
    plot_training_reward_curve()
    plot_zone_heatmap()
    plot_shock_robustness()
    print("\n全部图表输出于 figures/")
