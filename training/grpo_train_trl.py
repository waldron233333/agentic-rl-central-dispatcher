# -*- coding: utf-8 -*-
"""
grpo_train_trl.py —— GRPO 主训练：Central Dispatcher 的试错学习（§6.3）
=======================================================================

rollout 设计（本项目最核心的一个决定，面试必讲）：

    GRPO 需要「同一 prompt 的 num_generations 个回答」互为 baseline 比优劣。
    对调度任务，一个"回答"只是一个 60 步 episode 的第一步动作——
    怎么给第一步打分？

    方案（计划文档 §6.4「Episode 补齐」）：固定初始局面(seed)后，
      LLM 的候选动作 A_i 接管第 1 步，剩余 59 步由 Greedy 策略补齐，
      episode 结束后的多目标得分就是 A_i 的 reward。
    这样组内 4 个样本的差异**只来自第一步动作**——信用分配干净，
    这是「为什么不用 step-level reward」的答案：单步奖励（比如接了单）
    学不到"这单该不该接"（要看它是否耽误了更贵的单）。

    前提条件是环境的 bit-exact 重放（DEVLOG D0-P2-5）：
    同 seed ⇒ 同订单流 ⇒ 组内对比才是公平的。

reward 合成：
    total = episode_reward(世界结果) + format_shaping(输出格式)
    格式与结果分开计算——世界不知道也不关心 JSON 长什么样（D0-P2-14 分级惩罚）。

用法：
    python training/grpo_train_trl.py --smoke-test --cpu          # 本地接线验证
    python training/grpo_train_trl.py --base-model outputs/sft_model/final
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs import pipeline_config as cfg                  # noqa: E402
from data.build_sft_data import SYSTEM_PROMPT               # noqa: E402
from env.light_dispatch_env import LightDispatchEnv         # noqa: E402
from reward.dispatch_reward import (episode_reward_from_stats,   # noqa: E402
                                    format_shaping)
from training.common import (attach_lora, load_base_model,  # noqa: E402
                             load_tokenizer, setup_logging)

# 全局统计器：reward 闭包每次调用累计，train() 结束后打印——
# 训练中模型输出的格式健康度一目了然（GRPO 调参的第一依据）
REWARD_STATS = Counter()


# ---------------------------------------------------------------------------
# 输出解析：从 LLM 自由发挥的文本里抢救 JSON
# ---------------------------------------------------------------------------

def extract_json_span(text: str) -> str:
    """提取首个 '{' 到最后一个 '}' 的子串。
    为什么不做严格 schema 校验：训练早期模型会输出 markdown 围栏、前后缀解释，
    一律判死会把「格式基本对但啰嗦」和「完全乱写」混为一谈，浪费梯度。
    抢救失败时返回原文，交给环境按垃圾处理（可度量地消化）。"""
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        return text[start:end + 1]
    return text


def rollout_first_step_reward(completion_text: str, seed: int,
                              greedy_fill=True) -> float:
    """单个样本的完整评估：
      1) 重放初始局面 → LLM 文本抢救出 JSON → 执行第 1 步；
      2) Greedy 补齐到 episode 结束；
      3) 世界结果分 + 格式分。"""
    env = LightDispatchEnv()
    env.reset(seed=seed)

    payload = extract_json_span(completion_text)
    _, _, _, info = env.step(payload)
    st = info["action_stats"]

    if greedy_fill:
        from baselines.policies import get_policy, run_actions
        run_actions(env, get_policy("greedy"))
    else:
        while env.time_step < env.max_steps:
            env.step("{}")

    # 统计口径：格式合规率 / 动作丢弃原因分布（打印在 train 结束）
    REWARD_STATS["n"] += 1
    REWARD_STATS["json_ok"] += int(st["json_ok"])
    for k in ("unknown_action", "unknown_order", "vehicle_not_idle",
              "conflicts_resolved"):
        REWARD_STATS[k] += st.get(k, 0)

    world = episode_reward_from_stats({
        "total_income": env.total_income,
        "wait_of_completed": env.wait_of_completed,
        "wait_of_rejected": env.wait_of_rejected,
        "idle_distance": env.idle_distance,
        "completed_orders": env.completed_orders,
        "rejected_orders": env.rejected_orders,
    })
    fmt = format_shaping(st["json_ok"], st["coverage"])
    REWARD_STATS["world_sum"] += world
    REWARD_STATS["fmt_sum"] += fmt
    return world + fmt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default=None,
                    help="通常指向 SFT adapter 目录（冷启动后接 GRPO）")
    ap.add_argument("--output-dir", type=Path,
                    default=cfg.DEFAULT_GRPO.output_dir)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    log_path = setup_logging("grpo_trl")
    print(f"📄 日志: {log_path}")

    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    gcfg = cfg.DEFAULT_GRPO
    tok = load_tokenizer(args.base_model)

    # ---- 训练 prompts：不同 seed = 不同初始局面（prompt 多样性=策略泛化） ----
    rows = []
    for i in range(gcfg.num_prompts):
        seed = cfg.GRPO_SEED_OFFSET + i
        env = LightDispatchEnv()
        obs = env.reset(seed=seed)
        rows.append({
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": obs},
            ],
            "seed": seed,        # 额外列会被 TRL 按名注入 reward 函数
        })
    ds = Dataset.from_list(rows)

    def trl_reward(completions, seed=None, **kwargs):
        """TRL 约定：返回 list[float]，长度=len(completions)。
        🟡 P1 review-R5 教训：completion 可能是字符串或消息列表，统一归一化。"""
        rewards = []
        for c, s in zip(completions, seed):
            text = c if isinstance(c, str) else "".join(
                m.get("content", "") for m in c if isinstance(m, dict))
            rewards.append(rollout_first_step_reward(text, int(s)))
        return rewards

    model = load_base_model(args.base_model, args.smoke_test, args.cpu)
    model = attach_lora(model, args.smoke_test)
    if args.cpu:
        model = model.float()

    targs = GRPOConfig(
        output_dir=str(args.output_dir),
        max_steps=args.max_steps or (2 if args.smoke_test else gcfg.total_steps),
        # 🔴 P1 review-R4 教训：TRL 要求 batch×accum 能被 num_generations 整除。
        per_device_train_batch_size=2 if args.smoke_test else gcfg.per_device_batch_size,
        gradient_accumulation_steps=1 if args.smoke_test else gcfg.grad_accum,
        learning_rate=gcfg.learning_rate,
        num_generations=2 if args.smoke_test else gcfg.num_generations,
        temperature=gcfg.temperature,
        top_p=gcfg.top_p,
        # 🔴 P1 review-R11 教训：TRL 1.x 的 GRPOConfig 没有 max_prompt_length
        max_completion_length=(64 if args.smoke_test
                               else cfg.DEFAULT_MODEL.max_completion_length),
        beta=gcfg.kl_coef,
        logging_steps=1 if args.smoke_test else 10,
        save_steps=10_000_000 if args.smoke_test else 50,
        bf16=(not args.cpu) and __import__("torch").cuda.is_available(),
        gradient_checkpointing=not args.smoke_test,
        report_to="tensorboard",
        use_vllm=not args.cpu and not args.smoke_test,  # CPU 冒烟必须关 vLLM 后端
    )

    trainer = GRPOTrainer(model=model, args=targs, train_dataset=ds,
                          reward_funcs=[trl_reward], processing_class=tok)
    trainer.train()
    trainer.save_model(str(args.output_dir / "final"))

    n = max(REWARD_STATS["n"], 1)
    print("\n===== Rollout 体检（训练全程累计） =====")
    print(f"样本数={n}  JSON合规率={REWARD_STATS['json_ok'] / n:.1%}")
    print(f"平均世界分={REWARD_STATS['world_sum'] / n:+.4f}  "
          f"平均格式分={REWARD_STATS['fmt_sum'] / n:+.4f}")
    print(f"无效动作: unknown_action={REWARD_STATS['unknown_action']} "
          f"unknown_order={REWARD_STATS['unknown_order']} "
          f"busy_vehicle={REWARD_STATS['vehicle_not_idle']} "
          f"抢单消解={REWARD_STATS['conflicts_resolved']}")
    print(f"✅ TRL-GRPO adapter: {args.output_dir / 'final'}")
    print("下一步: python training/merge_lora.py --adapter "
          f"{args.output_dir / 'final'} --tag grpo 后跑 evaluation/evaluate.py")


if __name__ == "__main__":
    main()
