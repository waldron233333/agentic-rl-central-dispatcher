# -*- coding: utf-8 -*-
"""
prepare_grpo_parquet.py —— 调度局面 → verl 要求的 parquet 格式（verl 备份链路）
===============================================================================
verl 数据约定（与 P1 同款三列）：
    prompt       list[{"role","content"}]
    data_source  str   → custom_reward_function 的 data_source 参数
    reward_model {"ground_truth": ...} → ground_truth 参数

调度任务里 reward 重放需要的全部信息就是 **seed**——环境参数都在配置文件里，
一个整数足以重建整个初始局面和订单流。这是 D0-P2-5 独立 RNG 设计的红利：
「状态可由种子重建」让数据集小到离谱（每条只有一个 int）。

TRL 主链路不经过本脚本（grpo_train_trl.py 内存中直接构建 Dataset）；
本脚本只在 verl 备份方案启动时使用。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd                                     # noqa: E402

from configs import pipeline_config as cfg              # noqa: E402
from data.build_sft_data import SYSTEM_PROMPT           # noqa: E402
from env.light_dispatch_env import LightDispatchEnv     # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-prompts", type=int,
                    default=cfg.DEFAULT_GRPO.num_prompts)
    ap.add_argument("--out", type=Path,
                    default=cfg.PROCESSED_DIR / "grpo_prompts.parquet")
    args = ap.parse_args()

    rows = []
    for i in range(args.num_prompts):
        seed = cfg.GRPO_SEED_OFFSET + i
        env = LightDispatchEnv()
        obs = env.reset(seed=seed)
        rows.append({
            "data_source": "dispatch",
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": obs},
            ],
            "ability": "dynamic_dispatch",
            "reward_model": {"ground_truth": json_dumps(seed)},
        })
    cfg.ensure_dirs()
    pd.DataFrame(rows).to_parquet(args.out)
    print(f"✅ {len(rows)} 条局面 → {args.out}")


def json_dumps(seed: int) -> str:
    import json
    return json.dumps({"seed": seed})


if __name__ == "__main__":
    main()
