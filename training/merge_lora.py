# -*- coding: utf-8 -*-
"""
merge_lora.py —— LoRA adapter 合并导出完整模型（P1 review-R7 教训的继承）
=========================================================================
vLLM 的 LLM(model=path) 不认裸 PEFT adapter 目录；评估/verl 启动前先合并。

CPU 上合并（4B ≈ 16GB 内存），不占显存，训练间隙就能跑。

用法：
    python training/merge_lora.py --adapter outputs/sft_model/final --tag sft
    python training/merge_lora.py --adapter outputs/grpo_model/final --tag grpo
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs import pipeline_config as cfg      # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--base", default=None)
    ap.add_argument("--tag", default="merged", help="输出目录名 merged_<tag>")
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = args.base or cfg.DEFAULT_MODEL.model_name_or_path
    out = cfg.OUTPUT_DIR / f"merged_{args.tag}"

    print(f"▶ 基座: {base}\n▶ adapter: {args.adapter}")
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=dtype,
                                                 device_map="cpu",
                                                 trust_remote_code=True)
    model = PeftModel.from_pretrained(model, args.adapter)
    print("▶ merge_and_unload ...")
    model = model.merge_and_unload()

    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    tok = AutoTokenizer.from_pretrained(args.adapter, trust_remote_code=True)
    tok.save_pretrained(str(out))
    print(f"✅ 完整模型: {out}")


if __name__ == "__main__":
    main()
