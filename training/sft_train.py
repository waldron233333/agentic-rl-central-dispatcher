# -*- coding: utf-8 -*-
"""
sft_train.py —— SFT 冷启动训练（§6.4 技巧表第一行）
===================================================

任务：让基座学会「看调度观测 → 吐合法 JSON 动作」。
与项目一 SFT 的两点结构性差异：

1) 没有 RTM（Retrieved Token Masking）：P1 的 assistant 回复里嵌着环境执行结果
   （<execution_result> 段不计 loss）；P2 的 assistant 回复就是纯动作 JSON，
   没有任何需要 mask 的段——环境观测在 user 侧，天然不参与 loss。
   复杂度下降的原因要想清楚，而不是无脑照搬上一项目的技巧。

2) 样本是单轮的（D0-P2-8）：messages 固定 [system, user, assistant] 三条。
   prompt 段整体 -100 只学回答；completion = 动作 JSON + eos。

用法：
    python training/sft_train.py --smoke-test --cpu     # 本地接线验证
    python training/sft_train.py                        # 服务器正式训练(A800)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch                                            # noqa: E402
from torch.utils.data import Dataset                    # noqa: E402

from configs import pipeline_config as cfg              # noqa: E402
from training.common import (attach_lora, load_base_model,   # noqa: E402
                             load_tokenizer, setup_logging)


# ---------------------------------------------------------------------------
# 数据集：单轮样本 → input_ids/labels
# ---------------------------------------------------------------------------

class SFTDataset(Dataset):
    """组装流程（比 P1 简化：没有 RTM span 计算）：
      prompt_ids = chat_template(system+user, add_generation_prompt=True) → -100
      completion = assistant JSON + eos                                   → 正常
    """

    def __init__(self, path: Path, tokenizer, max_length: int,
                 limit: int | None = None):
        self.tok = tokenizer
        self.max_length = max_length
        self.rows = []
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if limit and i >= limit:
                    break
                self.rows.append(json.loads(line))
        assert self.rows, f"{path} 为空"

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        messages = row["messages"]
        assert len(messages) == 3 and messages[-1]["role"] == "assistant", \
            "P2 SFT 数据必须是 [system,user,assistant] 单轮结构（D0-P2-8）"
        tok = self.tok

        prompt_text = tok.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True)
        completion_text = messages[-1]["content"] + tok.eos_token

        prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
        comp_ids = tok(completion_text, add_special_tokens=False)["input_ids"]

        input_ids = (prompt_ids + comp_ids)[: self.max_length]
        labels = ([-100] * len(prompt_ids) + comp_ids)[: self.max_length]
        pad = self.max_length - len(input_ids)
        return {
            "input_ids": input_ids + [tok.pad_token_id] * pad,
            "labels": labels + [-100] * pad,
            "attention_mask": [1] * len(input_ids) + [0] * pad,
        }


class Collator:
    """预 padding 到定长后只需堆叠——简单路径最少 bug。"""

    def __call__(self, features):
        return {
            k: torch.tensor([f[k] for f in features], dtype=torch.long)
            for k in ("input_ids", "labels", "attention_mask")
        }


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path,
                    default=cfg.PROCESSED_DIR / "sft_dispatch.jsonl")
    ap.add_argument("--output-dir", type=Path, default=cfg.DEFAULT_SFT.output_dir)
    ap.add_argument("--base-model", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    log_path = setup_logging("sft_train")
    print(f"📄 日志: {log_path}")

    from transformers import Trainer, TrainingArguments

    scfg = cfg.DEFAULT_SFT
    tok = load_tokenizer(None if args.smoke_test else
                         (args.base_model or cfg.DEFAULT_MODEL.model_name_or_path))
    ds = SFTDataset(args.data, tok,
                    max_length=1024 if args.smoke_test else cfg.DEFAULT_MODEL.max_length_sft,
                    limit=args.limit or (8 if args.smoke_test else None))
    print(f"数据集: {args.data} → {len(ds)} 条样本")

    model = load_base_model(args.base_model, args.smoke_test, args.cpu)
    model = attach_lora(model, args.smoke_test)
    if args.cpu:
        model = model.float()

    targs = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs or (1 if args.smoke_test else scfg.num_epochs),
        per_device_train_batch_size=(1 if args.smoke_test
                                     else scfg.per_device_batch_size),
        gradient_accumulation_steps=1 if args.smoke_test else scfg.grad_accum,
        learning_rate=scfg.learning_rate,
        lr_scheduler_type=scfg.lr_scheduler,
        warmup_steps=0 if args.smoke_test else scfg.warmup_steps,
        logging_steps=1 if args.smoke_test else scfg.logging_steps,
        save_steps=10_000_000 if args.smoke_test else scfg.save_steps,
        bf16=(not args.cpu) and torch.cuda.is_available(),
        gradient_checkpointing=not args.smoke_test,
        report_to="tensorboard",
        optim="adamw_torch",
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )

    trainer = Trainer(model=model, args=targs, train_dataset=ds,
                      data_collator=Collator())
    trainer.train()

    final_dir = args.output_dir / "final"
    trainer.save_model(str(final_dir))          # PEFT 模型保存的是 adapter
    tok.save_pretrained(str(final_dir))
    print(f"✅ SFT adapter 已保存: {final_dir}")
    print(f"下一步: python training/grpo_train_trl.py --base-model {final_dir}")


if __name__ == "__main__":
    main()
