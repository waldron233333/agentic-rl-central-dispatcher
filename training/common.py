# -*- coding: utf-8 -*-
"""
common.py —— 训练侧公共工具（与项目一同构：模型/分词器加载、LoRA、冒烟构造）
============================================================================

为什么从项目一复制而不是跨仓库 import：
    两个仓库要独立提交/独立展示，跨 repo import 会让任何一个都无法单独运行。
    这 ~120 行是「技术栈复用」的正确形态——复制已知稳定的代码，
    而不是制造一个脆弱的共享依赖。改动时两边的差异也一目了然。

--smoke-test 的意义（P1 已验证的开发习惯，原样继承）：
    微型随机权重模型走通 dataloader → forward → loss → backward 全链路。
    验证的是**我们的代码**，不是模型能力——把「代码对不对」和「效果好不好」
    两类问题解耦，服务器时间紧张时这是最重要的保险丝。

本地冒烟的分词器来源：
    export LOCAL_TOKENIZER_DIR=<modelscope缓存快照目录>（只含 tokenizer 文件，~11MB）
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs import pipeline_config as cfg      # noqa: E402


def load_tokenizer(model_name_or_path: str | None = None):
    """分词器加载优先级（与 P1 相同）：
    显式参数 > $LOCAL_TOKENIZER_DIR > 配置的服务器权重目录 > HF 在线名(2507版)。"""
    import os
    from transformers import AutoTokenizer

    name = (model_name_or_path
            or os.environ.get("LOCAL_TOKENIZER_DIR")
            or cfg.DEFAULT_MODEL.model_name_or_path)
    try:
        tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    except OSError:
        print(f"⚠️ 本地路径 {name} 不存在，回退到 {cfg.DEFAULT_MODEL.hf_fallback}")
        tok = AutoTokenizer.from_pretrained(cfg.DEFAULT_MODEL.hf_fallback,
                                            trust_remote_code=True)
    if tok.pad_token is None:                   # Qwen 系列 pad=eos 常规操作
        tok.pad_token = tok.eos_token
    return tok


def load_base_model(model_name_or_path: str | None, smoke_test: bool, cpu: bool):
    """按需返回真模型或冒烟小模型。bf16 只在 CUDA 上开。"""
    import torch
    from transformers import AutoModelForCausalLM

    if smoke_test:
        # 🔴 P1 review-R1 教训直接继承：微型模型的 vocab 必须与真实 Qwen3 词表
        #    一致(151936)——分词器是真词表，缩 vocab 会让 token id 越界崩 embedding。
        from transformers import Qwen3Config

        tiny_cfg = Qwen3Config(
            vocab_size=151936,
            hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=4096,
        )
        print("🧪 [SMOKE] 构造微型随机模型(hidden=64, layers=2)")
        return AutoModelForCausalLM.from_config(tiny_cfg)

    name = model_name_or_path or cfg.DEFAULT_MODEL.model_name_or_path
    dtype_kwargs = {}
    if not cpu and torch.cuda.is_available():
        dtype_kwargs["torch_dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(name, trust_remote_code=True,
                                                 **dtype_kwargs)
    return model


def attach_lora(model, smoke_test: bool = False):
    """挂 LoRA（r=64/alpha=128，§4.3 表）。
    🔴 P1 review-R2 教训无条件继承：LoRA+gradient_checkpointing 必须
       enable_input_require_grads()，否则正式训练第一步 backward 就炸，
       而冒烟模式（关了 checkpointing）永远暴露不出来这个坑。"""
    from peft import LoraConfig, get_peft_model

    lora = LoraConfig(
        r=cfg.DEFAULT_MODEL.lora_r,
        lora_alpha=cfg.DEFAULT_MODEL.lora_alpha,
        lora_dropout=cfg.DEFAULT_MODEL.lora_dropout,
        target_modules=list(cfg.DEFAULT_MODEL.lora_target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.enable_input_require_grads()
    model.print_trainable_parameters()
    return model


def setup_logging(output_name: str):
    """统一日志落盘：logs/<name>_<ts>.log + stdout 双写。"""
    import logging
    from datetime import datetime

    cfg.ensure_dirs()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    logfile = cfg.LOG_DIR / f"{output_name}_{ts}.log"
    handlers = [logging.StreamHandler(sys.stdout), logging.FileHandler(logfile)]
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s",
                        handlers=handlers, force=True)
    logging.getLogger("Training").info(f"log file: {logfile}")
    return logfile
