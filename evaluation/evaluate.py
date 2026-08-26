# -*- coding: utf-8 -*-
"""
evaluate.py —— 六指标评估器：模型 vs 三基线（§7）
==================================================

六指标（§7.1 表）：平台总收入 / 平均乘客等待 / 空驶率 / 完成率 / 超时率 / JSON合规率
口径全部来自 env.get_metrics() 与 action_stats —— 评估层自己不发明任何新计数。

两种后端：
    --backend policy --policy greedy|random|fixed_zone   规则基线
    --backend model  --model outputs/merged_grpo         训练后的 LLM 调度器
        --engine hf|vllm   vllm 快 ~10 倍，但只认 merge_lora 后的完整权重

两种 rollout 模式（对模型后端）：
    full       LLM 每一步都决策（真实能力；60 次/episode 生成）
    first_step LLM 只出第一步，Greedy 补齐（与 GRPO 训练目标同构；
               用于检验"训练在优化什么就评什么"）

--shock：注入需求冲击（λ 翻倍 @step30），测鲁棒性（§7.2）。
种子卫生：eval seeds 从 EVAL_SEED_OFFSET=1000 起，与训练局面零重叠。

用法（服务器）：
    python evaluation/evaluate.py --backend model --model outputs/merged_grpo \
        --rollout-mode full --episodes 100 --engine vllm --tag grpo_full
用法（本地链路验证）：
    python evaluation/evaluate.py --backend policy --policy greedy --episodes 5 --tag smoke
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baselines.policies import get_policy                   # noqa: E402
from configs import pipeline_config as cfg                  # noqa: E402
from data.build_sft_data import SYSTEM_PROMPT               # noqa: E402
from env.light_dispatch_env import LightDispatchEnv         # noqa: E402


# ---------------------------------------------------------------------------
# 模型后端：LLM 调度器的生成封装
# ---------------------------------------------------------------------------

class HFEngine:
    """transformers generate 封装。慢但零依赖，CPU 冒烟和应急都能用。

    🔧 增量 review 抓到的集成缺口：SFT/GRPO 保存的是 PEFT adapter 目录
    （只有 ~100MB 低秩增量），裸 from_pretrained 加载不了它——而 runbook §4
    的「SFT 后立即格式体检」恰恰要传 adapter 目录。修复：检测到
    adapter_config.json 时自动读其中的 base_model_name_or_path 回退基座。
    （vllm 引擎无此能力，仍必须先 merge_lora —— 差异写在 runbook。）"""

    def __init__(self, model_dir: str, max_new_tokens: int,
                 temperature: float = 0.0):
        import json as _json
        from pathlib import Path as _Path

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        self.temperature = temperature

        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        device_map = "auto" if torch.cuda.is_available() else "cpu"
        adapter_cfg = _Path(model_dir) / "adapter_config.json"
        if adapter_cfg.exists():
            # adapter 目录：先加载它记录的基座，再挂增量
            meta = _json.loads(adapter_cfg.read_text(encoding="utf-8"))
            base = meta.get("base_model_name_or_path") \
                or cfg.DEFAULT_MODEL.model_name_or_path
            print(f"▶ 检测到 PEFT adapter，基座={base}")
            base_model = AutoModelForCausalLM.from_pretrained(
                base, torch_dtype=dtype, device_map=device_map,
                trust_remote_code=True)
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(base_model, model_dir)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_dir, torch_dtype=dtype, device_map=device_map,
                trust_remote_code=True)
        self.model.eval()
        self.max_new_tokens = max_new_tokens

    def complete(self, system: str, user: str) -> str:
        prompt = self.tok.apply_chat_template(
            [{"role": "system", "content": system},
             {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True)
        ids = self.tok(prompt, return_tensors="pt").to(self.model.device)
        # 🔧 review-fix：评估解码与训练解耦——默认贪心(temperature=0)保证
        # 「同一 checkpoint 重评结果 bit 级一致」，且与基线的配对比较不被
        # 采样噪声放大（P1 评估器同款口径）。要研究策略随机性再显式调温。
        gen_kwargs = {"max_new_tokens": self.max_new_tokens,
                      "pad_token_id": self.tok.pad_token_id or self.tok.eos_token_id}
        if self.temperature <= 0:
            out = self.model.generate(**ids, do_sample=False, **gen_kwargs)
        else:
            out = self.model.generate(**ids, do_sample=True,
                                      temperature=self.temperature,
                                      top_p=cfg.DEFAULT_GRPO.top_p, **gen_kwargs)
        return self.tok.decode(out[0][ids["input_ids"].shape[1]:],
                               skip_special_tokens=True)


class VllmEngine:
    """vLLM 引擎：A800 上跑批量评估的正式引擎（~10x 于 HF）。"""

    def __init__(self, model_dir: str, max_new_tokens: int,
                 temperature: float = 0.0):
        from vllm import LLM, SamplingParams
        self.llm = LLM(model=model_dir, gpu_memory_utilization=0.6,
                       max_model_len=4096)
        # temperature=0 → vLLM 贪心解码（top_p 失效），评估可复现
        self.sp = SamplingParams(
            temperature=max(temperature, 0.0),
            top_p=cfg.DEFAULT_GRPO.top_p if temperature > 0 else 1.0,
            max_tokens=max_new_tokens)

    def complete(self, system: str, user: str) -> str:
        # 简单起见逐条请求；百局级评估总时长可接受。
        # 若要批量化：收集 prompts 后 llm.generate(list) 一次拿全——留作提速项。
        msgs = [{"role": "system", "content": system},
                {"role": "user", "content": user}]
        outs = self.llm.chat(msgs, self.sp)
        return outs[0].outputs[0].text


class TinySmokeEngine:
    """🧪 本地冒烟专用：微型随机权重模型（P1 同款技巧）。
    验证的是评估链路本身（chat模板→generate→JSON抢救→环境步进→指标聚合），
    与模型能力完全解耦——输出是乱码，但乱码也要走完整条管线。"""

    def __init__(self, max_new_tokens: int):
        import os
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config
        tok_dir = os.environ.get("LOCAL_TOKENIZER_DIR")
        assert tok_dir, "冒烟需要 LOCAL_TOKENIZER_DIR 指向分词器目录"
        self.tok = AutoTokenizer.from_pretrained(tok_dir)
        tiny = Qwen3Config(vocab_size=151936, hidden_size=64,
                           intermediate_size=128, num_hidden_layers=2,
                           num_attention_heads=4, num_key_value_heads=2,
                           max_position_embeddings=4096)
        self.model = AutoModelForCausalLM.from_config(tiny).eval()
        self.max_new_tokens = max_new_tokens

    def complete(self, system: str, user: str) -> str:
        prompt = self.tok.apply_chat_template(
            [{"role": "system", "content": system},
             {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True)
        ids = self.tok(prompt, return_tensors="pt")
        out = self.model.generate(**ids, max_new_tokens=self.max_new_tokens,
                                  do_sample=True, top_p=0.9,
                                  pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0][ids["input_ids"].shape[1]:],
                               skip_special_tokens=True)


def make_model_engine(engine: str, model_dir: str, temperature: float = 0.0):
    max_tok = cfg.DEFAULT_MODEL.max_completion_length
    if engine == "vllm":
        return VllmEngine(model_dir, max_tok, temperature), SYSTEM_PROMPT
    return HFEngine(model_dir, max_tok, temperature), SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# 单 episode 执行 + 指标聚合
# ---------------------------------------------------------------------------

def run_episode(backend: dict, seed: int, mode: str, shock: bool) -> dict:
    """跑一局并返回 {metrics..., json_ok}。
    backend = {"kind":"policy","policy":fn} 或 {"kind":"model","engine":e,"system":s}"""
    env = LightDispatchEnv(enable_shock=shock)
    obs = env.reset(seed=cfg.EVAL_SEED_OFFSET + seed)

    if backend["kind"] == "policy":
        from baselines.policies import run_actions
        run_actions(env, backend["policy"])
        m = env.get_metrics()
        m["json_compliance"] = None          # 基线天然合法，不参与该指标
        return m

    # ---- 模型后端 ----
    engine, system_prompt = backend["engine"], backend["system"]
    greedy = get_policy("greedy")
    json_ok_all, n_gen = [], 0

    done = False
    while not done:
        if mode == "full" or env.time_step == 0:      # first_step 只在第0步问LLM
            raw = engine.complete(system_prompt, obs)
            from training.grpo_train_trl import extract_json_span
            payload = extract_json_span(raw)
            obs, _, done, info = env.step(payload)
            json_ok_all.append(bool(info["action_stats"]["json_ok"]))
            n_gen += 1
        else:
            actions = greedy(obs, env)                # Greedy 补齐剩余步
            obs, _, done, _ = env.step(json.dumps(actions))

    m = env.get_metrics()
    m["json_compliance"] = round(sum(json_ok_all) / n_gen, 4) if n_gen else 0.0
    return m


def evaluate(backend: dict, episodes: int, mode: str, shock: bool) -> dict:
    per = [run_episode(backend, s, mode, shock) for s in range(episodes)]
    keys = ["total_income", "avg_wait", "idle_ratio",
            "completion_rate", "reject_rate"]
    agg = {}
    for k in keys:
        vals = [e[k] for e in per]
        agg[k] = {"mean": round(statistics.mean(vals), 4),
                  "std": round(statistics.stdev(vals), 4) if episodes > 1 else 0.0}
    jc = [e["json_compliance"] for e in per if e["json_compliance"] is not None]
    agg["json_compliance"] = {
        "mean": round(statistics.mean(jc), 4) if jc else None}
    return {"aggregate": agg, "per_episode": per}


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["policy", "model"], required=True)
    ap.add_argument("--policy", default="greedy",
                    help="backend=policy 时: greedy|random|fixed_zone")
    ap.add_argument("--model", default=None, help="backend=model 时: 合并后模型目录")
    ap.add_argument("--engine", choices=["hf", "vllm"], default="hf")
    ap.add_argument("--rollout-mode", choices=["full", "first_step"],
                    default="full", help="仅 model 后端有效")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="评估解码温度：默认 0=贪心(可复现，配对比较无采样噪声)；"
                         "训练期的探索温度在 configs.GRPOConfig，两者口径独立")
    ap.add_argument("--shock", action="store_true", help="注入需求冲击")
    ap.add_argument("--smoke", action="store_true",
                    help="微型随机模型验证链路（无需GPU/权重）")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    if args.backend == "policy":
        backend = {"kind": "policy", "policy": get_policy(args.policy)}
        name = f"baseline_{args.policy}"
    elif args.smoke:
        max_tok = 64
        backend = {"kind": "model", "engine": TinySmokeEngine(max_tok),
                   "system": SYSTEM_PROMPT}
        name = "model_smoke_first_step"
        args.rollout_mode = "first_step"
        args.episodes = min(args.episodes, 2)
    else:
        assert args.model, "--backend model 需要 --model 目录"
        engine, sp = make_model_engine(args.engine, args.model, args.temperature)
        backend = {"kind": "model", "engine": engine, "system": sp}
        name = f"model_{Path(args.model).name}_{args.rollout_mode}"
    tag = args.tag or name

    print(f"=== 评估 {name} × {args.episodes} episodes"
          f"{' [SHOCK]' if args.shock else ''} ===")
    res = evaluate(backend, args.episodes, args.rollout_mode, args.shock)

    a = res["aggregate"]
    print(f"  income ={a['total_income']['mean']:8.2f} ± {a['total_income']['std']:.2f}")
    print(f"  wait   ={a['avg_wait']['mean']:8.3f} min")
    print(f"  idle%  ={a['idle_ratio']['mean']*100:8.2f}")
    print(f"  done%  ={a['completion_rate']['mean']*100:8.2f}  "
          f"reject%={a['reject_rate']['mean']*100:.2f}")
    if a["json_compliance"]["mean"] is not None:
        print(f"  json%  ={a['json_compliance']['mean']*100:8.2f}")

    cfg.ensure_dirs()
    suffix = "_shock" if args.shock else ""
    out = cfg.OUTPUT_DIR / f"eval_{tag}{suffix}.json"
    out.write_text(json.dumps({"name": name, "episodes": args.episodes,
                               "shock": args.shock, "results": res},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✅ 已保存: {out}")


if __name__ == "__main__":
    main()
