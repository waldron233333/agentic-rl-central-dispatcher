# Server Runbook —— A800 服务器开训手册（项目二）

> 目标：服务器到位后，**照着本页从上到下敲命令**就能开训。
> 每步标注「预期输出」和「报错了看哪」。真实排错过程记回 `DEVLOG.md`。
> 前置：项目一与本项目共用机器规格（§8：A800 80G × 1 / 16 核 / 128G / CUDA 12.4）。

---

## 0. 开机自检（5 分钟）

```bash
nvidia-smi                # 预期: A800 80GB, 驱动 550+, CUDA 12.4
df -h /mnt                # 预期: 数据盘 ≥100GB
free -g                   # 预期: 内存 ≥120GB
python3 --version         # 预期: 3.10.x；不是则 conda create -n disp python=3.10 -y
```

## 1. 拉代码 + 环境（30-60 分钟）

```bash
git clone https://github.com/waldron233333/agentic-rl-central-dispatcher.git
cd agentic-rl-central-dispatcher
bash scripts/setup_server.sh        # pip 走清华源；verl 备份方案默认跳过
```

验证三连：

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.__version__)"  # True ...
python -c "import trl; print(trl.__version__)"                                  # ≥0.15
python -c "import pandas, pyarrow; print('data stack ok')"
```

## 2. 数据 + 模型（1 小时）

### 2.1 NYC TLC 数据（⚠️ 手动下载——网络不稳，浏览器下载最稳）

| 文件 | 直链 | 放到 |
|:--|:--|:--|
| yellow_tripdata_2024-01.parquet (~50MB) | `https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet` | `data/raw/` |
| taxi_zone_lookup.csv (可选，仅查询用) | `https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv` | `data/raw/` |

官方页面：https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page

### 2.2 Qwen3-4B-Instruct-2507（modelscope 国内直连）

```bash
MODEL_DIR=/mnt/agents/models/Qwen3-4B-Instruct-2507 bash scripts/download_models.sh
# 预期: tokenizer OK, vocab 打印无异常
# 🔴 注意是 Instruct-2507 —— "Qwen/Qwen3-4B-Instruct" 不存在（P1 review-R9）
```

## 3. 预处理 + 三基线基准（30 分钟）

```bash
python data/preprocess_nyc.py          # 真实 NYC → zone_rates.json
# 预期打印: Top10 zones / 覆盖率 / 高峰小时 / λ配平(scale值)
pytest tests/ -q                       # 预期: 全绿（服务器上复跑确认）

python baselines/run_baseline.py --episodes 50 --tag nyc_real
# ⚠️ 验收标准（DEVLOG D0-P2-15）：greedy 完成率应在 60-90% 区间，
#    且 greedy > random > fixed_zone。若全员个位数完成率 = 环境/数据失配，
#    停下来查 zone_rates.json 的 meta.demand_scale，不要开训！
```

## 4. SFT 冷启动（1-2 小时）

```bash
python data/build_sft_data.py                      # Greedy 轨迹 → ~3000 单轮样本
python training/sft_train.py                       # LoRA r=64, ~2 epochs
```

监控：`tensorboard --logdir outputs/sft_model` 。loss 应在数百步内明显下降。
完成后先做一次格式体检（关键检查点）：

```bash
python evaluation/evaluate.py --backend model \
    --model outputs/sft_model/final --engine hf \
    --rollout-mode full --episodes 20 --tag sft_probe
# 验收: JSON 合规率 >85%（计划文档 §6.4 口径）。
# 不达标 → 加跑 1 epoch；仍不达标 → 检查 chat template 是否被正确应用。
# ⚠️ hf 引擎直接吃 PEFT adapter 目录没问题；vllm 引擎必须先 merge（见 §5）。
```

## 5. GRPO 正式训练（4-5 小时）

```bash
python training/grpo_train_trl.py --base-model outputs/sft_model/final
# 默认 300 步；每 50 步存 checkpoint 到 outputs/grpo_model/
tensorboard --logdir outputs/grpo_model   # 看 reward 曲线与 frac_reward_zero_std
```

训练中盯三个信号：
| 信号 | 健康 | 异常处置 |
|:--|:--|:--|
| `rewards/trl_reward/mean` | 缓慢爬升 | 连续 50 步平线 → 查 rollout 体检里的合规率 |
| `frac_reward_zero_std` | <0.5 并下降 | 接近 1 = 组内全同分，温度调高或 lr 调大重试 |
| OOM | — | num_generations 4→2（configs.fallback），completion_len 256→192 |

结束后合并权重并评估：

```bash
python training/merge_lora.py --adapter outputs/grpo_model/final --tag grpo
python evaluation/evaluate.py --backend model --model outputs/merged_grpo \
    --engine vllm --rollout-mode full --episodes 100 --tag grpo_full
python evaluation/evaluate.py --backend model --model outputs/merged_grpo \
    --engine vllm --rollout-mode first_step --episodes 100 --tag grpo_firststep
```

### 备份链路（TRL 翻车时）

```bash
INSTALL_VERL=1 bash scripts/setup_server.sh          # 一次性安装
python training/prepare_grpo_parquet.py
python training/merge_lora.py --adapter outputs/sft_model/final --tag sft
bash scripts/train_grpo_verl.sh outputs/merged_sft   # reward 与 TRL 版共享同一份代码
```

## 6. 对比 + 冲击 + 可视化（2 小时）

```bash
python evaluation/evaluate.py --backend policy --policy greedy     --episodes 100 --tag final_greedy
python evaluation/evaluate.py --backend policy --policy random     --episodes 100 --tag final_random
python evaluation/evaluate.py --backend policy --policy fixed_zone --episodes 100 --tag final_fixed
# 需求冲击鲁棒性（λ×2 @step30）
python evaluation/evaluate.py --backend model --model outputs/merged_grpo \
    --engine vllm --episodes 50 --shock --tag grpo_full
python evaluation/visualize.py            # figures/*.png 四张图
```

验收基线（§7.1 表 + 计划文档目标）：总收入比 Greedy 高 ≥5%；完成率 >75%；
JSON 合规率 >95%。

## 7. 常见报错速查

| 报错 | 处置 |
|:--|:--|
| `FileNotFoundError ... zone_rates.json` | 先跑 `python data/preprocess_nyc.py` |
| vllm 加载 adapter 目录报错 | 先 `merge_lora.py`，vllm 只认完整权重 |
| TRL 启动即报整除错误 | batch×accum 必须被 num_generations 整除（P1 review-R4）|
| `LOCAL_TOKENIZER_DIR` 断言 | 仅冒烟模式需要；服务器正式训练不需要 |
| HF 下载超时 | `export HF_ENDPOINT=https://hf-mirror.com` |
