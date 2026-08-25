#!/usr/bin/env bash
# =============================================================================
# train_grpo_verl.sh —— GRPO 备份方案（verl，plan B）
# =============================================================================
# 什么时候用：TRL 主链路在服务器上翻车且 1 小时内修不好时切换（与 P1 相反的
# 主备方向，理由见 DEVLOG D0-P2-3）。reward 逻辑与 TRL 版共享同一份代码，
# 切框架不切口径。
#
# ⚠️ 版本契约（继承 P1 review-R8，2026-08-25 已对 v0.7.1 实物源码逐 flag 核对）：
#    本脚本 32 个 flag 全部存在于 v0.7.1 的组合配置中（ppo_trainer.yaml +
#    data/legacy_data + actor/dp_actor(+actor.yaml+optim/fsdp) + rollout + model/hf_model + reward）。
#    注意点：
#    - rollout.mode 合法值 sync/async（v0.7.1 默认 async）
#    - ppo_micro_batch_size 已标记 [Deprecated] → 用 ppo_micro_batch_size_per_gpu
#    - kl_loss_type 默认就是 low_var_kl（与我们显式传值一致）
#    换版本前重跑一遍核对：解包 whl 后 flatten 各组件 yaml 对 key。
#
# 用法：
#   bash scripts/train_grpo_verl.sh [MERGED_SFT_MODEL_DIR]
#   ⚠️ 必须是 merge_lora.py 合并后的完整权重（verl 不认裸 PEFT adapter）
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

SFT_MODEL="${1:-outputs/merged_sft}"
TRAIN_PARQUET="data/processed/grpo_prompts.parquet"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG="logs/grpo_verl_${TIMESTAMP}.log"
mkdir -p logs outputs

[ -f "$TRAIN_PARQUET" ] || { echo "缺 $TRAIN_PARQUET，先跑: python training/prepare_grpo_parquet.py"; exit 1; }
[ -d "$SFT_MODEL" ] || { echo "缺合并后的 SFT 模型 $SFT_MODEL，先跑: python training/merge_lora.py --adapter outputs/sft_model/final --tag sft"; exit 1; }

echo "▶ GRPO(verl) 启动: base=$SFT_MODEL log=$LOG"

python -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    \
    data.train_files="$TRAIN_PARQUET" \
    data.train_batch_size=8 \
    data.max_prompt_length=2048 \
    data.max_response_length=256 \
    \
    actor_rollout_ref.model.path="$SFT_MODEL" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.lora_rank=64 \
    actor_rollout_ref.model.lora_alpha=128 \
    \
    actor_rollout_ref.actor.optim.lr=1e-5 \
    actor_rollout_ref.actor.optim.lr_warmup_steps=0 \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=sync \
    actor_rollout_ref.rollout.temperature=0.7 \
    actor_rollout_ref.rollout.top_p=0.85 \
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    \
    reward.custom_reward_function.path=reward/verl_adapter.py \
    reward.custom_reward_function.name=verl_compute_score \
    \
    trainer.total_epochs=1 \
    trainer.project_name=dispatch-agentic-rl \
    trainer.experiment_name=grpo_verl_v1 \
    trainer.logger='["console","tensorboard"]' \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=1 \
    trainer.save_freq=25 \
    trainer.default_local_dir=outputs/grpo_model_verl \
    2>&1 | tee "$LOG"

echo "✅ 完成。OOM 应急: rollout.n 4→2, gpu_memory_utilization 0.5→0.4"
