#!/usr/bin/env bash
# =============================================================================
# setup_server.sh —— A800 训练服务器一键环境搭建
# =============================================================================
# 前置假设：Ubuntu 22.04 + 驱动已装 + CUDA 12.4（与项目一同一台机器规格，§8）
#
# 与 P1 的差异：本项目主框架是 TRL，不强制装 verl —— 但保留可选安装段，
# 备份脚本 scripts/train_grpo_verl.sh 需要 it。
#
# 国内网络三件套（P1 D0-17/D0-23 的教训固化）：
#   pip 走清华源 / HF 走 hf-mirror.com / 模型走 modelscope
# =============================================================================
set -euo pipefail

echo "=== [0/5] 环境自检 ==="
nvidia-smi || { echo "❌ GPU 不可见"; exit 1; }
python3 --version

echo "=== [1/5] PyTorch 2.6.0 + cu124 ==="
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124

echo "=== [2/5] TRL 训练栈（本项目主框架）==="
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
    "transformers>=4.48.0" "peft>=0.14.0" "trl>=0.15.0" "vllm>=0.8.0"
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
    accelerate datasets pandas pyarrow numpy tensorboard matplotlib

echo "=== [3/5] 可选: verl 备份方案（跳过不影响主线）==="
if [ "${INSTALL_VERL:-0}" = "1" ]; then
    if [ ! -d third_party/verl ]; then
        mkdir -p third_party
        git clone --depth 1 --branch v0.7.1 https://github.com/volcengine/verl.git third_party/verl
    fi
    pip install -e third_party/verl
else
    echo "跳过（需要时: INSTALL_VERL=1 bash scripts/setup_server.sh）"
fi

echo "=== [4/5] 项目依赖 ==="
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt

echo "=== [5/5] 验证清单 ==="
python -c 'import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available())'
python -c 'import trl; print("trl", trl.__version__)'
python -c 'import vllm; print("vllm", vllm.__version__)' || echo "⚠️ vllm 未装好——评估引擎退化为 transformers 也能跑，但慢"
echo "✅ 环境就绪。下一步见 docs/server_runbook.md §2"
