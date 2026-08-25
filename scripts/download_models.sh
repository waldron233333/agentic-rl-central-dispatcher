#!/usr/bin/env bash
# =============================================================================
# download_models.sh —— 从 modelscope 拉 Qwen3-4B-Instruct-2507（国内直连快）
# =============================================================================
# 🔴 P1 review-R9 教训："Qwen/Qwen3-4B-Instruct" 不存在！两项目统一用
#    Qwen3-4B-Instruct-2507（instruct 版，非混合思考）。
# 用法: MODEL_DIR=/mnt/agents/models/Qwen3-4B-Instruct-2507 bash scripts/download_models.sh
# =============================================================================
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/mnt/agents/models/Qwen3-4B-Instruct-2507}"
echo "▶ 目标目录: $MODEL_DIR"

# 🔴 review 抓到的 shell/python 变量作用域 bug：原写法把下载和拷贝拆成两个
#    heredoc，第二个脚本里引用 `$snap` —— 但 snap 是第一个 python 进程的
#    局部变量，shell 展开时为空 → 拷贝静默失败。合并成单进程根治。

pip show modelscope >/dev/null 2>&1 || pip install -i https://pypi.tuna.tsinghua.edu.cn/simple modelscope

MODEL_DIR="$MODEL_DIR" python - <<'EOF'
import os, shutil
from pathlib import Path
from modelscope import snapshot_download
from transformers import AutoTokenizer

dst = Path(os.environ["MODEL_DIR"])
dst.mkdir(parents=True, exist_ok=True)
src = Path(snapshot_download("Qwen/Qwen3-4B-Instruct-2507"))
print("downloaded to:", src)

keep = {"*.json", "*.py", "*.txt", "*.jinja", "merges.txt", "vocab.json",
        "tokenizer*", "*.safetensors"}
n = 0
for pat in keep:
    for f in src.rglob(pat):
        if f.is_file():
            t = dst / f.relative_to(src)
            t.parent.mkdir(parents=True, exist_ok=True)
            if not t.exists():
                shutil.copy2(f, t); n += 1
print(f"copied {n} files -> {dst}")

tok = AutoTokenizer.from_pretrained(str(dst))
print("tokenizer OK, vocab:", tok.vocab_size)
EOF
echo "✅ 模型就绪: $MODEL_DIR"
