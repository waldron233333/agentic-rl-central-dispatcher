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

pip show modelscope >/dev/null 2>&1 || pip install -i https://pypi.tuna.tsinghua.edu.cn/simple modelscope

python - "$MODEL_DIR" <<'EOF'
import sys
from modelscope import snapshot_download
snap = snapshot_download("Qwen/Qwen3-4B-Instruct-2507")
print("downloaded to:", snap)
EOF

# 只拷训练需要的文件（snapshot 目录结构里排除训练用不到的大文件风险）
mkdir -p "$MODEL_DIR"
python - "$snap" "$MODEL_DIR" <<'EOF'
import shutil, sys, pathlib
src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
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
EOF

python - "$MODEL_DIR" <<'EOF'
import sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[1])
print("tokenizer OK, vocab:", tok.vocab_size)
EOF
echo "✅ 模型就绪: $MODEL_DIR"
