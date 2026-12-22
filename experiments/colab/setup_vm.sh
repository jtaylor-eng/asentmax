#!/usr/bin/env bash
# One-time setup on a fresh Colab GPU VM (L4 / A100 / H100).
# Installs the exact pinned stack from osc/setup_env.sh + zstd + python-dotenv.
set -euo pipefail
source "$(dirname "$0")/env_colab.sh"

echo "=== VM specs ==="
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
nproc; free -h | head -2; df -h /content | tail -1

if ! command -v zstd >/dev/null 2>&1; then
  apt-get -qq update && apt-get -qq install -y zstd >/dev/null
fi
if ! command -v uv >/dev/null 2>&1; then
  pip install -q uv
fi

mkdir -p "$DATA_ROOT" "$RESULTS_ROOT" "$HF_HOME" "$UV_CACHE_DIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

if [ ! -x "$VENV/bin/python" ]; then
  echo "=== Creating uv venv (Python 3.12) at $VENV ==="
  uv venv --python 3.12 "$VENV"
fi

echo "=== Installing pinned requirements ==="
uv pip install --python "$VENV/bin/python" torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
uv pip install --python "$VENV/bin/python" \
  "https://github.com/Dao-AILab/flash-attention/releases/download/v2.6.3/flash_attn-2.6.3+cu123torch2.4cxx11abiFALSE-cp312-cp312-linux_x86_64.whl"
uv pip install --python "$VENV/bin/python" -r "$REPO/synthetic/requirements.txt" python-dotenv wandb hydra-colorlog

echo "=== Import check ==="
"$VENV/bin/python" - <<'PY'
import torch, triton, flash_attn, transformers, lightning, wandb, adasplash, entmax, dotenv
print("GPU:", torch.cuda.get_device_name(0), "cap:", torch.cuda.get_device_capability(0))
print("torch", torch.__version__, "triton", triton.__version__, "flash_attn", flash_attn.__version__,
      "transformers", transformers.__version__, "lightning", lightning.__version__)
PY
echo "=== SETUP DONE ==="
