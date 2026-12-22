# Shared paths/env for running experiments/osc/run_one.sh on a Google Colab VM.
export SCRATCH_ROOT="/content"
export REPO="/content/asentmax"
export VENV="/content/venv"
export DATA_ROOT="/content/data"
export RESULTS_ROOT="${RESULTS_ROOT:-/content/results}"
export ESS_ROOT="/content/results"
export HF_HOME="/content/.cache/hf"
export UV_CACHE_DIR="/content/.cache/uv"
export PIP_CACHE_DIR="/content/.cache/pip"
export TRITON_CACHE_DIR="/content/.cache/triton"
export TORCHINDUCTOR_CACHE_DIR="/content/.cache/inductor"
export PROJECT_ROOT="${REPO}/synthetic"
export DATA_PATH="${DATA_ROOT}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline
export TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1
# /content is already fast local SSD; skip run_one.sh's GPFS->TMPDIR staging copy.
unset TMPDIR
