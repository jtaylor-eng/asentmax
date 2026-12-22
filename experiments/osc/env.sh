# Shared paths/env for the OSC Table-1 reproduction. `source osc/env.sh`
# All paths are overridable via environment variables (used by Colab / local runners).
export OSC_USER="${USER}"
export SCRATCH_ROOT="${SCRATCH_ROOT:-/fs/scratch/PAS2836/${OSC_USER}}"
export REPO="${REPO:-${SCRATCH_ROOT}/asentmax}"
export VENV="${VENV:-${SCRATCH_ROOT}/venvs/asentmax}"
export DATA_ROOT="${DATA_ROOT:-${SCRATCH_ROOT}/asentmax_data}"
export RESULTS_ROOT="${RESULTS_ROOT:-${SCRATCH_ROOT}/asentmax_results/table1}"
export ESS_ROOT="${ESS_ROOT:-/fs/ess/PAS2836/${OSC_USER}/asentmax_results}"

export HF_HOME="${HF_HOME:-${SCRATCH_ROOT}/hf}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1
export UV_CACHE_DIR="${UV_CACHE_DIR:-${SCRATCH_ROOT}/.uv-cache}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-${SCRATCH_ROOT}/.pip-cache}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${SCRATCH_ROOT}/.triton-cache}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${SCRATCH_ROOT}/.inductor-cache}"

# The synthetic sub-project expects these
export PROJECT_ROOT="${PROJECT_ROOT:-${REPO}/synthetic}"
export DATA_PATH="${DATA_PATH:-${DATA_ROOT}}"
