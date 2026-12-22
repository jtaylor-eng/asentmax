#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --partition=gpudebug-exp
#SBATCH --job-name=pitzer_v100_probe
#SBATCH --time=0:45:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --gpus-per-node=1
#SBATCH --mem=96G
#SBATCH --output=/fs/scratch/PAS2836/%u/asentmax_results/pitzer_qkn/slurm/probe_%j.log
set -euo pipefail
module reset >/dev/null 2>&1 || true
export SCRATCH_ROOT="/fs/scratch/PAS2836/${USER}"
export REPO="${REPO:-${SCRATCH_ROOT}/wt/asentmax/qkn-pitzer}"
export VENV="${VENV:-${SCRATCH_ROOT}/venvs/asentmax_v2}"
export RESULTS_ROOT="${SCRATCH_ROOT}/asentmax_results/pitzer_qkn"
source "$REPO/experiments/osc/env.sh"
source "$VENV/bin/activate"

df -Th "$TMPDIR"
# Stage sort and mqmtar to node-local storage so benchmark measures true training throughput
for rel in "sort/40M-tr_32-64_vt_64-4096_vocab_32" "mqmtar/50M_abc-256_vocab-10K_kv-len-2_num_kv-80_num_q-4"; do
  t0=$(date +%s)
  mkdir -p "$TMPDIR/data/$rel"
  cp "$DATA_ROOT/$rel"/* "$TMPDIR/data/$rel"/
  echo "staged $rel in $(( $(date +%s) - t0 ))s"
done
export DATA_PATH="$TMPDIR/data"

python3 -u "$REPO/experiments/osc/probe_pitzer_v100.py"
