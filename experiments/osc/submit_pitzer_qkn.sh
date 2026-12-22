#!/usr/bin/env bash
# Submit Stage 1 QK-Norm synthetic sweep (25 runs, seed 1, 4 tasks) to Pitzer gpu-exp (V100S-32GB, 32-true).
# Usage: bash experiments/osc/submit_pitzer_qkn.sh [dry|submit]
set -euo pipefail
MODE=${1:-dry}
export SCRATCH_ROOT="/fs/scratch/PAS2836/${USER}"
export REPO="${REPO:-${SCRATCH_ROOT}/wt/asentmax/qkn-pitzer}"
export VENV="${VENV:-${SCRATCH_ROOT}/venvs/asentmax_v2}"
export RESULTS_ROOT="${RESULTS_ROOT:-${SCRATCH_ROOT}/asentmax_results/pitzer_qkn}"
source "$REPO/experiments/osc/env.sh"

mkdir -p "$RESULTS_ROOT/slurm" "$RESULTS_ROOT/manifests"
cd "$REPO"
git diff --quiet || { echo "ERROR: dirty tree in $REPO; commit first" >&2; exit 1; }
COMMIT=$(git rev-parse --short HEAD)

# Right-sized walltimes from Pitzer V100S-32GB fp32 throughput probe (58543921), incl. val + OOD eval ladder margin
declare -A WALL=(
  [copy]="6:00:00"
  [sort]="8:00:00"
  [reverse]="14:00:00"
  [mqmtar]="24:00:00"
)

write_manifests() {
  local man
  man="$RESULTS_ROOT/manifests/pitzer_qkn_s1_copy_${COMMIT}.txt"
  cat > "$man" <<'EOF'
copy softmax_qkn 1 1e-3
copy asentmax_qkn 1 5e-4
copy wstieltjes_q3_d2 1 5e-4
copy wstieltjes_q3_d2_qkn 1 5e-4
copy aswstieltjes_q3_d2_zi 1 1e-3
copy aswstieltjes_q3_d2_zi_qkn 1 1e-3
EOF
  man="$RESULTS_ROOT/manifests/pitzer_qkn_s1_sort_${COMMIT}.txt"
  cat > "$man" <<'EOF'
sort softmax_qkn 1 6.4e-3
sort asentmax_qkn 1 2e-4
sort wstieltjes_q3_d2 1 1.6e-3
sort wstieltjes_q3_d2_qkn 1 1.6e-3
sort aswstieltjes_q3_d2_zi 1 2e-4
sort aswstieltjes_q3_d2_zi_qkn 1 2e-4
EOF
  man="$RESULTS_ROOT/manifests/pitzer_qkn_s1_reverse_${COMMIT}.txt"
  cat > "$man" <<'EOF'
reverse softmax_qkn 1 1.6e-3
reverse asentmax_qkn 1 4e-4
reverse wstieltjes_q3_d2 1 1.6e-3
reverse wstieltjes_q3_d2_qkn 1 1.6e-3
reverse aswstieltjes_q3_d2_zi 1 4e-4
reverse aswstieltjes_q3_d2_zi_qkn 1 4e-4
EOF
  man="$RESULTS_ROOT/manifests/pitzer_qkn_s1_mqmtar_${COMMIT}.txt"
  cat > "$man" <<'EOF'
mqmtar softmax_qkn 1 2e-4
mqmtar asentmax_zi_w20k_qkn 1 2e-4
mqmtar wstieltjes_q3_d2 1 4e-4
mqmtar wstieltjes_q3_d2_qkn 1 4e-4
mqmtar aswstieltjes_q3_d2_zi_w20k 1 2e-4
mqmtar aswstieltjes_q3_d2_zi_w20k_qkn 1 2e-4
mqmtar aswstieltjes_q2_d4_zi_w20k_qkn 1 2e-4
EOF
}

write_manifests

for task in copy sort reverse mqmtar; do
  man="$RESULTS_ROOT/manifests/pitzer_qkn_s1_${task}_${COMMIT}.txt"
  n=$(wc -l < "$man")
  wall="${WALL[$task]}"
  if [ "$MODE" = "dry" ]; then
    echo "[DRY] $task: $n runs, wall=$wall, manifest=$man"
    cat "$man"
  elif [ "$MODE" = "submit" ]; then
    jid=$(sbatch --parsable \
      --account=PAS2836 \
      --partition=gpu-exp,gpu-quad \
      --job-name="pqkn_${task}" \
      --time="$wall" \
      --nodes=1 --ntasks-per-node=1 --cpus-per-task=6 --gpus-per-node=1 --mem=48G \
      --array="1-${n}" \
      --output="$RESULTS_ROOT/slurm/pqkn_${task}_%A_%a.log" \
      --export=ALL,REPO="$REPO",VENV="$VENV",RESULTS_ROOT="$RESULTS_ROOT",MANIFEST="$man",MAX_STEPS_OVERRIDE="" \
      "$REPO/experiments/osc/array_worker.sbatch")
    echo "SUBMITTED $task: job $jid x$n (wall=$wall, manifest=$man)"
  else
    echo "usage: $0 [dry|submit]" >&2; exit 1
  fi
done
