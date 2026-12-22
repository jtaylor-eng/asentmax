#!/usr/bin/env bash
# Fast (~3 min) throughput probe on a Colab VM (L4 or A100):
# Times 600 train steps on tiny sliced sort & mqmtar data (no val/eval overhead) for
# softmax_qkn, asentmax_qkn, wstieltjes_q3_d2_qkn and prints steady-state it/s and projected full-run hours.
set -euo pipefail
source "$(dirname "$0")/env_colab.sh"
source "$VENV/bin/activate"
cd "$PROJECT_ROOT"

RUN_ONE="$REPO/experiments/osc/run_one.sh"
METHOD_BLOCK=$(sed -n '/^# ---------------- method overrides/,/^OV+=(/p' "$RUN_ONE")
log() { :; }

run_probe() {
  local task=$1 data_sub=$2 full_steps=$3 method=$4
  eval "$METHOD_BLOCK"
  local out="/tmp/probe_${task}_${method}"
  rm -rf "$out" "logs/probe_${task}_${method}"
  mkdir -p "$out"
  python3 - "$task" "$data_sub" "$full_steps" "$method" "$out" "${OV[@]}" <<'PY'
import os, sys, time, subprocess, re

task, data_sub, full_steps, method, out = sys.argv[1:6]
full_steps = int(full_steps)
ov = sys.argv[6:]
cmd = [
    "python3", "src/train.py", f"experiment=entmax/{task}", "logger=csv",
    f"task_name=probe_{task}_{method}", "test=False", "seed=1",
    "model.optimizer.lr=4e-4",
    f"data.data_provider.path={os.environ['DATA_PATH']}/{data_sub}/",
    f"++callbacks.model_checkpoint.dirpath={out}/ckpt",
    "++trainer.max_steps=600", "trainer.max_epochs=1",
    "trainer.val_check_interval=10000", "++trainer.limit_val_batches=0",
    "++callbacks.model_checkpoint.save_top_k=0",
    "++callbacks.model_checkpoint.save_last=False",
] + ov

# Measure steps 150..600 using Lightning's logged progress or total wall minus warmup:
# Run 150 steps first (compile + dataloader warmup), then 600 steps, take delta (450 steady steps).
def run_n(n):
    c = [x if not x.startswith("++trainer.max_steps=") else f"++trainer.max_steps={n}" for x in cmd]
    t0 = time.perf_counter()
    p = subprocess.run(c, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    dt = time.perf_counter() - t0
    if p.returncode != 0:
        print(f"FAIL {task} {method} n={n}:\n{p.stdout[-1500:]}", file=sys.stderr)
        sys.exit(p.returncode)
    return dt

run_n(30)  # warm Triton/CUDA caches
t150 = run_n(150)
t600 = run_n(600)
dt = max(t600 - t150, 1e-3)
its = 450.0 / dt
proj_h = full_steps / its / 3600.0
print(f"PROBE {task:<7s} {method:<22s} t150={t150:5.1f}s t600={t600:5.1f}s steady={its:6.2f} it/s  proj({full_steps})={proj_h:5.2f} h")
PY
}

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for m in softmax_qkn asentmax_qkn wstieltjes_q3_d2_qkn; do
  run_probe sort "probe_sort" 312500 "$m"
done
for m in softmax_qkn asentmax_zi_w20k_qkn wstieltjes_q3_d2_qkn; do
  run_probe mqmtar "probe_mqmtar" 390625 "$m"
done
