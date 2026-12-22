#!/usr/bin/env bash
# run_one.sh <task> <method> <seed> <lr> [MAX_STEPS]
# Train one model with the paper protocol, then run the OOD eval ladder from the
# best-by-validation checkpoint (early-stop: once a length scores exactly 0.0, skip the rest).
# Idempotent: TRAIN_DONE / ladder.tsv markers let a requeued job resume.
set -uo pipefail
source "$(dirname "$0")/env.sh"
source "$VENV/bin/activate"
cd "$PROJECT_ROOT"

task=$1; method=$2; seed=$3; lr=$4; MAX_STEPS_OVERRIDE=${5:-}
tag="${task}/${method}/s${seed}_lr${lr}"
RUN="$RESULTS_ROOT/$tag"
mkdir -p "$RUN"
LOG="$RUN/run.log"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
log "=== run_one $tag on $(hostname) job=${SLURM_JOB_ID:-local} commit=$(git -C "$REPO" rev-parse --short HEAD)"

# ---------------- per-task settings (paper Table 5 / Appendix G) ----------------
case $task in
  sort)    DATA='${oc.env:DATA_PATH}/sort/40M-tr_32-64_vt_64-4096_vocab_32/';           STEPS=312500
           STEMS=(test_0_64 test_1_128 test_2_256 test_3_512); LABELS=(ID 2x 4x 8x) ;;
  reverse) DATA='${oc.env:DATA_PATH}/reverse/30M_tr-32-64_val_64-256_t-64-512/';        STEPS=234375
           STEMS=(test_0_64 test_1_96 test_2_128 test_3_256 test_4_512); LABELS=(ID 1.5x 2x 4x 8x) ;;
  copy)    DATA='${oc.env:DATA_PATH}/copy/20M_V-32_tr-32-64_val_64-512_t-64-4096/';     STEPS=156250
           STEMS=(test_0_64 test_1_128 test_2_256 test_3_512 test_4_1024 test_5_2048 test_6_4096); LABELS=(ID 2x 4x 8x 16x 32x 64x) ;;
  mqmtar)  DATA='${oc.env:DATA_PATH}/mqmtar/50M_abc-256_vocab-10K_kv-len-2_num_kv-80_num_q-4/'; STEPS=390625
           STEMS=(test_0_64 test_1_128 test_2_256 test_4_1024 test_5_4096 test_6_16384 test_7_65536); LABELS=(ID 2x 4x 16x 64x 256x 1024x) ;;
  *) log "unknown task $task"; exit 1 ;;
esac
[ -n "$MAX_STEPS_OVERRIDE" ] && STEPS=$MAX_STEPS_OVERRIDE

# ---------------- stage data to node-local NVMe (random line seeks on GPFS are ~20x slower) ----------------
if [ -n "${TMPDIR:-}" ] && [ -d "$TMPDIR" ]; then
  REL=$(python3 -c "import sys;print('$DATA'.replace('\${oc.env:DATA_PATH}/','').rstrip('/'))")
  SRC="$DATA_ROOT/$REL"; DST="$TMPDIR/data/$REL"
  if [ ! -f "$DST.STAGED" ]; then
    t0=$(date +%s); mkdir -p "$DST"
    # copy data + prebuilt .idx (built once on scratch by the smoke jobs; else built locally on NVMe)
    cp "$SRC"/* "$DST"/ && touch "$DST.STAGED"
    log "staged $REL to \$TMPDIR in $(( $(date +%s) - t0 ))s ($(du -sh "$DST" | cut -f1))"
  fi
  export DATA_PATH="$TMPDIR/data"
fi

# ---------------- GPU capability / FP32 auto-detection (e.g. Pitzer V100 SM70) ----------------
# V100 (cc=7.0) lacks native bf16 in Triton and FlashAttention-2 (SM80+); auto-switch to 32-true + eager softmax.
GPU_CC=$(python3 -c "import torch; print(torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 8)" 2>/dev/null || echo 8)
FP32_MODE=0
FP32_OV=()
if [ "${FORCE_FP32:-0}" = 1 ] || [ "$GPU_CC" -lt 8 ]; then
  FP32_MODE=1
  FP32_OV=(trainer.precision=32-true model.net.torch_dtype=float32)
  log "FP32 mode active (GPU_CC=$GPU_CC FORCE_FP32=${FORCE_FP32:-0}): 32-true + eager softmax"
fi

# ---------------- method overrides (all NAPE) ----------------
# Suffix _w20k = same method with 20k warmup (repo default) instead of the paper's 10k; separate run dir.
# Suffix _zi   = adaptive scale zero-initialised (attn_scale_zero_init=0.05: scaler = 1.05 for every query
#                at step 0; see sparse_gemma.py). Suffixes compose: asentmax_zi_w20k.
# Suffix _qkn  = per-head RMSNorm on Q and K before attention (qk_norm=True); composes last.
WARMUP_OV=(); ZI_OV=(); QKN_OV=(); base=$method
if [[ $base == *_qkn ]]; then QKN_OV=(++model.net.qk_norm=True); base=${base%_qkn}; fi
if [[ $base == *_w20k ]]; then WARMUP_OV=(model.scheduler.instance.num_warmup_steps=20000); base=${base%_w20k}; fi
if [[ $base == *_zi ]]; then ZI_OV=(++model.net.attn_scale_zero_init=0.05); base=${base%_zi}; fi
# Stieltjes q and window d as name suffixes: stieltjes_q8, wstieltjes_q2, aswstieltjes_q2_d4 ...
# (stieltjes_q16 is the Sep 19 name and parses the same way). No suffix = q 4; windowed rows default d 2.
SQ=4.0; SW_NAME=""
if [[ $base =~ ^(as)?(w)?stieltjes(_q([0-9]+))?(_d([0-9.]+))?$ ]]; then
  [ -n "${BASH_REMATCH[4]}" ] && SQ=${BASH_REMATCH[4]}.0
  [ -n "${BASH_REMATCH[6]}" ] && SW_NAME=${BASH_REMATCH[6]}
  base=${base%%_q*}; base=${base%%_d*}
fi
case $base in
  softmax)   if [ "${FP32_MODE:-0}" = 1 ]; then
               OV=(model.net.entmax_alpha=1.0 ++model.net.attn_implementation=eager ++model.net.use_fast_attn=False
                   ++model.net.attn_scale_type=null ++model.net.apply_rotary=False ++model.net.apply_nape=True)
             else
               OV=(model.net.entmax_alpha=1.0 ++model.net.attn_implementation=flash_attention_2 ++model.net.use_fast_attn=True
                   ++model.net.attn_scale_type=null ++model.net.apply_rotary=False ++model.net.apply_nape=True)
             fi ;;
  asentmax)  OV=(model.net.entmax_alpha=1.5 ++model.net.attn_implementation=eager ++model.net.use_fast_attn=True
                 ++model.net.attn_scale_type=adapt-softplus-tanh ++model.net.attn_scale_proj_bias=True
                 ++model.net.apply_rotary=False ++model.net.apply_nape=True) ;;
  # stieltjes / asstieltjes: fused Triton kernel (default stieltjes_impl=triton) for training and
  # unpadded prefill, eager fallback for decode + left-padded batches. *_eager variants force the
  # dense eager path everywhere (O(N^2) fp32 scores: OOMs at ~4k prefill) — kept for comparison.
  # Variants (Sep 19): stieltjes_q16 (dense, q=16), wstieltjes (windowed q=4 d=2),
  # aswstieltjes (windowed + adaptive scale). Window d=2 -> c = 2^-4.
  stieltjes|stieltjes_eager|wstieltjes|aswstieltjes|asstieltjes|asstieltjes_eager)
             SW=0; SCALE=(++model.net.attn_scale_type=null)
             [[ $base == *wstieltjes ]] && SW=${SW_NAME:-2.0}
             [[ $base == as* ]] && SCALE=(++model.net.attn_scale_type=adapt-softplus-tanh ++model.net.attn_scale_proj_bias=True)
             OV=(model.net.entmax_alpha=1.0 ++model.net.attn_type=stieltjes ++model.net.stieltjes_q=$SQ ++model.net.stieltjes_window=$SW
                 ++model.net.stieltjes_num_iter=30 ++model.net.stieltjes_impl=$([[ $base == *_eager ]] && echo eager || echo triton)
                 ++model.net.attn_implementation=eager ++model.net.use_fast_attn=False
                 "${SCALE[@]}" ++model.net.apply_rotary=False ++model.net.apply_nape=True) ;;
  # entmax: plain 1.5-entmax without the adaptive scale (the paper's "Entmax" row; control for wstieltjes)
  entmax)    OV=(model.net.entmax_alpha=1.5 ++model.net.attn_implementation=eager ++model.net.use_fast_attn=True
                 ++model.net.attn_scale_type=null ++model.net.apply_rotary=False ++model.net.apply_nape=True) ;;
  *) log "unknown method $method"; exit 1 ;;
esac
OV+=("${WARMUP_OV[@]}" "${ZI_OV[@]}" "${QKN_OV[@]}" ${FP32_OV[@]+"${FP32_OV[@]}"})
# NaN guard (LR sweep, Sep 13): stop training at the next validation check once the train loss is
# non-finite instead of burning the full walltime on a diverged run. Patience is effectively
# infinite so this never stops on "no improvement"; the best-by-monitor ckpt saved before the
# divergence is still evaluated, so a diverged LR is a valid (bracketing) sweep point.
# trainer.min_epochs=0: the repo default (min_epochs=1) makes Lightning ignore the stop signal.
TRAIN_OV=(trainer.min_epochs=0 +callbacks.early_stopping._target_=lightning.pytorch.callbacks.EarlyStopping
     +callbacks.early_stopping.monitor=train/loss_step +callbacks.early_stopping.mode=min
     +callbacks.early_stopping.patience=1000000000 +callbacks.early_stopping.check_finite=True
     +callbacks.early_stopping.strict=True +callbacks.early_stopping.verbose=True)
# Eager Stieltjes can't prefill 16k/65k in memory (O(N^2)); cap its ladder at 4096. The Triton
# path is O(N*d) so the full ladder runs (at batch 1 for >= 2048, see below).
if [[ $method == *stieltjes_eager ]] && [ "$task" = mqmtar ]; then
  STEMS=(test_0_64 test_1_128 test_2_256 test_4_1024 test_5_4096); LABELS=(ID 2x 4x 16x 64x)
fi
# TIEBREAK=1 (LR sweep): eval-only pass over the long VALIDATION splits from gen_tiebreak_val.sh
# (stored as test_1<i>_val<len> so eval.py's test loader can select them). Used to rank runs whose
# primary monitor is tied at 1.0. Writes ladder_tiebreak.tsv; never touches ladder.tsv.
if [ "${TIEBREAK:-}" = 1 ]; then
  case $task in
    copy)   STEMS=(test_10_val1024 test_11_val2048); LABELS=(val16x val32x) ;;
    mqmtar) STEMS=(test_10_val1024 test_11_val4096); LABELS=(val16x val64x) ;;
    *) log "TIEBREAK not defined for $task"; exit 1 ;;
  esac
fi

CKPT_DIR="$RUN/checkpoints"
# Reverse: the exact-match@8x monitor is identically 0 for every method, so the "best" ckpt is always the
# first one saved (step 11718). Protocol (0913 §4.3): ladder last.ckpt, rank runs by val BLEU@4x. Make
# that the default for reverse so no pass wastes a ladder on the step-11718 ckpt (Sep 21 and Sep 28 did).
if [ "$task" = reverse ] && [ -z "${CKPT_OVERRIDE:-}" ] && [ "${TIEBREAK:-}" != 1 ]; then CKPT_OVERRIDE=last; fi
# ---------------- 1) train ----------------
if [ -f "$RUN/TRAIN_DONE" ]; then
  log "training already done"
else
  RESUME=()
  if [ -f "$CKPT_DIR/last.ckpt" ]; then
    # resume: dataset is exactly one epoch; Lightning advances the epoch counter on a
    # mid-epoch resume with a non-resumable loader, so allow max_epochs>1 (max_steps still binds)
    RESUME=(trainer.max_epochs=3); log "resuming from $CKPT_DIR/last.ckpt"
  else
    RESUME=(trainer.max_epochs=1)
  fi
  log "TRAIN start steps=$STEPS lr=$lr seed=$seed"
  SMOKE_EXTRA=()
  if [ -n "$MAX_STEPS_OVERRIDE" ]; then
    # short smoke run: validate a few times so the checkpoint callback fires
    SMOKE_EXTRA=(trainer.val_check_interval=$((STEPS / 3)) ++trainer.limit_val_batches=2)
  fi
  python3 src/train.py "experiment=entmax/$task" logger=csv_wandb_offline task_name="t1_${task}_${method}_s${seed}_lr${lr}" \
    test=False seed=$seed model.optimizer.lr=$lr data.data_provider.path="$DATA" \
    "++callbacks.model_checkpoint.dirpath=$CKPT_DIR" ++trainer.max_steps=$STEPS "${RESUME[@]}" "${SMOKE_EXTRA[@]}" \
    "++logger.wandb.project=asentmax-table1" "++logger.wandb.name=${task}-${method}-s${seed}-lr${lr}" \
    "++logger.wandb.group=${task}-${method}" "++logger.wandb.tags=[${task},${method},seed${seed}]" \
    "${OV[@]}" "${TRAIN_OV[@]}" >> "$RUN/train.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then log "TRAIN FAILED rc=$rc"; exit $rc; fi
  touch "$RUN/TRAIN_DONE"; log "TRAIN done"
fi

# ---------------- 2) pick best checkpoint (paper protocol: best on validation monitor) ----------------
# CKPT_OVERRIDE=last: evaluate the fully-trained last.ckpt instead (used when the primary
# monitor was degenerate and the paper's BLEU fallback pick was not among the saved ckpts).
LADDER_NAME="ladder.tsv"
[ "${TIEBREAK:-}" = 1 ] && LADDER_NAME="ladder_tiebreak.tsv"
if [ "${CKPT_OVERRIDE:-}" = "last" ]; then
  BEST="$CKPT_DIR/last.ckpt"; LADDER_NAME="ladder_last.tsv"
  [ -f "$BEST" ] || { log "ERROR: no last.ckpt"; exit 3; }
else
BEST=$(find "$CKPT_DIR" -name "*.ckpt" ! -name last.ckpt | head -1)
if [ -z "$BEST" ]; then
  if [ -f "$CKPT_DIR/last.ckpt" ]; then BEST="$CKPT_DIR/last.ckpt"; log "WARNING: no best ckpt, using last"
  else log "ERROR: no checkpoint in $CKPT_DIR"; exit 3; fi
fi
fi
log "eval ckpt: $BEST"
echo "$BEST" > "$RUN/best_ckpt${CKPT_OVERRIDE:+_$CKPT_OVERRIDE}.txt"

# ---------------- 3) OOD ladder with early-stop on exact 0.0 ----------------
LADDER="$RUN/$LADDER_NAME"
if [ -f "$LADDER" ] && [ "$(wc -l < "$LADDER")" -ge "${#STEMS[@]}" ] && ! grep -q ERR "$LADDER"; then log "ladder already done"; else
# resume: keep rungs already scored (non-ERR, non-SKIPPED); only the missing ones are evaluated
if [ -f "$LADDER" ]; then grep -v -E "ERR|SKIPPED" "$LADDER" > "$LADDER.tmp" || true; mv "$LADDER.tmp" "$LADDER"; else : > "$LADDER"; fi
stopped=0
for i in "${!STEMS[@]}"; do
  stem=${STEMS[$i]}; label=${LABELS[$i]}; n=$(echo "$stem" | grep -oE '[0-9]+$')
  if [ $stopped -eq 1 ]; then
    printf "%s\t%s\t%s\tSKIPPED\n" "$label" "$n" "$stem" >> "$LADDER"; log "  $label ($n): SKIPPED"; continue
  fi
  cached=$(awk -F'\t' -v l="$label" '$1==l{print $4}' "$LADDER")
  if [ -n "$cached" ]; then log "  $label ($n): $cached% (cached)"; [ "$cached" = "0.0" ] && stopped=1; continue; fi
  # mqmtar at >=16384: batch 1 to bound KV/prefill memory. Stieltjes at >=2048 too: eager for its
  # O(N^2) fp32 solver; triton because batch 1 means no left padding, so prefill takes the kernel.
  # Softmax in FP32_MODE at >=2048: batch 1 takes our unpadded chunked eager prefill (<11 GB at 64k).
  EXTRA=(); if [ "$n" -ge 16384 ] || { [[ $method == *stieltjes* ]] && [ "$n" -ge 2048 ]; } || { [ "$FP32_MODE" = 1 ] && [[ $method == softmax* ]] && [ "$n" -ge 2048 ]; }; then EXTRA=(data.batch_config.test.size=1); fi
  python3 src/eval.py "experiment=entmax/$task" logger=csv task_name="t1e_${task}_${method}_s${seed}_lr${lr}_${stem}${CKPT_OVERRIDE:+_$CKPT_OVERRIDE}" \
    +seed=$seed data.data_provider.path="$DATA" "++data.data_provider.file_subset.test=[$stem]" \
    "${EXTRA[@]}" "${OV[@]}" ckpt_path="'$BEST'" > "$RUN/eval_${stem}${CKPT_OVERRIDE:+_$CKPT_OVERRIDE}.log" 2>&1
  csv=$(find "$PROJECT_ROOT/logs/t1e_${task}_${method}_s${seed}_lr${lr}_${stem}${CKPT_OVERRIDE:+_$CKPT_OVERRIDE}" -name metrics.csv 2>/dev/null | sort | tail -1)
  acc=$(python3 - "$csv" <<'PY'
import sys, csv
acc=None
try:
    for row in csv.DictReader(open(sys.argv[1])):
        for k,v in row.items():
            if k.startswith("test/acc_epoch") and v: acc=float(v)
except Exception: pass
print("ERR" if acc is None else f"{acc*100:.1f}")
PY
)
  printf "%s\t%s\t%s\t%s\n" "$label" "$n" "$stem" "$acc" >> "$LADDER"; log "  $label ($n): $acc%"
  if [ "$acc" = "ERR" ]; then log "ERROR: eval failed at $stem (see $RUN/eval_${stem}.log)"; exit 4; fi
  [ "$acc" = "0.0" ] && stopped=1
done
fi
log "=== DONE $tag"
