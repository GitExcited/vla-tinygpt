#!/usr/bin/env bash
# Stairs, batch 3 (Nov 30 2026): partial relearning, string stripping, matched-skill freezing.   bash run_stairs3.sh
#
# Waits until no run_stairs2.sh is running (WAIT_FOR=0 skips the wait), then, quickest first:
#   3+ Relearn with only part of the model, from batch 1's long_wd checkpoints (seeds 0 1, arms A C):
#        a. only the output head relearns                       -> results/s3_headonly
#        b. everything except the output head relearns          -> results/s3_nohead
#   1+ Code with comments, docstrings AND string contents removed, v2, seeds 0 1, arms A C
#                                                               -> results/strip_str
#   4  last-2-blocks freezing, made fair: 20k code steps on the long-run code (same as long_wd), so
#      the frozen models can be compared with long_wd at the same code skill (matched.py):
#        a. only the last 2 blocks + ln_f + head train          -> results/s4f_onlytop2
#        b. the last 2 blocks + ln_f + head are frozen          -> results/s4f_freezetop2
# Expected: ~0.5 h + ~1.5 h + ~5 h after batch 2 ends.
# GPU memory: every training process is capped at MEM_FRAC (default 0.30, ~29 GB of 96 GB).
#
# Use a separate clone; DATA_DIR and MAIN_DIR point at batch 1's clone (data cache, long_wd
# checkpoints and results). Optional: GPU=0 PYTHON=python3 DATA_DIR MAIN_DIR MEM_FRAC
#                                     SMOKE=1 FOREGROUND=1 WAIT_FOR=0
set -uo pipefail
cd "$(dirname "$0")"
RUN_ID=${RUN_ID:-stairs3-$(date +%Y%m%d-%H%M%S)${SMOKE:+-smoke}}
LOGDIR="logs/$RUN_ID"
mkdir -p "$LOGDIR"

if [ -z "${FOREGROUND:-}" ] && [ -z "${_STAIRS_CHILD:-}" ]; then
  _STAIRS_CHILD=1 RUN_ID="$RUN_ID" nohup bash "$0" > "$LOGDIR/run.log" 2>&1 &
  echo "Started in the background (pid $!)."
  echo "Follow it with:   tail -f $PWD/$LOGDIR/run.log"
  exit 0
fi

PY=${PYTHON:-python}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export PYTHONUNBUFFERED=1
DATA="data_dir=${DATA_DIR:-data_cache}"
CAP="--mem-frac ${MEM_FRAC:-0.30}"
M=${MAIN_DIR:-.}
step() { echo; echo "== $(date '+%a %H:%M') $*"; }
fail=0
run() {
  local name=$1; shift
  echo "   \$ $*   (log: $LOGDIR/$name.log)"
  if "$@" > "$LOGDIR/$name.log" 2>&1; then echo "   ok"; else echo "   FAILED (see $LOGDIR/$name.log)"; fail=1; fi
}

if [ -n "${SMOKE:-}" ]; then
  FLAGS="--smoke"; SUF="_smoke"; TOP2="block0,block1"; SEEDS="0"
  LONG="orth_steps=1500 stage2_depths=100,500,1500 save_stage1=1 weight_decay=0.1"
  LONGF="orth_steps=1500 stage2_depths=100,500,1500 weight_decay=0.1"
  M=.
else
  FLAGS=""; SUF=""; TOP2="block4,block5"; SEEDS="0 1"
  # must match batch 1's long_wd stages 1-2 exactly, so its checkpoints are reused (not retrained)
  LONG="orth_steps=20000 stage2_depths=100,500,1000,2000,5000,10000,20000 code_source=codeparrot/codeparrot-clean save_stage1=1"
  LONGF="orth_steps=20000 stage2_depths=100,500,1000,2000,5000,10000,20000 code_source=codeparrot/codeparrot-clean"
fi
CK="--ckpt-dir $M/checkpoints"

if [ "${WAIT_FOR:-1}" != "0" ]; then
  step "waiting for batch 2 (run_stairs2.sh) to finish"
  while pgrep -u "$(id -u)" -f "run_stairs2.sh" > /dev/null; do sleep 120; done
fi

step "run $RUN_ID on $(hostname), GPU $CUDA_VISIBLE_DEVICES, memory cap ${MEM_FRAC:-0.30}"
git rev-parse --short HEAD 2>/dev/null | sed 's/^/code version: /'
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader 2>/dev/null

if [ -n "${SMOKE:-}" ]; then
  step "smoke only: make the long_wd checkpoints the relearning runs start from"
  run long_wd $PY vla.py --preset v2 $FLAGS $CAP --seeds $SEEDS --arms A C --tag long_wd$SUF $CK --set $DATA $LONG
fi

step "STEP 3+: relearn with only the head / everything but the head (~0.5 h)"
run s3_headonly $PY vla.py --preset v2 $FLAGS $CAP --seeds $SEEDS --arms A C --tag s3_headonly$SUF $CK --set $DATA $LONG relearn_trainable=head
run s3_nohead   $PY vla.py --preset v2 $FLAGS $CAP --seeds $SEEDS --arms A C --tag s3_nohead$SUF   $CK --set $DATA $LONG relearn_frozen=head
for t in s3_headonly s3_nohead; do run ${t}_d $PY depths.py results/$t$SUF; done
# the relearning-only runs must not have retrained stages 1-2
for t in s3_headonly s3_nohead; do
  if grep -q "stages 1-2 loaded" "$LOGDIR/$t.log" && ! grep -q "1_pretrain step" "$LOGDIR/$t.log"; then
    echo "   $t: reused batch 1's checkpoints (good)"
  else
    echo "   $t: WARNING, stages 1-2 were retrained, not loaded"
  fi
done

step "STEP 1+: code without comments, docstrings or string contents (~1.5 h)"
run data_str  $PY vla.py --preset v2 $FLAGS --prepare-only --set $DATA strip_comments=1 strip_strings=1
run strip_str $PY vla.py --preset v2 $FLAGS $CAP --seeds $SEEDS --arms A C --tag strip_str$SUF --set $DATA strip_comments=1 strip_strings=1
run strip_str_d $PY depths.py results/strip_str$SUF

step "STEP 4 (fair): freezing, 20k code steps, compared at the same code skill (~5 h)"
run s4f_onlytop2   $PY vla.py --preset v2 $FLAGS $CAP --seeds 0 --arms A C --tag s4f_onlytop2$SUF   --set $DATA $LONGF orth_trainable=$TOP2,ln_f,head
run s4f_freezetop2 $PY vla.py --preset v2 $FLAGS $CAP --seeds 0 --arms A C --tag s4f_freezetop2$SUF --set $DATA $LONGF orth_frozen=$TOP2,ln_f,head
for t in s4f_onlytop2 s4f_freezetop2; do run ${t}_d $PY depths.py results/$t$SUF; done
LW=$M/results/long_wd$SUF
[ -n "${SMOKE:-}" ] && LW=results/long_wd$SUF
run matched $PY matched.py $LW results/s4f_onlytop2$SUF results/s4f_freezetop2$SUF --out results
cat results/matched.md 2>/dev/null | tail -n 30

ARCHIVE="results_$RUN_ID.tgz"
tar czf "$ARCHIVE" results/s3_*$SUF results/strip_str$SUF results/s4f_*$SUF results/matched.* "$LOGDIR" 2>/dev/null
step "packed $PWD/$ARCHIVE ($(du -h "$ARCHIVE" | cut -f1))"
[ $fail -eq 0 ] && echo "== all done $(date)" || echo "== finished WITH FAILURES $(date)"
exit $fail
