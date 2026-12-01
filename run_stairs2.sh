#!/usr/bin/env bash
# Stairs, batch 2 (Nov 2026): queued behind batch 1 so the GPU never sits idle.   bash run_stairs2.sh
#
# Waits until no run_stairs1.sh is running (WAIT_FOR=0 skips the wait), then, in order of value:
#   4  freeze or train only the last 2 of 6 blocks in stage 2, arms A and C, seed 0, standard v2 run:
#        a. only the last 2 blocks + ln_f + output head train in stage 2          -> results/s4_onlytop2
#        b. the last 2 blocks + ln_f + output head are frozen in stage 2           -> results/s4_freezetop2
#        c. only the output head is frozen in stage 2                              -> results/s4_freezehead
#   5  model width 192 and 768 (384 = batch 1), 20k code steps, arms A and C, seed 0 -> results/s5_d192, s5_d768
#   2+ second seed of batch 1's 20k runs, weight decay on and off                   -> results/long_wd, long_nowd
# Expected: ~2 h + ~4.5 h + ~3.5 h after batch 1 ends.
#
# Use a separate clone from the one batch 1 runs in, and point DATA_DIR at batch 1's data_cache
# (same data; nothing is downloaded again). Results/checkpoints go to this clone.
# The second-seed runs go into MAIN_DIR (batch 1's clone) so its long_wd/long_nowd reports get both seeds.
# Optional: GPU=0  PYTHON=python3  DATA_DIR=/path/to/data_cache  MAIN_DIR=/path/to/batch1/clone
#           SMOKE=1  FOREGROUND=1  WAIT_FOR=0
set -uo pipefail
cd "$(dirname "$0")"
RUN_ID=${RUN_ID:-stairs2-$(date +%Y%m%d-%H%M%S)${SMOKE:+-smoke}}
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
step() { echo; echo "== $(date '+%a %H:%M') $*"; }
fail=0
run() {
  local name=$1; shift
  echo "   \$ $*   (log: $LOGDIR/$name.log)"
  if "$@" > "$LOGDIR/$name.log" 2>&1; then echo "   ok"; else echo "   FAILED (see $LOGDIR/$name.log)"; fail=1; fi
}

if [ -n "${SMOKE:-}" ]; then
  FLAGS="--smoke"; SUF="_smoke"; TOP2="block0,block1"   # the smoke model has 2 blocks
  LONG="orth_steps=1500 stage2_depths=100,500,1500 save_stage1=1 relearn_snapshots=1,5,10,50,300 relearn_snapshot_depth=500 weight_decay=0.1"
  SMALL="d_model=32 n_head=4"; BIG="d_model=128 n_head=4"
else
  FLAGS=""; SUF=""; TOP2="block4,block5"
  LONG="orth_steps=20000 stage2_depths=100,500,1000,2000,5000,10000,20000 code_source=codeparrot/codeparrot-clean save_stage1=1 relearn_snapshots=1,2,5,10,25,50,100,500 relearn_snapshot_depth=5000"
  SMALL="d_model=192 n_head=6"; BIG="d_model=768 n_head=6"
fi

if [ "${WAIT_FOR:-1}" != "0" ]; then
  step "waiting for batch 1 (run_stairs1.sh) to finish"
  while pgrep -u "$(id -u)" -f "run_stairs1.sh" > /dev/null; do sleep 120; done
fi

step "run $RUN_ID on $(hostname), GPU $CUDA_VISIBLE_DEVICES"
git rev-parse --short HEAD 2>/dev/null | sed 's/^/code version: /'
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader 2>/dev/null

step "STEP 4: last-2-blocks freezing variants (~2 h)"
run s4_onlytop2   $PY vla.py --preset v2 $FLAGS --seeds 0 --arms A C --tag s4_onlytop2$SUF   --set $DATA orth_trainable=$TOP2,ln_f,head
run s4_freezetop2 $PY vla.py --preset v2 $FLAGS --seeds 0 --arms A C --tag s4_freezetop2$SUF --set $DATA orth_frozen=$TOP2,ln_f,head
run s4_freezehead $PY vla.py --preset v2 $FLAGS --seeds 0 --arms A C --tag s4_freezehead$SUF --set $DATA orth_frozen=head
for t in s4_onlytop2 s4_freezetop2 s4_freezehead; do run ${t}_d $PY depths.py results/$t$SUF; done

step "STEP 5: model width, 20k code steps (~4.5 h)"
run s5_small $PY vla.py --preset v2 $FLAGS --seeds 0 --arms A C --tag s5_small$SUF --set $DATA $LONG $SMALL
run s5_big   $PY vla.py --preset v2 $FLAGS --seeds 0 --arms A C --tag s5_big$SUF   --set $DATA $LONG $BIG
for t in s5_small s5_big; do run ${t}_d $PY depths.py results/$t$SUF; run ${t}_l $PY layers.py results/$t$SUF; done

step "STEP 2, second seed: 20k code steps, weight decay on and off (~3.5 h)"
# into batch 1's folders (MAIN_DIR), so the reports there cover both seeds
M=${MAIN_DIR:-.}
R="--results-dir $M/results --ckpt-dir $M/checkpoints"
run long_wd_s1   $PY vla.py --preset v2 $FLAGS --seeds 1 --arms A C --tag long_wd$SUF   $R --set $DATA $LONG
run long_nowd_s1 $PY vla.py --preset v2 $FLAGS --seeds 1 --arms A C --tag long_nowd$SUF $R --set $DATA $LONG orth_weight_decay=0.0
for t in long_wd long_nowd; do
  run ${t}_d $PY depths.py $M/results/$t$SUF
  run ${t}_l $PY layers.py $M/results/$t$SUF --ckpt-dir $M/checkpoints
done

ARCHIVE="results_$RUN_ID.tgz"
tar czf "$ARCHIVE" results/s4_*$SUF results/s5_*$SUF $M/results/long_wd$SUF $M/results/long_nowd$SUF "$LOGDIR" 2>/dev/null
step "packed $PWD/$ARCHIVE ($(du -h "$ARCHIVE" | cut -f1))"
[ $fail -eq 0 ] && echo "== all done $(date)" || echo "== finished WITH FAILURES $(date)"
exit $fail
