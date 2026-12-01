#!/usr/bin/env bash
# Stairs, batch 5 (Dec 2026): head-frozen relearning on batch 4's runs.   bash run_stairs5.sh
#
# Batch 3 found that relearning with the output head frozen shows a much bigger and longer-lived
# advantage for A than normal relearning (0.29 vs 0.06 at 20k code steps). This repeats that
# relearning (stage 3 only; stages 1-2 are loaded from batch 4's checkpoints) on:
#   - the similarity ladder: Wikipedia, web text, Simple English Wikipedia, seeds 0 1
#                                                     -> results/sim_wiki_nohead, sim_web_nohead, sim_simple_nohead
#   - the width runs, seed 1 (seed 0's checkpoints are archived)  -> results/s5_small_nohead, s5_big_nohead
# Run it from batch 4's clone (same checkpoints/ folder). Waits for run_stairs4.sh (WAIT_FOR=0 skips).
# Expected: ~1 h per similarity rung, ~1.5 h for the widths. ~5 h after batch 4.
# Optional: GPU=0 PYTHON=python3 DATA_DIR MEM_FRAC SMOKE=1 FOREGROUND=1 WAIT_FOR=0
set -uo pipefail
cd "$(dirname "$0")"
RUN_ID=${RUN_ID:-stairs5-$(date +%Y%m%d-%H%M%S)${SMOKE:+-smoke}}
LOGDIR="logs/$RUN_ID"
mkdir -p "$LOGDIR"

if [ -z "${FOREGROUND:-}" ] && [ -z "${_STAIRS_CHILD:-}" ]; then
  _STAIRS_CHILD=1 RUN_ID="$RUN_ID" nohup bash "$0" > "$LOGDIR/run.log" 2>&1 < /dev/null &
  echo "Started in the background (pid $!)."
  echo "Follow it with:   tail -f $PWD/$LOGDIR/run.log"
  exit 0
fi

PY=${PYTHON:-python}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export PYTHONUNBUFFERED=1
DATA="data_dir=${DATA_DIR:-data_cache}"
CAP="--mem-frac ${MEM_FRAC:-0.30}"
step() { echo; echo "== $(date '+%a %H:%M') $*"; }
fail=0
run() {
  local name=$1; shift
  echo "   \$ $*   (log: $LOGDIR/$name.log)"
  if "$@" > "$LOGDIR/$name.log" 2>&1; then echo "   ok"; else echo "   FAILED (see $LOGDIR/$name.log)"; fail=1; fi
}
reused() {   # the relearning-only runs must load batch 4's stages 1-2, not retrain them
  if grep -q "stages 1-2 loaded" "$LOGDIR/$1.log" && ! grep -q "1_pretrain step" "$LOGDIR/$1.log"; then
    echo "   $1: reused batch 4's checkpoints (good)"
  else
    echo "   $1: WARNING, stages 1-2 were retrained, not loaded"
  fi
}

# must match batch 4 exactly (stages 1-2 settings), plus relearn_frozen=head
WIKI="code_source=wikimedia/wikipedia orth_config=20231101.en orth_field=text"
WEB="code_source=HuggingFaceFW/fineweb-edu orth_config=sample-10BT orth_field=text"
SIMPLE="code_source=wikimedia/wikipedia orth_config=20231101.simple orth_field=text"
if [ -n "${SMOKE:-}" ]; then
  FLAGS="--smoke"; SUF="_smoke"; SEEDS="0"
  SIM="orth_steps=1500 stage2_depths=100,500,1500 save_stage1=1 weight_decay=0.1"; SIM_SIMPLE=$SIM
  LONG="orth_steps=1500 stage2_depths=100,500,1500 save_stage1=1 weight_decay=0.1"
  SMALL="d_model=32 n_head=4"; BIG="d_model=128 n_head=4"; WSEED=1
else
  FLAGS=""; SUF=""; SEEDS="0 1"
  SIM="orth_steps=10000 stage2_depths=100,500,1000,2000,5000,10000 save_stage1=1"
  SIM_SIMPLE="orth_steps=8000 stage2_depths=100,500,1000,2000,5000,8000 save_stage1=1"
  LONG="orth_steps=20000 stage2_depths=100,500,1000,2000,5000,10000,20000 code_source=codeparrot/codeparrot-clean save_stage1=1"
  SMALL="d_model=192 n_head=6"; BIG="d_model=768 n_head=6"; WSEED=1
fi

if [ "${WAIT_FOR:-1}" != "0" ]; then
  step "waiting for batch 4 (run_stairs4.sh) to finish"
  while pgrep -u "$(id -u)" -f "run_stairs4.sh" > /dev/null; do sleep 120; done
fi
step "run $RUN_ID on $(hostname), GPU $CUDA_VISIBLE_DEVICES, memory cap ${MEM_FRAC:-0.30}"
git rev-parse --short HEAD 2>/dev/null | sed 's/^/code version: /'

step "similarity ladder, head frozen in relearning, seeds $SEEDS (~3 h)"
for r in wiki web simple; do
  case $r in wiki) S="$SIM $WIKI";; web) S="$SIM $WEB";; simple) S="$SIM_SIMPLE $SIMPLE";; esac
  run sim_${r}_nohead $PY vla.py --preset v2 $FLAGS $CAP --seeds $SEEDS --arms A C --tag sim_${r}_nohead$SUF --set $DATA $S relearn_frozen=head
  reused sim_${r}_nohead
  run sim_${r}_nohead_d $PY depths.py results/sim_${r}_nohead$SUF
done

step "widths, seed $WSEED, head frozen in relearning (~1.5 h)"
run s5_small_nohead $PY vla.py --preset v2 $FLAGS $CAP --seeds $WSEED --arms A C --tag s5_small_nohead$SUF --set $DATA $LONG $SMALL relearn_frozen=head
reused s5_small_nohead
run s5_big_nohead   $PY vla.py --preset v2 $FLAGS $CAP --seeds $WSEED --arms A C --tag s5_big_nohead$SUF   --set $DATA $LONG $BIG relearn_frozen=head
reused s5_big_nohead
for t in s5_small_nohead s5_big_nohead; do run ${t}_d $PY depths.py results/$t$SUF; done

ARCHIVE="results_$RUN_ID.tgz"
tar czf "$ARCHIVE" results/*_nohead$SUF "$LOGDIR" 2>/dev/null
step "packed $PWD/$ARCHIVE ($(du -h "$ARCHIVE" | cut -f1))"
[ $fail -eq 0 ] && echo "== all done $(date)" || echo "== finished WITH FAILURES $(date)"
exit $fail
