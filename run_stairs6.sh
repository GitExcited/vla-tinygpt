#!/usr/bin/env bash
# Stairs, batch 6 (Dec 2026): is the surviving knowledge in the body, and which block?   bash run_stairs6.sh
#
# Stage 3 only, from existing checkpoints (nothing retrained). Waits for run_stairs5.sh.
#   1a  fresh random head, body frozen, only the head trains   (how much can the body alone supply?)
#   1b  fresh random head, everything trains                   (is the code head what hid the advantage?)
#       on: long_wd seed 0 (batch 1's kept checkpoints)   -> results/lw_newhead_probe, lw_newhead
#           the similarity ladder, seed 0 (batch 4)        -> results/sim_<r>_newhead_probe, sim_<r>_newhead
#   2   swap.py with A's old edges on A's middle with ONE block from C, at every depth (evaluation only)
#       on long_wd seed 0 and the ladder (swap.py now includes it)
# Run from batch 4's clone. MAIN_DIR = batch 1's clone (long_wd checkpoints and results).
# Expected: ~4 h.   Optional: GPU PYTHON DATA_DIR MAIN_DIR MEM_FRAC SMOKE=1 FOREGROUND=1 WAIT_FOR=0
set -uo pipefail
cd "$(dirname "$0")"
RUN_ID=${RUN_ID:-stairs6-$(date +%Y%m%d-%H%M%S)${SMOKE:+-smoke}}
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
DD="--data-dir ${DATA_DIR:-data_cache}"
CAP="--mem-frac ${MEM_FRAC:-0.30}"
M=${MAIN_DIR:-.}
step() { echo; echo "== $(date '+%a %H:%M') $*"; }
fail=0
run() {
  local name=$1; shift
  echo "   \$ $*   (log: $LOGDIR/$name.log)"
  if "$@" > "$LOGDIR/$name.log" 2>&1; then echo "   ok"; else echo "   FAILED (see $LOGDIR/$name.log)"; fail=1; fi
}
reused() {
  if grep -q "stages 1-2 loaded" "$LOGDIR/$1.log" && ! grep -q "1_pretrain step" "$LOGDIR/$1.log"; then
    echo "   $1: reused saved checkpoints (good)"
  else
    echo "   $1: WARNING, stages 1-2 were retrained, not loaded"
  fi
}

WIKI="code_source=wikimedia/wikipedia orth_config=20231101.en orth_field=text"
WEB="code_source=HuggingFaceFW/fineweb-edu orth_config=sample-10BT orth_field=text"
SIMPLE="code_source=wikimedia/wikipedia orth_config=20231101.simple orth_field=text"
if [ -n "${SMOKE:-}" ]; then
  FLAGS="--smoke"; SUF="_smoke"; M=.
  SIM="orth_steps=1500 stage2_depths=100,500,1500 save_stage1=1 weight_decay=0.1"; SIM_SIMPLE=$SIM
  LW="orth_steps=1500 stage2_depths=100,500,1500 save_stage1=1 weight_decay=0.1"; LWTAG=long_wd_smoke
else
  FLAGS=""; SUF=""
  SIM="orth_steps=10000 stage2_depths=100,500,1000,2000,5000,10000 save_stage1=1"
  SIM_SIMPLE="orth_steps=8000 stage2_depths=100,500,1000,2000,5000,8000 save_stage1=1"
  LW="orth_steps=20000 stage2_depths=100,500,1000,2000,5000,10000,20000 code_source=codeparrot/codeparrot-clean save_stage1=1"
  LWTAG=long_wd
fi
PROBE="relearn_reset=head relearn_trainable=head"
FRESH="relearn_reset=head"

if [ "${WAIT_FOR:-1}" != "0" ]; then
  step "waiting for batch 5 (run_stairs5.sh) to finish"
  while pgrep -u "$(id -u)" -f "run_stairs5.sh" > /dev/null; do sleep 120; done
fi
step "run $RUN_ID on $(hostname), GPU $CUDA_VISIBLE_DEVICES, memory cap ${MEM_FRAC:-0.30}"
git rev-parse --short HEAD 2>/dev/null | sed 's/^/code version: /'

step "2: which block (evaluation only, ~0.5 h)"
run swap_lw $PY swap.py $M/results/$LWTAG --seeds 0 --ckpt-dir $M/checkpoints $DD --mem-frac 0.10
for r in wiki web simple; do run swap_$r $PY swap.py results/sim_$r$SUF --seeds 0 $DD --mem-frac 0.10; done

step "1: fresh head, on long_wd seed 0 (~1 h)"
CK="--ckpt-dir $M/checkpoints"
run lw_probe $PY vla.py --preset v2 $FLAGS $CAP --seeds 0 --arms A C --tag lw_newhead_probe$SUF $CK --set $DATA $LW $PROBE
reused lw_probe
run lw_fresh $PY vla.py --preset v2 $FLAGS $CAP --seeds 0 --arms A C --tag lw_newhead$SUF $CK --set $DATA $LW $FRESH
reused lw_fresh
for t in lw_newhead_probe lw_newhead; do run ${t}_d $PY depths.py results/$t$SUF; done

step "1: fresh head, on the similarity ladder, seed 0 (~2.5 h)"
for r in wiki web simple; do
  case $r in wiki) S="$SIM $WIKI";; web) S="$SIM $WEB";; simple) S="$SIM_SIMPLE $SIMPLE";; esac
  run sim_${r}_probe $PY vla.py --preset v2 $FLAGS $CAP --seeds 0 --arms A C --tag sim_${r}_newhead_probe$SUF --set $DATA $S $PROBE
  reused sim_${r}_probe
  run sim_${r}_fresh $PY vla.py --preset v2 $FLAGS $CAP --seeds 0 --arms A C --tag sim_${r}_newhead$SUF --set $DATA $S $FRESH
  reused sim_${r}_fresh
  for t in sim_${r}_newhead_probe sim_${r}_newhead; do run ${t}_d $PY depths.py results/$t$SUF; done
done

ARCHIVE="results_$RUN_ID.tgz"
tar czf "$ARCHIVE" results/*newhead*$SUF results/sim_*$SUF/swap* $M/results/$LWTAG/swap* "$LOGDIR" 2>/dev/null
step "packed $PWD/$ARCHIVE ($(du -h "$ARCHIVE" | cut -f1))"
[ $fail -eq 0 ] && echo "== all done $(date)" || echo "== finished WITH FAILURES $(date)"
exit $fail
