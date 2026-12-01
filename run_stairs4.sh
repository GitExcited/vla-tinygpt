#!/usr/bin/env bash
# Stairs, batch 4 (Dec 2026): the two knobs on the lifetime of hidden knowledge.   bash run_stairs4.sh
#
# Data first (no GPU, runs right away), then waits until no run_stairs3.sh is running, then:
#   SIMILARITY  stage-2 data from far to near the stories, 10k steps, arms A C, seed 0:
#                 code (= batch 1's long_wd, not rerun), Wikipedia (en), web text (FineWeb-Edu),
#                 Simple English Wikipedia (8k steps: it has only ~70M tokens) -> results/sim_wiki, sim_web, sim_simple
#   SIZE        second seed of the width runs (192 and 768; 384 already has 2 seeds), 20k steps
#                                                          -> MAIN_B2/results/s5_small, s5_big (next to seed 0)
#   SIMILARITY  seed 1 of the three new rungs
# Each run: depths.py (lead before/after relearning by depth) and swap.py (where it lives).
# Expected: data ~1 h (in parallel with batch 3), then ~4.5 h + ~6.5 h + ~4.5 h.
# GPU memory capped at MEM_FRAC (default 0.30) per process.
#
# Optional: GPU=0 PYTHON=python3 DATA_DIR MAIN_B2 (batch 2's clone) MEM_FRAC SMOKE=1 FOREGROUND=1 WAIT_FOR=0
set -uo pipefail
cd "$(dirname "$0")"
RUN_ID=${RUN_ID:-stairs4-$(date +%Y%m%d-%H%M%S)${SMOKE:+-smoke}}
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
B2=${MAIN_B2:-.}
step() { echo; echo "== $(date '+%a %H:%M') $*"; }
fail=0
run() {
  local name=$1; shift
  echo "   \$ $*   (log: $LOGDIR/$name.log)"
  if "$@" > "$LOGDIR/$name.log" 2>&1; then echo "   ok"; else echo "   FAILED (see $LOGDIR/$name.log)"; fail=1; fi
}

WIKI="code_source=wikimedia/wikipedia orth_config=20231101.en orth_field=text"
WEB="code_source=HuggingFaceFW/fineweb-edu orth_config=sample-10BT orth_field=text"
SIMPLE="code_source=wikimedia/wikipedia orth_config=20231101.simple orth_field=text"
if [ -n "${SMOKE:-}" ]; then
  FLAGS="--smoke"; SUF="_smoke"; B2=.
  SIM="orth_steps=1500 stage2_depths=100,500,1500 save_stage1=1 weight_decay=0.1"; SIM_SIMPLE=$SIM
  LONG="orth_steps=1500 stage2_depths=100,500,1500 save_stage1=1 weight_decay=0.1"
  SMALL="d_model=32 n_head=4"; BIG="d_model=128 n_head=4"
else
  FLAGS=""; SUF=""
  SIM="orth_steps=10000 stage2_depths=100,500,1000,2000,5000,10000 save_stage1=1"
  # Simple English Wikipedia has only ~70.6M tokens: 8k steps (66M) instead of repeating data
  SIM_SIMPLE="orth_steps=8000 stage2_depths=100,500,1000,2000,5000,8000 save_stage1=1"
  # same as batch 2's width runs, so seed 1 matches seed 0
  LONG="orth_steps=20000 stage2_depths=100,500,1000,2000,5000,10000,20000 code_source=codeparrot/codeparrot-clean save_stage1=1 relearn_snapshots=1,2,5,10,25,50,100,500 relearn_snapshot_depth=5000"
  SMALL="d_model=192 n_head=6"; BIG="d_model=768 n_head=6"
fi

step "run $RUN_ID on $(hostname), GPU $CUDA_VISIBLE_DEVICES, memory cap ${MEM_FRAC:-0.30}"
git rev-parse --short HEAD 2>/dev/null | sed 's/^/code version: /'

step "data for the three new stage-2 sets (downloads; no GPU)"
if [ -z "${SMOKE:-}" ]; then
  run data_wiki   $PY vla.py --preset v2 --prepare-only --set $DATA $SIM $WIKI
  run data_web    $PY vla.py --preset v2 --prepare-only --set $DATA $SIM $WEB
  run data_simple $PY vla.py --preset v2 --prepare-only --set $DATA $SIM_SIMPLE $SIMPLE
  run tokstats    $PY tokstats.py ${DATA_DIR:-data_cache}/real_*wikimedia*npz ${DATA_DIR:-data_cache}/real_*fineweb*npz
  cat results/tokstats.md 2>/dev/null | tail -n 40
fi

if [ "${WAIT_FOR:-1}" != "0" ]; then
  step "waiting for batch 3 (run_stairs3.sh) to finish"
  while pgrep -u "$(id -u)" -f "run_stairs3.sh" > /dev/null; do sleep 120; done
fi
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader 2>/dev/null

sim_rungs() {   # sim_rungs <seed>
  for r in wiki web simple; do
    case $r in wiki) S="$SIM $WIKI";; web) S="$SIM $WEB";; simple) S="$SIM_SIMPLE $SIMPLE";; esac
    run sim_${r}_s$1 $PY vla.py --preset v2 $FLAGS $CAP --seeds $1 --arms A C --tag sim_$r$SUF --set $DATA $S
    run sim_${r}_s$1_d $PY depths.py results/sim_$r$SUF
    run sim_${r}_s$1_swap $PY swap.py results/sim_$r$SUF $DD --mem-frac 0.10
  done
}

step "SIMILARITY, seed 0: Wikipedia, web text, Simple English Wikipedia (~4.5 h)"
sim_rungs 0

step "SIZE, seed 1: width 192 and 768, 20k code steps (~6.5 h)"
R="--results-dir $B2/results"
run s5_small_s1 $PY vla.py --preset v2 $FLAGS $CAP --seeds 1 --arms A C --tag s5_small$SUF $R --set $DATA $LONG $SMALL
run s5_big_s1   $PY vla.py --preset v2 $FLAGS $CAP --seeds 1 --arms A C --tag s5_big$SUF   $R --set $DATA $LONG $BIG
for t in s5_small s5_big; do
  run ${t}_d    $PY depths.py $B2/results/$t$SUF
  run ${t}_swap $PY swap.py $B2/results/$t$SUF --seeds 1 $DD --mem-frac 0.10
done

step "SIMILARITY, seed 1 (~4.5 h)"
sim_rungs 1

ARCHIVE="results_$RUN_ID.tgz"
tar czf "$ARCHIVE" results/sim_*$SUF results/tokstats.* $B2/results/s5_small$SUF $B2/results/s5_big$SUF "$LOGDIR" 2>/dev/null
step "packed $PWD/$ARCHIVE ($(du -h "$ARCHIVE" | cut -f1))"
[ $fail -eq 0 ] && echo "== all done $(date)" || echo "== finished WITH FAILURES $(date)"
exit $fail
