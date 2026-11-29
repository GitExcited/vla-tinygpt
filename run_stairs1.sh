#!/usr/bin/env bash
# Stairs, batch 1 (Nov 2026). One command, runs everything in order on ONE GPU:   bash run_stairs1.sh
#
#   Step 1  Is A's lead real, or English hiding in code comments?
#           - tokenizer check (tokstats.py): characters per token, story/code token overlap
#           - TinyGPT v2, all 4 arms, 3 seeds, code with comments and docstrings removed  -> results/strip
#   Step 2  Does the hidden knowledge run out, and is weight decay what erases it?
#           - arms A and C, 1 seed, 20,000 code steps, relearning from 7 depths (100 ... 20,000)
#             once with weight decay 0.1 in stage 2 (as before)    -> results/long_wd
#             once with weight decay 0   in stage 2                -> results/long_nowd
#             (code from codeparrot-clean: the validation split used so far is too small for 20k steps)
#   Step 3  (analysis only, on step 2's saved weights) which layers hold the forgetting, and
#           does relearning move A's weights back toward its stage-1 weights? -> layers.md
#
# Expected time on the RTX PRO 6000 (GPU 0 free): step 1 ~3 h, step 2 ~3.5 h, data ~0.5 h.  ~7-8 h.
# Disk: ~25 GB of checkpoints in checkpoints/. Detaches by itself; follow with the tail -f line it prints.
# Rerunning resumes: finished (seed, arm) results are skipped.
#
# Optional:  GPU=0  PYTHON=python3  SMOKE=1 (tiny version, a few minutes: check this first)  FOREGROUND=1
set -uo pipefail
cd "$(dirname "$0")"
RUN_ID=${RUN_ID:-stairs1-$(date +%Y%m%d-%H%M%S)${SMOKE:+-smoke}}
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
step() { echo; echo "== $(date '+%a %H:%M') $*"; }
fail=0
run() {   # run <logname> <command...>; keeps going on failure but remembers it
  local name=$1; shift
  echo "   \$ $*   (log: $LOGDIR/$name.log)"
  if "$@" > "$LOGDIR/$name.log" 2>&1; then echo "   ok"; else echo "   FAILED (see $LOGDIR/$name.log)"; fail=1; fi
}

LONG="orth_steps=20000 stage2_depths=100,500,1000,2000,5000,10000,20000 code_source=codeparrot/codeparrot-clean save_stage1=1 relearn_snapshots=1,2,5,10,25,50,100,500 relearn_snapshot_depth=5000"
if [ -n "${SMOKE:-}" ]; then
  FLAGS="--smoke"; SUF="_smoke"; SEEDS="0"
  LONG="orth_steps=1500 stage2_depths=100,500,1500 save_stage1=1 relearn_snapshots=1,5,10,50,300 relearn_snapshot_depth=500 weight_decay=0.1"
else
  FLAGS=""; SUF=""; SEEDS="0 1 2"
fi

step "run $RUN_ID on $(hostname), GPU $CUDA_VISIBLE_DEVICES"
$PY -c "import torch; ok=torch.cuda.is_available(); print('torch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if ok else 'NONE (CPU only)')"
git rev-parse --short HEAD 2>/dev/null | sed 's/^/code version: /'
free_gb=$(df -Pk . | awk 'NR==2 {print int($4/1048576)}')
echo "free disk here: ${free_gb} GB"
if [ -z "${SMOKE:-}" ] && [ "$free_gb" -lt 30 ]; then echo "need ~30 GB free for checkpoints; stopping"; exit 1; fi

# ---------------------------------------------------------------- data (all downloads first)
step "data: normal code, code without comments, long code (first run only; ~30 min)"
run data_normal  $PY vla.py --preset v2 $FLAGS --prepare-only
run data_strip   $PY vla.py --preset v2 $FLAGS --prepare-only --set strip_comments=1
run data_long    $PY vla.py --preset v2 $FLAGS --prepare-only --set $LONG
[ $fail -eq 0 ] || { echo "data preparation failed; stopping"; exit 1; }

# ---------------------------------------------------------------- step 1
step "STEP 1a: tokenizer check"
if [ -z "${SMOKE:-}" ]; then run tokstats $PY tokstats.py; cat results/tokstats.md 2>/dev/null; fi
step "STEP 1b: code without comments, seeds [$SEEDS], all arms (~3 h)"
run strip    $PY vla.py --preset v2 $FLAGS --seeds $SEEDS --tag strip$SUF --set strip_comments=1
run strip_d  $PY depths.py results/strip$SUF
run strip_p  $PY plots.py results/strip$SUF

# ---------------------------------------------------------------- step 2 (+ step 3 analysis)
step "STEP 2a: 20k code steps, weight decay 0.1 (as before), arms A C, seed 0 (~1.7 h)"
run long_wd    $PY vla.py --preset v2 $FLAGS --seeds 0 --arms A C --tag long_wd$SUF --set $LONG
step "STEP 2b: 20k code steps, weight decay 0 in stage 2, arms A C, seed 0 (~1.7 h)"
run long_nowd  $PY vla.py --preset v2 $FLAGS --seeds 0 --arms A C --tag long_nowd$SUF --set $LONG orth_weight_decay=0.0
step "STEP 2-3: reports"
for t in long_wd long_nowd; do
  run ${t}_d $PY depths.py results/$t$SUF
  run ${t}_l $PY layers.py results/$t$SUF
done

# ---------------------------------------------------------------- pack
ARCHIVE="results_$RUN_ID.tgz"
tar czf "$ARCHIVE" results/strip$SUF results/long_wd$SUF results/long_nowd$SUF results/tokstats.* data_cache/*_strip_stats.json "$LOGDIR" 2>/dev/null
step "packed $PWD/$ARCHIVE ($(du -h "$ARCHIVE" | cut -f1)); checkpoints stay in checkpoints/"
echo "   to pull it:   scp $(whoami)@$(hostname -f 2>/dev/null || hostname):$PWD/$ARCHIVE ."
[ $fail -eq 0 ] && echo "== all done $(date)" || echo "== finished WITH FAILURES $(date)"
exit $fail
