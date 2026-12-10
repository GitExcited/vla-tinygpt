#!/bin/bash
# Big batch: one training run per array task. jobs.txt has one line per run: "<dataset> <lr> <warmup> <seed>".
# Settings: batch 64 x 1,024 tokens (8 micro-batches of 8), 625 steps.
# Make the list:  bash make_jobs.sh        Submit ONCE:  sbatch --array=1-$(wc -l < jobs.txt)%12 job_array.sh
# A task whose result file is already complete does nothing, so a resubmit only fills the gaps.
#SBATCH --job-name=pf
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=logs/run-%A_%a.out
set -u
W=${PF_DIR:-$SCRATCH/predict-forgetting}; cd "$W"
type module >/dev/null 2>&1 || source /etc/profile
module load python arrow
source "$W/env/bin/activate"
export HF_HOME=$W/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
read -r NAME LR WARM SEED < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "${JOBS:-jobs.txt}")
LRTAG=$(python -c "print('%g' % float('$LR'))")                  # run.py writes the rate this way (1e-5 -> 1e-05)
OUT=${OUT:-results}; MODEL=${MODEL:-EleutherAI/pythia-160m}        # another model: sbatch --export=ALL,MODEL=...,OUT=...
if grep -qs '"step": 625,' "$OUT/${NAME}_lr${LRTAG}_w${WARM}_s${SEED}_b64.jsonl"; then echo "already complete: $NAME seed $SEED"; exit 0; fi
python run.py --data data --name "$NAME" --model "$MODEL" --lr "$LR" --warmup "$WARM" --seed "$SEED" --steps 625 --bs 8 --accum 8 \
  --evals 0,1,3,6,12,25,62,125,250,375,500,625 --out "$OUT" ${EXTRA:-}
