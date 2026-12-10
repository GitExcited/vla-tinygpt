#!/bin/bash
# The before-training signals for every dataset in data/ (no training). One GPU, well under an hour.
# Submit from the work folder:  sbatch job_signals.sh
#SBATCH --job-name=pf-signals
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=logs/signals-%j.out
set -u
W=${PF_DIR:-$SCRATCH/predict-forgetting}; cd "$W"
type module >/dev/null 2>&1 || source /etc/profile
module load python arrow
source "$W/env/bin/activate"
export HF_HOME=$W/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
python signals.py --data data --names all --model "${MODEL:-EleutherAI/pythia-160m}" --bs "${BS:-4}" --out "${OUT:-signals}"
echo SIGNALS_DONE
