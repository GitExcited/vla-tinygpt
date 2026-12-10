#!/bin/bash
# Phase 2, as a CPU job (no internet needed): tokenize every dataset from the local cache, then check the result.
# Submit from the work folder:  sbatch job_prep.sh
#SBATCH --job-name=pf-prep
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=3:00:00
#SBATCH --output=logs/prep-%j.out
set -u
W=${PF_DIR:-$SCRATCH/predict-forgetting}; cd "$W"
type module >/dev/null 2>&1 || source /etc/profile
module load python arrow
command -v zstd >/dev/null || module load zstd
source "$W/env/bin/activate"
export HF_HOME=$W/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=true RAYON_NUM_THREADS=8
python prep.py --out data --names "${NAMES:-all}"
python check_data.py data
ls data/*_meta.json | wc -l
echo PREP_DONE
