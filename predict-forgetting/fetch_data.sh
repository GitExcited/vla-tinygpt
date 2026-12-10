#!/bin/bash
# Phase 1, on a LOGIN node (it has internet): download the files every dataset needs. No tokenizing.
# Usage:  nohup bash fetch_data.sh > logs/fetch.log 2>&1 &
set -u
W=${PF_DIR:-$SCRATCH/predict-forgetting}; cd "$W"; mkdir -p logs
type module >/dev/null 2>&1 || source /etc/profile
module load python arrow
source "$W/env/bin/activate"
export HF_HOME=$W/hf_cache PYTHONUNBUFFERED=1
python prep.py --out data --names "${1:-all}" --fetch
du -sh "$W/hf_cache"
echo FETCH_DONE
