#!/bin/bash
# Write jobs.txt: every dataset that prep.py built, three seeds, learning rate 1e-5, 25 warmup steps.
W=${PF_DIR:-$SCRATCH/predict-forgetting}; cd "$W"
: > jobs.txt
for seed in ${SEEDS:-0 1 2}; do
  for m in data/*_meta.json; do
    n=$(basename "$m" _meta.json)
    echo "$n ${LR:-1e-5} ${WARMUP:-25} $seed" >> jobs.txt
  done
done
wc -l jobs.txt
