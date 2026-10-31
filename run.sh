#!/usr/bin/env bash
set -euo pipefail

DATASET="theia"

N_LAYERS=2   # 3 for cadets and trace, 2 for theia
EMB_SIZE=16  # 64 for cadets, 16 for theia and trace
N_CLUSTERS=500
N_ENSEMBLES=2

SEED_START=0
SEED_END=9

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mkdir -p logs
LOGFILE="logs/${DATASET}_$(date +%Y%m%d_%H%M%S)_$$.txt"
echo "Log: $PWD/$LOGFILE"

for ((seed=SEED_START; seed<=SEED_END; seed++)); do
    python3 -u main_darpae3.py \
        --dataset "$DATASET" \
        --n_layers "$N_LAYERS" --emb_size "$EMB_SIZE" \
        --n_clusters "$N_CLUSTERS" --n_ensembles "$N_ENSEMBLES" \
        --seed "$seed" 2>&1 | tee -a "$LOGFILE"
done
echo "Done."
