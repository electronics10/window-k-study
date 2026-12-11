#!/bin/bash
# Queued after after_sweep.sh: last-epoch sensitivity check, then refresh figures.
cd "$(dirname "$0")"
export TQDM_DISABLE=1
while kill -0 "$1" 2>/dev/null; do sleep 60; done
log() { echo "[$(date '+%F %T')] $*" >> runs/pipeline.log; }
pixi run python evaluate_k.py --ckpt last --models k1 k3 k5 k7 k9 --save_planes 0 >> runs/eval.log 2>&1; log "evaluate last exit=$?"
pixi run python make_figures.py >> runs/eval.log 2>&1; log "figures (final) exit=$?"
