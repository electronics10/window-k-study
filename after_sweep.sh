#!/bin/bash
# Runs after the main sweep: evaluation -> reconstructions -> figures -> second seed.
cd "$(dirname "$0")"
export TQDM_DISABLE=1
PID=$1
while kill -0 "$PID" 2>/dev/null; do sleep 60; done
log() { echo "[$(date '+%F %T')] $*" >> runs/pipeline.log; }
log "sweep finished"
pixi run python evaluate_k.py --target same  >> runs/eval.log 2>&1; log "evaluate same exit=$?"
pixi run python evaluate_k.py --target split >> runs/eval.log 2>&1; log "evaluate split exit=$?"
pixi run python recon_eval.py                >> runs/recon.log 2>&1; log "recon exit=$?"
pixi run python make_figures.py              >> runs/eval.log 2>&1; log "figures exit=$?"
pixi run python sweep_k.py --k 1 5 --seed 1 --epochs 15 >> runs/sweep.log 2>&1; log "seed1 exit=$?"
pixi run python evaluate_k.py --target same  >> runs/eval.log 2>&1; log "evaluate same (with seed1) exit=$?"
log "all done"
