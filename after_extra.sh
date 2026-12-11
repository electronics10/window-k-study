#!/bin/bash
# Queued after after_seed.sh: SSS on all test runs, level-fix check, re-score with SSS on 10 runs,
# figures; then overnight second seed for k3, k7, k9 and a final re-score.
cd "$(dirname "$0")"
export TQDM_DISABLE=1
while kill -0 "$1" 2>/dev/null; do sleep 60; done
log() { echo "[$(date '+%F %T')] $*" >> runs/pipeline.log; }
pixi run python sss_run.py                    >> runs/sss.log 2>&1;    log "sss (all 10) exit=$?"
pixi run python level_fix.py                  >> runs/level.log 2>&1;  log "level_fix exit=$?"
pixi run python evaluate_k.py --target same  --models k1 k3 k5 k7 k9 k1_seed1 k5_seed1 >> runs/eval.log 2>&1; log "evaluate same (sss 10) exit=$?"
pixi run python evaluate_k.py --target split --models k1 k3 k5 k7 k9 >> runs/eval.log 2>&1; log "evaluate split (sss 10) exit=$?"
pixi run python recon_eval.py                 >> runs/recon.log 2>&1;  log "recon (sss 10) exit=$?"
pixi run python make_figures.py               >> runs/eval.log 2>&1;  log "figures (extra) exit=$?"
pixi run python sweep_k.py --k 3 7 9 --seed 1 --epochs 15 >> runs/sweep.log 2>&1; log "seed1 k3 k7 k9 exit=$?"
pixi run python evaluate_k.py --target same >> runs/eval.log 2>&1; log "evaluate same (all seeds) exit=$?"
pixi run python make_figures.py               >> runs/eval.log 2>&1;  log "figures (all seeds) exit=$?"
log "extra all done"
