#!/usr/bin/env bash
# Waits for the training queue (sweep + seed-1 runs), then evaluates and draws figures.
cd "$(dirname "$0")"
while pgrep -f "sweep_k.py" > /dev/null; do sleep 120; done
export TQDM_DISABLE=1
{
  echo "=== eval start $(date)"
  pixi run python evaluate_k.py --target same
  pixi run python evaluate_k.py --target split --save_planes 0
  pixi run python evaluate_k.py --ckpt last --save_planes 0
  pixi run python make_figures.py
  pixi run python concept_figures.py
  echo "=== eval done $(date)"
} >> runs/eval.log 2>&1
