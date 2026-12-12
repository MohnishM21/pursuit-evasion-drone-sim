#!/usr/bin/env bash
# Every experiment in the README, as two chains that share one GPU.
#   bash scripts/run_all.sh
# Chain A: self-play seed 0, then the agility sweep and the exploitability runs.
# Chain B: self-play seed 1, then the physical-escape run and the final evaluation.
set -e
cd "$(dirname "$0")/.."
PY="./.venv/Scripts/python"
[ -x "$PY" ] || PY=python
T="--threads 4"
mkdir -p logs

chain_a() {
  $PY scripts/train_selfplay.py --seed 0 $T > logs/selfplay_seed0.log 2>&1
  $PY scripts/agility.py --run selfplay_seed0 $T > logs/agility.log 2>&1
  for job in "evader learned:selfplay_seed0" "pursuers learned:selfplay_seed0" "evader intercept" "pursuers gap"; do
    set -- $job
    $PY scripts/best_response.py --learner "$1" --opponent "$2" $T > "logs/br_$1_vs_${2//:/-}.log" 2>&1
  done
  echo "$(date +%T) chain A done"
}

chain_b() {
  $PY scripts/train_selfplay.py --seed 1 $T > logs/selfplay_seed1.log 2>&1
  $PY scripts/train_selfplay.py --seed 0 --physical-escape --iterations 400 $T > logs/selfplay_physical.log 2>&1
  until [ -f models/selfplay_seed0/final.pt ]; do sleep 30; done
  $PY scripts/evaluate.py --run selfplay_seed0 --run selfplay_seed1 --run selfplay_seed0_physical $T > logs/evaluate.log 2>&1
  $PY scripts/finish_diagnosis.py --run selfplay_seed0 --run selfplay_seed1 --run selfplay_seed0_physical $T > logs/finish_diagnosis.log 2>&1
  echo "$(date +%T) chain B done"
}

chain_a & chain_b & wait
echo "$(date +%T) all done"
