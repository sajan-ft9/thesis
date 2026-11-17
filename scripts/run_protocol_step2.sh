#!/usr/bin/env bash
# Protocol steps 2 + 4 (reports/RESEARCH_PROTOCOL.md), run after the patient-split k-fold
# training has finished: PTQ outputs -> analysis -> efficiency -> analysis (with efficiency)
# -> occlusion (RQ3). Stops at the first failure. QAT (step 3) is run separately.
#
# Usage: bash scripts/run_protocol_step2.sh [TRAINING_PID]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOG=results/patient_split/logs

if [[ -n "${1:-}" ]]; then
  echo "[$(date)] waiting for training process $1 to exit"
  while kill -0 "$1" 2>/dev/null; do sleep 60; done
fi

missing=0
for m in efficientnet_b0 resnet18 mobilenetv3_small; do
  for k in 0 1 2 3 4; do
    [[ -f models/patient_split/${m}_kfold${k}_best.pth ]] || { echo "missing ${m}_kfold${k}"; missing=1; }
  done
done
[[ $missing -eq 0 ]] || { echo "[$(date)] training incomplete — aborting"; exit 1; }

for c in efficientnet_b0 resnet18 mobilenetv3; do
  echo "[$(date)] PTQ study: $c"
  $PY scripts/run_ptq_study.py --config configs/patient_split/$c.yaml > $LOG/ptq_$c.log 2>&1
done

echo "[$(date)] analysis (without efficiency)"
$PY scripts/analyze_ptq_study.py > $LOG/analysis_1.log 2>&1

echo "[$(date)] efficiency (isolated processes)"
$PY scripts/run_efficiency.py --repeats 5 > $LOG/efficiency.log 2>&1

echo "[$(date)] analysis (with efficiency)"
$PY scripts/analyze_ptq_study.py > $LOG/analysis_2.log 2>&1

echo "[$(date)] RQ3 occlusion"
$PY scripts/run_occlusion.py > $LOG/occlusion.log 2>&1

echo "[$(date)] step 2 + 4 complete"
