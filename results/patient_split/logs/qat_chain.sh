#!/usr/bin/env bash
# QAT continuation after the fold-0 timing gate passed (3482 s active <= 3600 s):
# EfficientNet-B0 folds 1-4, MobileNetV3-Small folds 0-4, then re-run efficiency,
# analysis and RQ3 so QAT appears with the same pre-specified rules.
set -euo pipefail
cd /Users/sajan/sajan/thesis
PY=.venv/bin/python; LOG=results/patient_split/logs
for k in 1 2 3 4; do echo "[$(date)] QAT efficientnet_b0 fold $k"
  $PY scripts/run_qat.py --config configs/patient_split/efficientnet_b0.yaml --only-fold $k > $LOG/qat_effnet_fold$k.log 2>&1; done
for k in 0 1 2 3 4; do echo "[$(date)] QAT mobilenetv3 fold $k"
  $PY scripts/run_qat.py --config configs/patient_split/mobilenetv3.yaml --only-fold $k > $LOG/qat_mnv3_fold$k.log 2>&1; done
echo "[$(date)] efficiency"; $PY scripts/run_efficiency.py --repeats 5 > $LOG/efficiency_qat.log 2>&1
echo "[$(date)] analysis"; $PY scripts/analyze_ptq_study.py > $LOG/analysis_qat.log 2>&1
echo "[$(date)] RQ3 occlusion"; $PY scripts/run_occlusion.py > $LOG/occlusion_qat.log 2>&1
echo "[$(date)] QAT chain complete"
