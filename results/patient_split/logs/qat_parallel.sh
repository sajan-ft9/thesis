#!/usr/bin/env bash
# Replaces qat_chain.sh from EfficientNet fold 3 onward (2026-11-17 ~12:45) to use idle CPU:
# QAT uses ~1.3 of 8 cores, so the MobileNetV3 folds run in parallel with the remaining
# EfficientNet folds. Folds are independent processes with fixed per-fold seeds and write
# to separate files; settings are unchanged. Downstream steps start only when all 10 QAT
# results are present.
set -euo pipefail
cd /Users/sajan/sajan/thesis
PY=.venv/bin/python
LOG=results/patient_split/logs
FOLD3_PID="$1"

has_qat() {  # model fold
  $PY - "$1" "$2" <<'EOF'
import sys, numpy as np
k = np.load(f"results/patient_split/ptq/{sys.argv[1]}_kfold{sys.argv[2]}.npz").files
sys.exit(0 if all(f"QAT__{s}" in k for s in ("val", "test", "rsna")) else 1)
EOF
}

track_a() {
  echo "[$(date)] A: waiting for EfficientNet fold 3 (pid $FOLD3_PID)"
  while kill -0 "$FOLD3_PID" 2>/dev/null; do sleep 30; done
  has_qat efficientnet_b0 3 || { echo "[$(date)] A: fold 3 QAT result missing — abort"; return 1; }
  echo "[$(date)] A: QAT efficientnet_b0 fold 4"
  $PY scripts/run_qat.py --config configs/patient_split/efficientnet_b0.yaml --only-fold 4 > $LOG/qat_effnet_fold4.log 2>&1
  echo "[$(date)] A: done"
}

track_b() {
  for k in 0 1 2 3 4; do
    echo "[$(date)] B: QAT mobilenetv3 fold $k"
    $PY scripts/run_qat.py --config configs/patient_split/mobilenetv3.yaml --only-fold $k > $LOG/qat_mnv3_fold$k.log 2>&1
  done
  echo "[$(date)] B: done"
}

track_a & A=$!
track_b & B=$!
wait $A; wait $B

for m in efficientnet_b0 mobilenetv3_small; do
  for k in 0 1 2 3 4; do has_qat $m $k || { echo "[$(date)] missing QAT for $m fold $k — abort"; exit 1; }; done
done
echo "[$(date)] all 10 QAT results present"
echo "[$(date)] efficiency"; $PY scripts/run_efficiency.py --repeats 5 > $LOG/efficiency_qat.log 2>&1
echo "[$(date)] analysis";   $PY scripts/analyze_ptq_study.py > $LOG/analysis_qat.log 2>&1
echo "[$(date)] RQ3 occlusion"; $PY scripts/run_occlusion.py > $LOG/occlusion_qat.log 2>&1
echo "[$(date)] QAT chain complete"
