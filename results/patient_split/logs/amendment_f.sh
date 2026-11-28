#!/usr/bin/env bash
# Amendment F: build fold 1-4 artefacts, then in-domain explanation stability for folds 1-4.
set -euo pipefail
cd /Users/sajan/sajan/thesis
PY=.venv/bin/python; LOG=results/patient_split/logs
echo "[$(date)] build artefacts (PTQ rebuild + EfficientNet QAT re-run, folds 1-4)"
$PY scripts/build_fold_artifacts.py > $LOG/build_fold_artifacts.log 2>&1
for k in 1 2 3 4; do
  echo "[$(date)] explanation stability fold $k"
  $PY scripts/run_explanation_stability.py --fold $k > $LOG/explanation_stability_fold$k.log 2>&1
done
echo "[$(date)] amendment F complete"
