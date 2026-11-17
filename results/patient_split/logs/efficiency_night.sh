#!/usr/bin/env bash
# Night re-run of the efficiency measurements on an idle machine (protocol deviations log,
# 2026-11-17 14:30). Waits for the QAT chain to complete and for 23:30, keeps the daytime
# file as efficiency_daytime.json, re-measures everything, then re-runs the analysis.
set -euo pipefail
cd /Users/sajan/sajan/thesis
PY=.venv/bin/python
LOG=results/patient_split/logs
EFF=results/patient_split/efficiency

echo "[$(date)] waiting for QAT chain to complete"
until grep -q "QAT chain complete" $LOG/qat_parallel.log 2>/dev/null; do
  if grep -q "abort" $LOG/qat_parallel.log 2>/dev/null; then echo "[$(date)] QAT chain aborted — not running"; exit 1; fi
  sleep 60
done
echo "[$(date)] QAT chain complete; waiting for 23:30"
until [[ "$(date +%H%M)" -ge 2330 ]]; do sleep 60; done

cp $EFF/efficiency.json $EFF/efficiency_daytime.json
rm $EFF/efficiency.json   # run_efficiency.py merges into an existing file; start clean
echo "[$(date)] night efficiency run"
$PY scripts/run_efficiency.py --repeats 5 > $LOG/efficiency_night.log 2>&1
echo "[$(date)] analysis with night efficiency"
$PY scripts/analyze_ptq_study.py > $LOG/analysis_final.log 2>&1
echo "[$(date)] night efficiency complete"
