#!/usr/bin/env bash
# Idle re-run of the efficiency measurements (protocol deviations log, 2026-11-17 17:10).
# Waits until the 1-minute load average is < 2.0, keeps the daytime file, re-measures, re-analyses.
set -euo pipefail
cd /Users/sajan/sajan/thesis
PY=.venv/bin/python
LOG=results/patient_split/logs
EFF=results/patient_split/efficiency

load1() { sysctl -n vm.loadavg | awk '{print $2}'; }
DEADLINE=$(( $(date +%s) + 1800 ))   # wait at most 30 min for the load to settle
echo "[$(date)] waiting for load < 2.0 (now $(load1)); fallback start at $(date -r $DEADLINE +%H:%M)"
until awk -v l="$(load1)" 'BEGIN{exit !(l < 2.0)}'; do
  if (( $(date +%s) >= DEADLINE )); then
    echo "[$(date)] FALLBACK: load did not drop below 2.0 within 30 min; starting at load $(load1)"
    break
  fi
  sleep 30
done
echo "[$(date)] load $(load1) — starting"

[[ -f $EFF/efficiency_daytime.json ]] || cp $EFF/efficiency.json $EFF/efficiency_daytime.json
rm -f $EFF/efficiency.json   # run_efficiency.py merges into an existing file; start clean
$PY scripts/run_efficiency.py --repeats 5 > $LOG/efficiency_idle.log 2>&1
echo "[$(date)] efficiency done (load now $(load1))"
$PY scripts/analyze_ptq_study.py > $LOG/analysis_final.log 2>&1
echo "[$(date)] idle efficiency + final analysis complete"
