#!/usr/bin/env bash
# Amendment D: D-1 in-domain explanation stability, then D-2 batch-1 memory on an idle machine.
set -euo pipefail
cd /Users/sajan/sajan/thesis
PY=.venv/bin/python; LOG=results/patient_split/logs
echo "[$(date)] D-1 explanation stability"
$PY scripts/run_explanation_stability.py > $LOG/explanation_stability.log 2>&1
echo "[$(date)] D-1 done; waiting for load < 2.0 (max 30 min), now $(sysctl -n vm.loadavg | awk '{print $2}')"
DEADLINE=$(( $(date +%s) + 1800 ))
until awk -v l="$(sysctl -n vm.loadavg | awk '{print $2}')" 'BEGIN{exit !(l < 2.0)}'; do
  (( $(date +%s) >= DEADLINE )) && { echo "[$(date)] FALLBACK start at load $(sysctl -n vm.loadavg | awk '{print $2}')"; break; }
  sleep 30
done
echo "[$(date)] D-2 batch-1 memory (load $(sysctl -n vm.loadavg | awk '{print $2}'))"
$PY scripts/run_memory_batch1.py > $LOG/memory_batch1.log 2>&1
echo "[$(date)] amendment D complete"
