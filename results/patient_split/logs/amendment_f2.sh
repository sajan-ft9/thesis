#!/bin/bash
# Amendment F (continued): RSNA occlusion (box energy + agreement) for folds 1-4.
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python; LOG=results/patient_split/logs
while pgrep -f "run_explanation_stability.py --fold 3" >/dev/null; do sleep 30; done
for k in 1 2 3 4; do
  echo "[$(date)] RSNA occlusion fold $k" >> $LOG/amendment_f2_chain.log
  $PY scripts/run_occlusion.py --fold $k > $LOG/occlusion_fold$k.log 2>&1 || { echo "[$(date)] FAILED fold $k" >> $LOG/amendment_f2_chain.log; exit 1; }
done
echo "[$(date)] amendment F2 complete" >> $LOG/amendment_f2_chain.log
