#!/usr/bin/env bash
# After run_after_full_p.sh printed AFTER_FULL_P_DONE: build the P report tables (s9p). Stops on FAILED upstream.
set -u
cd "${EXP_ROOT}"
P="${PYTHON:-python}"; V="rev3_clean_rerun_and_control"; A="$V/logs/after_full_p_driver.log"
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 MASK_VARIANT=p
while ! grep -q "AFTER_FULL_P_DONE" "$A" 2>/dev/null; do
  grep -q "FAILED" "$A" 2>/dev/null && { echo "follow-up FAILED - report not built"; exit 1; }
  sleep 120
done
echo "=== $(date '+%m-%d %H:%M:%S') s9p"
"$P" $V/code/s9p_report_tables.py > $V/logs/after_full_p/s9p.log 2>&1 && echo "=== $(date '+%m-%d %H:%M:%S') REPORT_P_DONE" || echo "FAILED: s9p"
