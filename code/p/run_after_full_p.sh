#!/usr/bin/env bash
# Follow-up after run_full_p.sh (2026-11-28). Waits for FULL_P_DONE in the driver logs; stops on any FAILED.
#  1. s31 weak-block reliance, all + HUD-adjacent subsets, seeds 2025-2027 (features already on disk -> evaluation only;
#     2025 re-run adds the full-sample point estimates)   2. s35 mp4v vs h264 encoding comparison   3. s34 CI check (last)
set -u
cd "${EXP_ROOT}"
P="${PYTHON:-python}"; C="rev3_clean_rerun_and_control/code"; V="rev3_clean_rerun_and_control"
L="$V/logs/after_full_p"; mkdir -p "$L"
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 MASK_VARIANT=p
D="$V/logs/full_p_driver3.log $V/logs/full_p_driver_resume.log"
while ! cat $D 2>/dev/null | grep -q "FULL_P_DONE"; do
  cat $D 2>/dev/null | grep -q "FAILED" && { echo "full run FAILED - follow-up not started"; exit 1; }
  sleep 120
done
while powershell -NoProfile -c "if (@(Get-CimInstance Win32_Process | ? { \$_.Name -eq 'python.exe' -and \$_.CommandLine -like '*rev3_clean_rerun_and_control/code/s*' }).Count) {exit 0} else {exit 1}"; do sleep 30; done
step() { local name="$1"; shift; echo "=== $(date '+%m-%d %H:%M:%S') $name"; "$@" > "$L/$name.log" 2>&1 || { echo "FAILED: $name"; exit 1; }; }
for sd in 2025 2026 2027; do
  step s31_all_$sd $P $C/s31_weak_block_reliance.py all $sd
  step s31_hud_$sd $P $C/s31_weak_block_reliance.py hud $sd
done
step s35_codec $P $C/s35_codec_compare.py
step s34_ci_p  $P $C/s34_ci_check.py
echo "=== $(date '+%m-%d %H:%M:%S') AFTER_FULL_P_DONE"
