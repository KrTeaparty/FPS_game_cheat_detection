#!/usr/bin/env bash
# FT effect under mask P: wait for s31 (GPU) -> ft0 + mask P stride-8 extraction -> UR-DMU pd seed2025
cd "${EXP_ROOT}"
P="${PYTHON:-python}"
L="rev3_clean_rerun_and_control/logs"
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
until [ -f rev3_clean_rerun_and_control/results/weak_block_reliance_p.json ] || grep -qE "Traceback" $L/s31_weak_block_reliance.log 2>/dev/null; do sleep 30; done
pgrep -f s31_weak_block_reliance >/dev/null && sleep 60
$P rev3_clean_rerun_and_control/code/s2_extract.py --set internal --backbone ft0 --stride 8 --mask p > $L/s2_internal_ft0p_s8.log 2>&1 || { echo EXTRACT_FAILED; exit 1; }
$P rev3_clean_rerun_and_control/code/s5_heads.py --plan p_probe_ft0 > $L/s5_p_probe_ft0.log 2>&1 || { echo HEADS_FAILED; exit 1; }
echo P_FT0_DONE
