#!/usr/bin/env bash
# pre-set follow-up of s31: HUD-adjacent weak blocks only; starts after the ft0+P probe (no concurrent GPU jobs)
cd "${EXP_ROOT}"
P="${PYTHON:-python}"; L="rev3_clean_rerun_and_control/logs"
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
until grep -qE "P_FT0_DONE|FAILED" $L/run_p_probe_ft0.log 2>/dev/null; do sleep 30; done
$P rev3_clean_rerun_and_control/code/s31_weak_block_reliance.py hud > $L/s31_weak_block_reliance_hud.log 2>&1 || { echo S31HUD_FAILED; exit 1; }
echo S31HUD_DONE
