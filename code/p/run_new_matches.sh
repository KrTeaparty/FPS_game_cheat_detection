#!/bin/bash
# New cancelled matches (M6+): intake check -> stride-1 P features (cheat + ctrl, existing files skipped) -> s49.
# Run only when no recording / gameplay is using the GPU.
cd "${EXP_ROOT}"
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 MASK_VARIANT=p
P="${PYTHON:-python}"; C="rev3_clean_rerun_and_control/code"; L="rev3_clean_rerun_and_control/logs/new_matches"; mkdir -p $L
$P $C/s50_intake_check.py > $L/intake.log 2>&1 || { echo INTAKE_FAILED; cat $L/intake.log; exit 1; }
$P $C/s2_extract.py --set external --backbone ft1 --stride 1 --mask p > $L/ext_external.log 2>&1 || { echo EXT_EXTERNAL_FAILED; exit 1; }
$P $C/s2_extract.py --set ctrl --backbone ft1 --stride 1 --mask p > $L/ext_ctrl.log 2>&1 || { echo EXT_CTRL_FAILED; exit 1; }
$P $C/s49_new_matches_eval.py > $L/s49.log 2>&1 || { echo S49_FAILED; exit 1; }
echo NEW_MATCHES_DONE
