#!/usr/bin/env bash
# Sequential GPU chain after S1: S2 (internal ft1 stride-1) -> S4 (external ft1 stride-1) -> S3 (internal ft0 stride-8)
set -e
cd "${EXP_ROOT}"
P="${PYTHON:-python}"
L="rev3_clean_rerun_and_control/logs"
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
test -f rev3_clean_rerun_and_control/models/stage1/best_i3d_v3.pth
$P rev3_clean_rerun_and_control/code/s2_extract.py --set internal --backbone ft1 --stride 1 > $L/s2_internal_ft1_s1.log 2>&1
$P rev3_clean_rerun_and_control/code/s2_extract.py --set external --backbone ft1 --stride 1 > $L/s4_external_ft1_s1.log 2>&1
$P rev3_clean_rerun_and_control/code/s2_extract.py --set internal --backbone ft0 --stride 8 > $L/s3_internal_ft0_s8.log 2>&1
$P rev3_clean_rerun_and_control/code/s2_extract.py --set external --backbone ft0 --stride 8 > $L/s3b_external_ft0_s8.log 2>&1
echo CHAIN_DONE
