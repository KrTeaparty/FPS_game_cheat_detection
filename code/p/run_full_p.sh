#!/usr/bin/env bash
# Frozen full run, variant p (mask P, best_i3d_p.pth). Mirrors the v3 chains (run_chain_extract/heads, run_after_recording,
# run_followup) with MASK_VARIANT=p. Resume-safe: every step skips work already on disk. One GPU job at a time.
set -u
cd "${EXP_ROOT}"
P="${PYTHON:-python}"
L="rev3_clean_rerun_and_control/logs/full_p"; mkdir -p "$L"
C="rev3_clean_rerun_and_control/code"
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 MASK_VARIANT=p
step() { local name="$1"; shift; echo "=== $(date '+%m-%d %H:%M:%S') $name"; "$@" > "$L/$name.log" 2>&1 || { echo "FAILED: $name (see $L/$name.log)"; exit 1; }; }

# 0. inputs present and verified
test -f rev3_clean_rerun_and_control/models/stage1/best_i3d_p.pth
"$P" -c "import json,sys; r=json.load(open('rev3_clean_rerun_and_control/results/reencode_eval_rounds.json')); sys.exit(0 if r['n']==111 and r['n_bad']==0 else 1)" || { echo "FAILED: re-encode check"; exit 1; }

# 1. features (stride-8 internal ft1p/ft0p already extracted; stride 1 for the stride analysis and the evaluation sets)
step ext_internal_ft1p_s8  $P $C/s2_extract.py --set internal --backbone ft1 --stride 8 --mask p
step ext_internal_ft0p_s8  $P $C/s2_extract.py --set internal --backbone ft0 --stride 8 --mask p
step ext_external_ft1p_s1  $P $C/s2_extract.py --set external --backbone ft1 --stride 1 --mask p
step ext_ctrl_ft1p_s1      $P $C/s2_extract.py --set ctrl --backbone ft1 --stride 1 --mask p
step ext_hl_ft1p_s8        $P $C/s2_extract.py --set hl --backbone ft1 --stride 8 --mask p
step ext_internal_ft1p_s1  $P $C/s2_extract.py --set internal --backbone ft1 --stride 1 --mask p

# 2. heads (pd primary 5 heads x 3 seeds, FT0, strides, secondary splits)
for plan in primary_s2025 ft0 primary_extra_seeds ft0_extra_seeds strides secondary map; do
  step "s5_$plan" $P $C/s5_heads.py --plan $plan
done
step baselines_full  $P $C/s5b_baselines.py
step urdmu_segs      $P $C/s20_urdmu_segments.py
step rescore_all     $P $C/s10_rescore.py ft1p_ ft0p_

# 3. evaluation sets
step ext_eval        $P $C/s7_external.py --version p --groups pro,cheat,ctrl
step ext_eval_pc     $P $C/s7_external.py --version p --groups pro,cheat
step exp19           $P $C/s11_exp19.py --version p
step unit_eval       $P $C/s19_unit_eval.py p
"$P" -c "import json,sys; r=json.load(open('rev3_clean_rerun_and_control/results_p/unit_eval_p.json')); sys.exit(1 if r.get('heads_missing') else 0)" || { echo "FAILED: heads missing in unit_eval"; exit 1; }
step exp20           $P $C/s33_exp20.py

# 4. additional analyses
step conf_extract    $P $C/s12_confounders.py extract
step conf_train      $P $C/s12_confounders.py train
step rescore_conf    $P $C/s10_rescore.py ft1phudonly ft1psbonly
step conf_eval       $P $C/s12_confounders.py evaluate --device cuda
step timing          $P $C/s13_timing.py
step stride_loc      $P $C/s14_stride_localization.py
step agg_s5          $P $C/s6_metrics.py --aggregate --variant s5
step agg_rescored    $P $C/s6_metrics.py --aggregate --variant rescored
step agg_seg16       $P $C/s6_metrics.py --aggregate --variant seg16
step calib           $P $C/s15_calibration_ppv_types.py
step temporal        $P $C/s16_temporal_confound.py
step selection       $P $C/s21_selection_sensitivity.py
step selection_sum   $P $C/s21b_selection_summary.py
echo "=== $(date '+%m-%d %H:%M:%S') FULL_P_DONE"
