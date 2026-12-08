# Code for "Beyond clip accuracy: HUD shortcut auditing and same-match evaluation for video-based first-person shooter cheat detection"

This repository holds the analysis code, the extracted I3D features (as release assets) and an anonymized subset of the video clips used in the paper. The scripts are the ones that were executed, with machine-specific absolute paths replaced by environment variables (see Notes). `ORIGINAL_SHA256.txt` lists the SHA-256 of each file before the path replacement (as executed for the scripts).

The code of the earlier version of this project (master's thesis) is kept in the git history, at commit `ffc9bc9e`.

## Data
### Sample clips (`Sample_data/`)
Ten clips from the internal data set, chosen at random (5 Normal, 5 Cheat), 1920x1080 at 30 fps. `clips.csv` gives each clip's class and the cross-validation fold in which it was a test clip.
- The HUD regions removed by mask P are painted black.
- Player name tags above characters are pixelated. The boxes were marked on every frame by visual inspection, not by an automatic text detector, and every output frame was checked again.
- The outlines visible through walls come from the replay viewer's x-ray option used when the videos were rendered, not from a cheat.

### Extracted I3D features (release assets)
The features are attached to the GitHub release [`features-v1`](https://github.com/KrTeaparty/FPS_game_cheat_detection/releases/tag/features-v1). They were extracted with the fine-tuned I3D backbone with mask P applied, the setting of the main results. Each `.npy` file is a float32 array of shape (number of snippets, 1024).

| File | Contents |
|---|---|
| `features_internal_s8.zip` (426 MB) | `internal_s8/`: 3,580 internal clips, stride 8 (2,131 Cheat, 1,449 Normal; 3,513 used in the analysis). `clips.csv`: class, match, anonymous player cluster (254 in all, 251 in the analysis), test fold, whether the clip is in the analysis. Cheat clips and matches are named `Bot_*`. `mask_P.json`: mask P rectangles as (y1, y2, x1, x2) in the 224x224 input |
| `features_samematch_s1_controls.zip` (1.57 GB) | `samematch_s1/`: control players of matches M1–M8, stride 1 |
| `features_samematch_s1_cheaters_normal_pro.zip` (1.34 GB) | `samematch_s1/`: cheaters of M1–M8, players of normal matches, and one professional match, stride 1 |

`samematch_s1/rounds.csv` (in both same-match archives) lists each file's group (`cheat`, `ctrl`, `norm`, `pro`), match, role and round, and whether the match was cancelled for cheating. Roles: `S` is the cheater evaluated in the paper, `S2` a second cheater in the same match, `C1`–`C3` the controls, `K1`–`K3` players of normal matches. Role is blank for the professional match, and `cancelled_for_cheating` is blank for normal and professional matches. Extract both archives into the same folder.

SHA-256 of the archives:
```
9841be00b697107af89d875d3f228695e901c3482f0bf69277bb5796703b5190  features_internal_s8.zip
dcb285ccd10b98725c18615d6a72a026a247fb481c569847e79d3c9838bbabf1  features_samematch_s1_controls.zip
d4932e284435ae4734de87e28296e97e5f7e3bdc6a8f96d4ae869566573d12a9  features_samematch_s1_cheaters_normal_pro.zip
```

Raw videos, replays, checkpoints and player names are not released.

## Check the files (no installation needed)
```
python verify_package.py --json-only
```
Uses the Python standard library only. Exit code 0 and `"pass": true` mean every file in the repository matches `MANIFEST.sha256`.

## Layout
- `code/p/`: experiment scripts
- `code/base/`: modules of the original pipeline that the scripts import (traced automatically with Python AST)
- `code/audit/`: map-cue audit script and its shared module
- `Sample_data/`: anonymized sample clips
- `requirements.txt`: dependencies
- `third_party_SOURCES.txt`: source and commit of the official baseline implementations (RTFM, MGFN, Sultani)

## Scripts by manuscript section
| Section | Scripts (`code/p/`) |
|---|---|
| Shared settings, HUD mask P | `v3_common.py` |
| 2.2 I3D fine-tuning and feature extraction | `s1_stage1_ft.py`, `s2_extract.py` |
| 2.2.3, 2.4 Heads (8), splits, inner-validation checkpoint selection, group-leakage check, official baselines | `s5_heads.py`, `s5b_baselines.py`, `baselines_official.py` |
| 2.3, 3.1 HUD leakage audit: narrower-mask edge leak | `s22_mask_edge_check.py`, `s23_mask_edge_scan.py`, `s24_widened_mask_eval.py` |
| 2.3, 3.1 Block information scan and mask P design | `s25_info_scan.py`, `s26_mask_scan2.py`, `s27_transfer_check.py` |
| 2.3, 3.1 Planted-cue test, reliance on remaining weak blocks | `s39_planted_cue.py`, `s31_weak_block_reliance.py` |
| 2.4.7 Statistics (pooled / fold mean, cluster bootstrap, permutation test), CI checks | `s6_metrics.py`, `s34_ci_check.py` |
| 3.2 Clip and match results, result tables | `s9p_report_tables.py`, `s9p_extra_tables.py`, `verify_report_p.py` |
| 3.2 Stride and segment-count sensitivity | `s20_urdmu_segments.py` |
| 3.2 Checkpoint-selection sensitivity | `s21_selection_sensitivity.py`, `s21b_selection_summary.py` |
| 3.2 Robustness to resolution, compression and cropping | `s12_confounders.py`, `s35_codec_compare.py` |
| 3.2.3 Recording-session checks (collection period, game update, map cue) | `s16_temporal_confound.py`, `s42_patch_window.py`, `code/audit/a4_meta_cues.py` |
| 3.2 Label audit sample (the answer key is not included) | `s17_label_audit_pack.py` |
| 2.4.5, 3.3 Same-match evaluation: recording preparation, scoring | `s8_ctrl_prepare.py`, `s32_reencode_eval_rounds.py`, `s10_rescore.py`, `s7_external.py`, `s19_unit_eval.py` |
| 2.4.5, 3.3 Same-match matches M1–M8 (all heads) | `s11_exp19.py`, `s43_expanded_eval.py`, `s50_intake_check.py`, `s49_new_matches_eval.py`, `run_new_matches.sh` |
| 3.3, 3.4 Cancelled-match primary analysis, kill-count check, alarm rates on M1–M8 | `s51_revision_checks.py` |
| 2.4.6, 3.4 Fixed-threshold alarm rate, review table | `s43_expanded_eval.py`, `s40_operating_table.py`, `s41_spin_ctrl_explore.py` |
| 3.5 Temporal localization | `s14_stride_localization.py` |
| 3.6 Calibration and PPV, processing time | `s15_calibration_ppv_types.py`, `s13_timing.py` |
| Highlight-clip control | `s33_exp20.py`, `s28_check_hl_clips.py` |
| Figures | `s37_figures.py`, `s38_fig_cheat_candidates.py`, `s38b_r11_sheet.py`, `s38c_fig1a_wallhack.py` |
| Run order | `run_full_p.sh`, `run_after_full_p.sh`, `run_report_p.sh`, `run_chain_extract.sh`, `run_p_probe_ft0.sh`, `run_s31_hud.sh`, `run_new_matches.sh` |

## Notes
- Set these environment variables before running: `REPO_ROOT` (folder that contains `raw_data/`, the raw videos, which are not released), `EXP_ROOT` (experiment folder that contains `rev3_clean_rerun_and_control/`), `TORCH_HUB_DIR` (local copy of facebookresearch/pytorchvideo), `PYTHON` (interpreter for the `run_*.sh` scripts). The scripts read raw videos and intermediate results that are not released; the extracted features above correspond to the inputs of the head training and evaluation steps, but running the scripts on them requires adapting the paths in `code/p/v3_common.py`. The scripts in `code/p/` import modules from `code/base/`, so add `code/base` (and `code/p`) to `PYTHONPATH`.
- Results with mask P were produced with the environment variable `MASK_VARIANT=p` (results folder `results_p/`; the default is the narrower mask). The narrower-mask leak checks (s22–s24) ran with the default.
- `s43_expanded_eval.py` reads an author identifier from the environment variable `AUTHOR_KEY`; no player names are stored in the code.

## License
MIT License. See [LICENSE](LICENSE).
