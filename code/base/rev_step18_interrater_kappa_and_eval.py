r"""
Step 18: Blind Two-Annotator Inter-Rater Agreement (Cohen's kappa) & Multi-GT Sensitivity Analysis.

Computes:
  1. Exact frame-level (30fps) & 1-second inter-rater agreement between independent
     Annotator 1 (`annotator_1.csv`) and Annotator 2 (`annotator_2.csv`) across all 12 rounds
     (global, Spinbot 3R vs Wallhack 9R, and per-round).
  2. Multi-GT localization sensitivity across 4 GT definitions:
       - A1_only (annotator_1.csv)
       - A2_only (annotator_2.csv)
       - Consensus_Intersection (A1 & A2)
       - Union (A1 | A2)
     evaluated identically with official Stride-8 overlap-averaged frame scores across
     all 6 v2 heads (UR-DMU, MGFN, TransMIL, RTFM, Direct Mean, Direct Max), always
     paired with Trivial All-Positive baselines and Within-Round Raw ROC-AUC (Gate 2).
  3. High-resolution 12-round side-by-side visualization of A1 vs A2 vs UR-DMU v2 scores.

Outputs:
  - $EXP_ROOT\revision_results\exp18_interrater_kappa_and_loc.json
  - interrater_a1_vs_a2_12rounds.png (next to this script)
"""
import csv
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score, cohen_kappa_score, f1_score, roc_auc_score

BASE_DIR = os.path.expandvars(r"$EXP_ROOT")
sys.path.insert(0, BASE_DIR)

from rev_exp2_baselines import BaselineTransformerNoDMU
from rev_step6_rtfm_mgfn_i3d_baselines import MGFNNet, RTFMNet
from rev_step8_continuous_annotation_helper import intervals_to_mask
from rev_step12_pro_hltv_eval import load_5fold_wsad
from rev_step15_fix_claude_audit import DenseSupervisedNet
from rev_step16_multihead_and_ppv_eval import expand_stride8_overlap, infer_seq, load_5fold_generic

CONT_DIR = os.path.join(BASE_DIR, "continuous_eval_data")
ANN_DIR = os.path.join(CONT_DIR, "annotations")
CONT_RES = os.path.join(CONT_DIR, "results")
DEB_DIR = os.path.join(BASE_DIR, "revision_results", "debiased_models")
REV_DIR = os.path.join(BASE_DIR, "revision_results")
FIG_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "interrater_a1_vs_a2_12rounds.png")

SPINBOT_ROUNDS = {"cheat_r05", "cheat_r06", "cheat_r21"}


def load_clean_annotations(csv_path):
    """Loads intervals by video id (stem), safely skipping EXAMPLE rows and empty-interval rows."""
    by_vid = defaultdict(list)
    notes_by_vid = defaultdict(list)
    behaviors_by_vid = defaultdict(list)
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            vf = (row.get("video_file") or "").strip()
            note = (row.get("notes") or "").strip()
            beh = (row.get("suspected_behavior") or "").strip()
            if not vf or "EXAMPLE" in vf.upper() or "예시" in note:
                continue
            vid = os.path.splitext(vf)[0]
            if note:
                notes_by_vid[vid].append(note)
            if beh:
                behaviors_by_vid[vid].append(beh)
            s_raw = (row.get("start_sec") or "").strip()
            e_raw = (row.get("end_sec") or "").strip()
            if not s_raw or not e_raw:
                # Explicitly register 0-interval round
                _ = by_vid[vid]
                continue
            by_vid[vid].append((float(s_raw), float(e_raw)))
    return by_vid, behaviors_by_vid, notes_by_vid


def smooth_1d(arr, win_frames):
    if win_frames <= 1:
        return arr
    pad = win_frames // 2
    padded = np.pad(arr, (pad, win_frames - 1 - pad), mode="edge")
    kernel = np.ones(win_frames, dtype=np.float32) / win_frames
    return np.convolve(padded, kernel, mode="valid")[: len(arr)]


def agreement_stats(m1, m2):
    m1 = np.asarray(m1, dtype=int)
    m2 = np.asarray(m2, dtype=int)
    n = len(m1)
    tp = int(np.sum((m1 == 1) & (m2 == 1)))
    fp = int(np.sum((m1 == 0) & (m2 == 1)))
    fn = int(np.sum((m1 == 1) & (m2 == 0)))
    tn = int(np.sum((m1 == 0) & (m2 == 0)))
    agree = (tp + tn) / n * 100.0 if n > 0 else 0.0
    union = tp + fp + fn
    iou = tp / union * 100.0 if union > 0 else 100.0
    f1 = (2 * tp / (2 * tp + fp + fn) * 100.0) if (2 * tp + fp + fn) > 0 else 100.0
    # Cohen's kappa safely handles constant arrays
    if len(np.unique(m1)) == 1 and len(np.unique(m2)) == 1:
        kappa = 1.0 if m1[0] == m2[0] else 0.0
    elif len(np.unique(m1)) == 1 or len(np.unique(m2)) == 1:
        kappa = 0.0
    else:
        kappa = float(cohen_kappa_score(m1, m2))
    # PABAK = 2 * p_o - 1
    pabak = 2.0 * ((tp + tn) / n) - 1.0 if n > 0 else 0.0
    return {
        "n_frames": n,
        "a1_pos_frames": int(m1.sum()),
        "a2_pos_frames": int(m2.sum()),
        "both_pos_frames": tp,
        "union_pos_frames": union,
        "a1_only_frames": fn,
        "a2_only_frames": fp,
        "both_neg_frames": tn,
        "pct_agreement": round(agree, 2),
        "frame_iou_pct": round(iou, 2),
        "frame_dice_f1_pct": round(f1, 2),
        "cohen_kappa": round(kappa, 4),
        "pabak": round(pabak, 4),
    }


def eval_gt_set(gt_masks_c12, c12_scores, p15_scores, thr=0.50):
    g_c = np.concatenate(gt_masks_c12)
    s_c = np.concatenate(c12_scores)
    g_all = np.concatenate(gt_masks_c12 + [np.zeros(len(x), dtype=int) for x in p15_scores])
    s_all = np.concatenate(c12_scores + p15_scores)

    # Trivial All-Positive baseline on the 12 cheat rounds
    gt_frac = float(g_c.mean())
    all_pos_tiou = gt_frac * 100.0
    all_pos_f1 = (2.0 * gt_frac / (1.0 + gt_frac) * 100.0) if gt_frac > 0 else 0.0

    # Pooled ROC / PR
    roc_c12 = float(roc_auc_score(g_c, s_c) * 100.0) if len(np.unique(g_c)) == 2 else None
    pr_c12 = float(average_precision_score(g_c, s_c) * 100.0) if len(np.unique(g_c)) == 2 else None
    roc_comb = float(roc_auc_score(g_all, s_all) * 100.0) if len(np.unique(g_all)) == 2 else None

    # 27R Union tIoU / F1 at thr
    pb_all = (s_all > thr).astype(int)
    inter = int(np.sum((g_all == 1) & (pb_all == 1)))
    union = int(np.sum((g_all == 1) | (pb_all == 1)))
    tiou_27r = inter / union * 100.0 if union > 0 else 0.0
    f1_27r = float(f1_score(g_all, pb_all, zero_division=0) * 100.0)

    # 12R-only tIoU / F1 at thr
    pb_c = (s_c > thr).astype(int)
    inter_c = int(np.sum((g_c == 1) & (pb_c == 1)))
    union_c = int(np.sum((g_c == 1) | (pb_c == 1)))
    tiou_12r = inter_c / union_c * 100.0 if union_c > 0 else 0.0

    # Within-round raw ROC (only on rounds with both pos and neg frames)
    within_rocs = []
    for gi, si in zip(gt_masks_c12, c12_scores):
        if 0 < gi.sum() < len(gi):
            within_rocs.append(float(roc_auc_score(gi, si) * 100.0))

    return {
        "gt_pos_frames": int(g_c.sum()),
        "gt_pos_sec": round(float(g_c.sum() / 30.0), 2),
        "gt_pos_rounds": int(sum(1 for g in gt_masks_c12 if g.sum() > 0)),
        "all_pos_baseline_tiou": round(all_pos_tiou, 2),
        "all_pos_baseline_f1": round(all_pos_f1, 2),
        "pooled_roc_c12": round(roc_c12, 2) if roc_c12 is not None else None,
        "pooled_pr_c12": round(pr_c12, 2) if pr_c12 is not None else None,
        "pooled_roc_comb_27r": round(roc_comb, 2) if roc_comb is not None else None,
        "tiou_27r_union": round(tiou_27r, 2),
        "f1_27r_union": round(f1_27r, 2),
        "tiou_12r_only": round(tiou_12r, 2),
        "within_round_roc_mean": round(float(np.mean(within_rocs)), 2) if within_rocs else None,
        "within_round_roc_n": len(within_rocs),
        "within_round_lt50_count": int(sum(1 for x in within_rocs if x < 50.0)),
    }


def main():
    os.chdir(BASE_DIR)
    cheat_meta = {r["id"]: r for r in json.load(open(os.path.join(CONT_RES, "cheat_metadata_all24.json"), encoding="utf-8"))}
    pro_meta = json.load(open(os.path.join(CONT_RES, "pro_metadata.json"), encoding="utf-8"))

    a1_iv, a1_beh, a1_notes = load_clean_annotations(os.path.join(ANN_DIR, "annotator_1.csv"))
    a2_iv, a2_beh, a2_notes = load_clean_annotations(os.path.join(ANN_DIR, "annotator_2.csv"))

    vids = sorted(a1_iv.keys())
    assert len(vids) == 12, f"Expected 12 rounds in A1, got {len(vids)}"
    assert set(vids) == set(a2_iv.keys()), f"Round mismatch A1 vs A2: {set(vids) ^ set(a2_iv.keys())}"

    # 1. Build frame masks (30fps) & 1-second masks for A1, A2, Intersection, Union
    m1_list, m2_list, mi_list, mu_list = [], [], [], []
    s1_list, s2_list = [], []
    per_round_report = []

    print("=" * 112)
    print("PART 1: BLIND INTER-RATER AGREEMENT (Annotator 1 vs Annotator 2, 12 Rounds / 667.8s)")
    print("=" * 112)
    print(
        f"{'Round':10s} {'Group':8s} {'Dur':>5s} | {'A1_sec':>6s} {'A2_sec':>6s} {'Inter':>6s} {'Union':>6s} | "
        f"{'IoU%':>6s} {'Agree%':>6s} {'Kappa':>7s} | A1 vs A2 Intervals"
    )
    print("-" * 112)

    for vid in vids:
        nf = int(cheat_meta[vid]["frames_30fps"])
        dur = nf / 30.0
        m1 = intervals_to_mask(a1_iv[vid], nf, 30.0)
        m2 = intervals_to_mask(a2_iv[vid], nf, 30.0)
        mi = ((m1 == 1) & (m2 == 1)).astype(int)
        mu = ((m1 == 1) | (m2 == 1)).astype(int)

        m1_list.append(m1)
        m2_list.append(m2)
        mi_list.append(mi)
        mu_list.append(mu)

        # 1-second resolution masks (ceiling rounding to whole seconds)
        n_sec = int(round(dur))
        s1_list.append(intervals_to_mask(a1_iv[vid], n_sec, 1.0))
        s2_list.append(intervals_to_mask(a2_iv[vid], n_sec, 1.0))

        st = agreement_stats(m1, m2)
        grp = "Spinbot" if vid in SPINBOT_ROUNDS else "Wallhack"
        if st["a2_pos_frames"] == 0:
            status = "A2_NoCheat"
        elif st["frame_iou_pct"] >= 80.0:
            status = "HighAgree"
        elif st["both_pos_frames"] > 0:
            status = "PartialOverlap"
        else:
            status = "Disjoint"

        iv1_s = ",".join(f"{a:.0f}-{b:.0f}" for a, b in a1_iv[vid]) or "None"
        iv2_s = ",".join(f"{a:.0f}-{b:.0f}" for a, b in a2_iv[vid]) or "None"
        print(
            f"{vid:10s} {grp:8s} {dur:5.1f} | {st['a1_pos_frames']/30:6.1f} {st['a2_pos_frames']/30:6.1f} "
            f"{st['both_pos_frames']/30:6.1f} {st['union_pos_frames']/30:6.1f} | "
            f"{st['frame_iou_pct']:6.1f} {st['pct_agreement']:6.1f} {st['cohen_kappa']:7.4f} | A1[{iv1_s}] vs A2[{iv2_s}]"
        )
        per_round_report.append({
            "video": vid,
            "group": grp,
            "dur_sec": round(dur, 2),
            "frames_30fps": nf,
            "a1_intervals": a1_iv[vid],
            "a2_intervals": a2_iv[vid],
            "a1_notes": a1_notes[vid],
            "a2_notes": a2_notes[vid],
            "a1_sec": round(st["a1_pos_frames"] / 30.0, 2),
            "a2_sec": round(st["a2_pos_frames"] / 30.0, 2),
            "inter_sec": round(st["both_pos_frames"] / 30.0, 2),
            "union_sec": round(st["union_pos_frames"] / 30.0, 2),
            "status": status,
            **st,
        })

    # Global & Subgroup Agreement
    global_30fps = agreement_stats(np.concatenate(m1_list), np.concatenate(m2_list))
    global_1fps = agreement_stats(np.concatenate(s1_list), np.concatenate(s2_list))

    spin_idx = [i for i, v in enumerate(vids) if v in SPINBOT_ROUNDS]
    wh_idx = [i for i, v in enumerate(vids) if v not in SPINBOT_ROUNDS]
    both_pos_idx = [i for i in range(len(vids)) if m2_list[i].sum() > 0]
    wh_both_pos_idx = [i for i in wh_idx if m2_list[i].sum() > 0]

    spin_30fps = agreement_stats(
        np.concatenate([m1_list[i] for i in spin_idx]),
        np.concatenate([m2_list[i] for i in spin_idx]),
    )
    wh_30fps = agreement_stats(
        np.concatenate([m1_list[i] for i in wh_idx]),
        np.concatenate([m2_list[i] for i in wh_idx]),
    )
    both_pos_30fps = agreement_stats(
        np.concatenate([m1_list[i] for i in both_pos_idx]),
        np.concatenate([m2_list[i] for i in both_pos_idx]),
    )
    wh_both_pos_30fps = agreement_stats(
        np.concatenate([m1_list[i] for i in wh_both_pos_idx]),
        np.concatenate([m2_list[i] for i in wh_both_pos_idx]),
    )

    print("-" * 112)
    print(
        f"GLOBAL 12R (30fps, N={global_30fps['n_frames']}f): "
        f"Cohen's kappa = {global_30fps['cohen_kappa']:.4f} | Agree = {global_30fps['pct_agreement']:.2f}% | "
        f"IoU = {global_30fps['frame_iou_pct']:.2f}% | Dice/F1 = {global_30fps['frame_dice_f1_pct']:.2f}% | "
        f"PABAK = {global_30fps['pabak']:.4f}"
    )
    print(
        f"GLOBAL 12R (1fps,  N={global_1fps['n_frames']}s): "
        f"Cohen's kappa = {global_1fps['cohen_kappa']:.4f} | Agree = {global_1fps['pct_agreement']:.2f}% | "
        f"IoU = {global_1fps['frame_iou_pct']:.2f}%"
    )
    print(
        f"  -> Spinbot 3R  (r05,r06,r21): kappa = {spin_30fps['cohen_kappa']:.4f} | "
        f"Agree = {spin_30fps['pct_agreement']:.2f}% | IoU = {spin_30fps['frame_iou_pct']:.2f}%"
    )
    print(
        f"  -> Wallhack 9R (all 9R):      kappa = {wh_30fps['cohen_kappa']:.4f} | "
        f"Agree = {wh_30fps['pct_agreement']:.2f}% | IoU = {wh_30fps['frame_iou_pct']:.2f}%"
    )
    print(
        f"  -> Both-Positive 9R (excl. r02,r07,r17): kappa = {both_pos_30fps['cohen_kappa']:.4f} | "
        f"Agree = {both_pos_30fps['pct_agreement']:.2f}% | IoU = {both_pos_30fps['frame_iou_pct']:.2f}%"
    )
    print(
        f"  -> Wallhack Both-Pos 6R:      kappa = {wh_both_pos_30fps['cohen_kappa']:.4f} | "
        f"Agree = {wh_both_pos_30fps['pct_agreement']:.2f}% | IoU = {wh_both_pos_30fps['frame_iou_pct']:.2f}%"
    )

    # 2. Multi-GT Localization Sensitivity across ALL 6 Models (Official Stride-8)
    print("\n" + "=" * 112)
    print("PART 2: MULTI-GT SENSITIVITY ANALYSIS ACROSS ALL 6 MODELS (OFFICIAL STRIDE-8, 27R UNION)")
    print("=" * 112)

    cheat_feats = {vid: np.load(os.path.join(CONT_RES, "cheat_feats_v2", f"{vid}.npy")) for vid in vids}
    pro_feats = [(r, np.load(os.path.join(CONT_RES, "pro_feats_v2", f"{r['id']}.npy"))) for r in pro_meta]

    model_specs = [
        ("UR_DMU_v2_seg16", lambda: load_5fold_wsad(os.path.join(DEB_DIR, "v2_ur_dmu_s16_fold{}.pkl"))),
        ("MGFN_v2_seg16", lambda: load_5fold_generic(lambda: MGFNNet(1024), os.path.join(DEB_DIR, "v2_mgfn_s16_fold{}.pkl"))),
        ("TransMIL_v2_seg16", lambda: load_5fold_generic(lambda: BaselineTransformerNoDMU(1024), os.path.join(DEB_DIR, "v2_trans_s16_fold{}.pkl"))),
        ("RTFM_v2_seg16", lambda: load_5fold_generic(lambda: RTFMNet(1024), os.path.join(DEB_DIR, "v2_rtfm_s16_fold{}.pkl"))),
        ("Direct_5Fold_MLP", lambda: load_5fold_generic(lambda: DenseSupervisedNet(1024), os.path.join(DEB_DIR, "v2_direct_5fold_fold{}.pkl"))),
    ]

    gt_sets = {
        "A1_only": m1_list,
        "A2_only": m2_list,
        "Consensus_Intersection": mi_list,
        "Union": mu_list,
    }

    model_scores_cache = {}
    multi_gt_results = {gname: {} for gname in gt_sets}
    ur_dmu_smoothing_by_gt = {}

    for mname, loader in model_specs:
        nets = loader()
        c12_sc = [expand_stride8_overlap(infer_seq(nets, cheat_feats[v]), int(cheat_meta[v]["frames_30fps"])) for v in vids]
        p15_sc = [expand_stride8_overlap(infer_seq(nets, f), int(r["frames_30fps"])) for r, f in pro_feats]
        model_scores_cache[mname] = (c12_sc, p15_sc)

        for gname, gmasks in gt_sets.items():
            multi_gt_results[gname][mname] = eval_gt_set(gmasks, c12_sc, p15_sc, thr=0.50)

        if mname == "UR_DMU_v2_seg16":
            # Gate-1 parity check against smoothing_ablation_results.json on A1_only
            a1_chk = multi_gt_results["A1_only"][mname]
            assert abs(a1_chk["tiou_27r_union"] - 27.22) < 0.02, a1_chk
            assert abs(a1_chk["pooled_roc_c12"] - 61.48) < 0.02, a1_chk
            assert abs(a1_chk["all_pos_baseline_tiou"] - 40.58) < 0.02, a1_chk
            assert abs(a1_chk["within_round_roc_mean"] - 42.93) < 0.02, a1_chk

            for gname, gmasks in gt_sets.items():
                sm_res = {}
                for tag, win_s, thr in [("raw_050", 0.0, 0.50), ("sm3_020", 3.0, 0.20), ("sm5_020", 5.0, 0.20)]:
                    wf = int(round(win_s * 30))
                    c_sm = [smooth_1d(x, wf) for x in c12_sc]
                    p_sm = [smooth_1d(x, wf) for x in p15_sc]
                    sm_res[tag] = eval_gt_set(gmasks, c_sm, p_sm, thr=thr)
                ur_dmu_smoothing_by_gt[gname] = sm_res

    for gname in ["A1_only", "A2_only", "Consensus_Intersection", "Union"]:
        ref = multi_gt_results[gname]["UR_DMU_v2_seg16"]
        print(
            f"\n--- GT = {gname} (Pos={ref['gt_pos_sec']:.1f}s / 667.8s, {ref['gt_pos_rounds']}/12R | "
            f"All-Pos Baseline: tIoU={ref['all_pos_baseline_tiou']:.2f}%, F1={ref['all_pos_baseline_f1']:.2f}%) ---"
        )
        for mname, _ in model_specs:
            r = multi_gt_results[gname][mname]
            print(
                f"  {mname:18s} | Raw@0.5 27R tIoU={r['tiou_27r_union']:5.2f}% (F1={r['f1_27r_union']:5.2f}%) | "
                f"Pooled12R ROC={r['pooled_roc_c12']:5.2f}% | 27R ROC={r['pooled_roc_comb_27r']:5.2f}% | "
                f"InRnd ROC={r['within_round_roc_mean']:5.2f}% ({r['within_round_lt50_count']}/{r['within_round_roc_n']}<50%)"
            )
        sm3 = ur_dmu_smoothing_by_gt[gname]["sm3_020"]
        sm5 = ur_dmu_smoothing_by_gt[gname]["sm5_020"]
        print(
            f"  [UR-DMU Exploratory] 3.0s@0.20: tIoU={sm3['tiou_27r_union']:5.2f}% (F1={sm3['f1_27r_union']:5.2f}%, ROC12={sm3['pooled_roc_c12']:5.2f}%) | "
            f"5.0s@0.20: tIoU={sm5['tiou_27r_union']:5.2f}% (F1={sm5['f1_27r_union']:5.2f}%, ROC12={sm5['pooled_roc_c12']:5.2f}%)"
        )

    # 3. Render crisp 12-round A1 vs A2 vs UR-DMU v2 visual comparison figure
    ur_c12_sc = model_scores_cache["UR_DMU_v2_seg16"][0]
    fig, axes = plt.subplots(4, 3, figsize=(19.5, 13.5), sharey=True)
    axes = axes.flatten()
    for idx, vid in enumerate(vids):
        ax = axes[idx]
        nf = int(cheat_meta[vid]["frames_30fps"])
        t = np.arange(nf) / 30.0
        m1 = m1_list[idx]
        m2 = m2_list[idx]
        sc = ur_c12_sc[idx]
        st = per_round_report[idx]

        # Top band: A1 GT (y=0.52..1.02, salmon), Bottom band: A2 GT (y=0.0..0.48, teal), Consensus overlap darker
        ax.fill_between(t, 0.52, 1.02, where=(m1 == 1), color="#e74c3c", alpha=0.22, step="post", label="Annotator 1 GT (top)")
        ax.fill_between(t, 0.00, 0.48, where=(m2 == 1), color="#16a085", alpha=0.26, step="post", label="Annotator 2 GT (bottom)")
        ax.plot(t, sc, color="#1f5aa6", lw=1.6, label="UR-DMU v2 Raw (5-Fold)")
        ax.axhline(0.50, color="#c0392b", ls=":", lw=0.9, alpha=0.7)
        ax.set_xlim(0, t[-1])
        ax.set_ylim(-0.03, 1.06)
        ax.grid(True, ls="--", alpha=0.25)

        grp = "Spinbot" if vid in SPINBOT_ROUNDS else "Wallhack"
        title_col = "#8e44ad" if st["status"] == "HighAgree" else ("#c0392b" if st["status"] == "A2_NoCheat" else "#1a5276")
        ax.set_title(
            f"{vid} [{grp}] ({t[-1]:.1f}s) | kappa={st['cohen_kappa']:.2f}, IoU={st['frame_iou_pct']:.0f}%\n"
            f"A1={st['a1_sec']:.0f}s vs A2={st['a2_sec']:.0f}s (Inter={st['inter_sec']:.0f}s)",
            fontsize=9.5,
            fontweight="bold",
            color=title_col,
        )
        if idx % 3 == 0:
            ax.set_ylabel("Score / GT Band", fontsize=9)
        if idx >= 9:
            ax.set_xlabel("Time (s)", fontsize=9)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=10.5, frameon=True, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle(
        f"Blind Two-Annotator Comparison (A1 vs A2, 12 Rounds / 667.8s): "
        f"Global Cohen's kappa = {global_30fps['cohen_kappa']:.4f} (Spinbot 3R = {spin_30fps['cohen_kappa']:.4f} vs Wallhack 9R = {wh_30fps['cohen_kappa']:.4f})",
        fontsize=13,
        fontweight="bold",
        y=0.992,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.935])
    fig.savefig(FIG_OUT, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"\nSaved figure: {FIG_OUT}")

    # 4. Save complete JSON report
    out_obj = {
        "description": "Blind two-annotator inter-rater agreement (Cohen's kappa) and multi-GT localization sensitivity across 6 v2 heads.",
        "sources": {
            "annotator_1": "continuous_eval_data/annotations/annotator_1.csv",
            "annotator_2": "continuous_eval_data/annotations/annotator_2.csv",
        },
        "inter_rater_agreement": {
            "global_12r_30fps": global_30fps,
            "global_12r_1fps": global_1fps,
            "spinbot_3r_30fps": spin_30fps,
            "wallhack_9r_30fps": wh_30fps,
            "both_positive_9r_30fps": both_pos_30fps,
            "wallhack_both_positive_6r_30fps": wh_both_pos_30fps,
            "per_round": per_round_report,
        },
        "multi_gt_localization_raw050_all_heads": multi_gt_results,
        "ur_dmu_smoothing_sensitivity_by_gt": ur_dmu_smoothing_by_gt,
    }
    out_p = os.path.join(REV_DIR, "exp18_interrater_kappa_and_loc.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2, ensure_ascii=False)
    print(f"Saved JSON:   {out_p}")


if __name__ == "__main__":
    main()
