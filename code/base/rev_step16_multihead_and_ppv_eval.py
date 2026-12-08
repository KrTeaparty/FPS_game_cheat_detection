"""
Step 16: Clean Multi-Head Benchmark (Internal Fold-Mean Iso-FPR, Cross-Fold OOF Match Calibration,
External Continuous 39R Apples-to-Apples & Official Stride-8 27R-Union Localization) +
Realistic Prevalence (Class Prior) Bayes PPV & Triage Workload Reduction Analysis.

Outputs:
  $EXP_ROOT\revision_results\multihead_and_ppv_summary.json
"""
import csv
import json
import os
import pickle
import sys
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

BASE_DIR = os.path.expandvars(r"$EXP_ROOT")
sys.path.insert(0, BASE_DIR)

from rev_exp2_baselines import BaselineTransformerNoDMU
from rev_step6_rtfm_mgfn_i3d_baselines import MGFNNet, RTFMNet
from rev_step8_continuous_annotation_helper import intervals_to_mask
from rev_step12_pro_hltv_eval import load_5fold_wsad
from rev_step15_fix_claude_audit import (
    DenseSupervisedNet,
    LIST_DIR,
    compute_oof_val_calibrated_match_threshold,
)

REV_DIR = os.path.join(BASE_DIR, "revision_results")
DEB_DIR = os.path.join(REV_DIR, "debiased_models")
CONT_DIR = os.path.join(BASE_DIR, "continuous_eval_data")
CONT_RES = os.path.join(CONT_DIR, "results")
ANN_CSV = os.path.join(CONT_DIR, "annotations", "annotator_1.csv")
OUT_JSON = os.path.join(REV_DIR, "multihead_and_ppv_summary.json")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def recall_at_fpr(y_true, y_score, max_fpr):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    idx = np.where(fpr <= max_fpr + 1e-12)[0]
    return float(tpr[idx[-1]]) if len(idx) else 0.0


def build_mid_to_fold(gkf):
    with open(os.path.join(LIST_DIR, "cs2_feat_8_ft1_hud_masked_v2_Normal.list"), "r") as f:
        n_names = [os.path.basename(l.strip()).replace(".npy", "") for l in f if l.strip()]
    with open(os.path.join(LIST_DIR, "cs2_feat_8_ft1_hud_masked_v2_Bot.list"), "r") as f:
        b_names = [os.path.basename(l.strip()).replace(".npy", "") for l in f if l.strip()]
    mid_to_fold = {}
    for fidx in range(5):
        for i in gkf["Normal"][fidx]["test_idx"]:
            mid_to_fold[n_names[i].split("-")[0]] = fidx
        for i in gkf["Bot"][fidx]["test_idx"]:
            mid_to_fold[b_names[i].split("-")[0]] = fidx
    return mid_to_fold


def run_part1_internal(d11, gkf):
    print("=" * 105)
    print("PART 1: INTERNAL 5-FOLD ISO-FPR RECALL (FOLD-MEAN vs POOLED) & MATCH-LEVEL (N=271)")
    print("=" * 105)
    mid_to_fold = build_mid_to_fold(gkf)
    models = [
        "v2_UR_DMU_seg16",
        "v2_MGFN_seg16",
        "v2_Transformer_seg16",
        "v2_RTFM_seg16",
        "v2_UR_DMU_seg1",
        "v2_Direct_I3D_5Fold_Mean",
        "v2_Direct_I3D_5Fold_Max",
        "v2_UR_DMU_Stride16_seg16",
    ]

    part1 = {"models": {}, "paired_match_vs_proposed": {}}
    match_preds = {}
    match_labels_ref = None

    print(
        f"{'Model':26s} | {'FM@5%FPR':>9s} {'FM@10%FPR':>10s} | {'Pool@5%':>8s} {'Pool@10%':>9s} | "
        f"{'M.Acc':>6s} {'M.FPR':>6s} {'M.ROC':>6s} | {'OOF M.Acc':>9s} {'OOF FPR':>7s} {'OOF Rec':>7s}"
    )
    print("-" * 118)

    for m in models:
        r = d11["models"][m]
        y_all = np.asarray(r["pooled_labels"], dtype=int)
        s_all = np.asarray(r["pooled_scores"], dtype=float)
        names = r["pooled_names"]
        folds = np.array([mid_to_fold[os.path.basename(nm).split("-")[0]] for nm in names], dtype=int)

        f_rec5, f_rec10 = [], []
        for fidx in range(5):
            mask = folds == fidx
            f_rec5.append(recall_at_fpr(y_all[mask], s_all[mask], 0.05) * 100.0)
            f_rec10.append(recall_at_fpr(y_all[mask], s_all[mask], 0.10) * 100.0)

        fm5_mean = float(np.mean(f_rec5))
        fm5_sd = float(np.std(f_rec5, ddof=1))
        fm10_mean = float(np.mean(f_rec10))
        fm10_sd = float(np.std(f_rec10, ddof=1))
        p5 = recall_at_fpr(y_all, s_all, 0.05) * 100.0
        p10 = recall_at_fpr(y_all, s_all, 0.10) * 100.0

        # Match aggregation (N=271)
        by_m = defaultdict(list)
        lbl_m = {}
        for nm, y, s in zip(names, y_all, s_all):
            mid = os.path.basename(nm).split("-")[0]
            by_m[mid].append(float(s))
            lbl_m[mid] = int(y)
        mids = sorted(by_m.keys())
        my = np.array([lbl_m[k] for k in mids], dtype=int)
        ms = np.array([float(np.mean(by_m[k])) for k in mids], dtype=float)
        mp = (ms > 0.5).astype(int)
        match_preds[m] = mp
        if match_labels_ref is None:
            match_labels_ref = my

        m_acc = float((mp == my).mean() * 100.0)
        fp = int(((mp == 1) & (my == 0)).sum())
        tp = int(((mp == 1) & (my == 1)).sum())
        n_neg = int((my == 0).sum())
        n_pos = int((my == 1).sum())
        m_fpr = float(fp / n_neg * 100.0)
        m_rec = float(tp / n_pos * 100.0)
        m_roc = float(roc_auc_score(my, ms) * 100.0)
        m_pr = float(average_precision_score(my, ms) * 100.0)

        oof_cal = compute_oof_val_calibrated_match_threshold(r, gkf)

        part1["models"][m] = {
            "fold_mean_rec_at_5fpr": round(fm5_mean, 2),
            "fold_sd_rec_at_5fpr": round(fm5_sd, 2),
            "fold_mean_rec_at_10fpr": round(fm10_mean, 2),
            "fold_sd_rec_at_10fpr": round(fm10_sd, 2),
            "per_fold_rec_at_5fpr": [round(x, 2) for x in f_rec5],
            "per_fold_rec_at_10fpr": [round(x, 2) for x in f_rec10],
            "pooled_rec_at_5fpr": round(p5, 2),
            "pooled_rec_at_10fpr": round(p10, 2),
            "match_acc_050": round(m_acc, 2),
            "match_fpr_050": round(m_fpr, 2),
            "match_rec_050": round(m_rec, 2),
            "match_fp_050": fp,
            "match_tp_050": tp,
            "match_n_neg": n_neg,
            "match_n_pos": n_pos,
            "match_roc_auc": round(m_roc, 2),
            "match_pr_auc": round(m_pr, 2),
            "cross_fold_oof_match": {
                "acc_pct": round(oof_cal["acc_pct"], 2),
                "pre_pct": round(oof_cal["pre_pct"], 2),
                "rec_pct": round(oof_cal["rec_pct"], 2),
                "fpr_pct": round(oof_cal["fpr_pct"], 2),
                "fp": oof_cal["fp"],
                "fn": oof_cal["fn"],
                "fold_thresholds": oof_cal["fold_thresholds"],
            },
        }
        print(
            f"{m:26s} | {fm5_mean:5.2f}±{fm5_sd:3.1f}% {fm10_mean:5.2f}±{fm10_sd:3.1f}% | "
            f"{p5:7.2f}% {p10:8.2f}% | "
            f"{m_acc:5.2f}% {m_fpr:5.2f}% {m_roc:5.2f}% | "
            f"{oof_cal['acc_pct']:8.2f}% {oof_cal['fpr_pct']:6.2f}% {oof_cal['rec_pct']:6.2f}%"
        )

    # Paired match-level permutation test (B=10,000, Phipson-Smyth (c+1)/(B+1))
    print("\n--- Paired Match-Level Acc @0.50 vs v2_UR_DMU_seg16 (N=271, B=10,000) ---")
    p_corr = (match_preds["v2_UR_DMU_seg16"] == match_labels_ref).astype(int)
    rng = np.random.default_rng(42)
    B = 10000
    for m in models[1:]:
        o_corr = (match_preds[m] == match_labels_ref).astype(int)
        diff = p_corr - o_corr
        wins = int((diff == 1).sum())
        loses = int((diff == -1).sum())
        obs = float(diff.mean())
        signs = rng.choice([-1, 1], size=(B, len(diff)))
        perm_diffs = (signs * diff[None, :]).mean(axis=1)
        cnt = int((np.abs(perm_diffs) >= abs(obs) - 1e-12).sum())
        p_ps = (cnt + 1) / (B + 1)
        part1["paired_match_vs_proposed"][m] = {
            "d_match_acc_pct": round(obs * 100.0, 2),
            "ur_dmu_wins": wins,
            "ur_dmu_loses": loses,
            "perm_count": cnt,
            "B": B,
            "p_value_ps": round(p_ps, 6),
        }
        p_str = f"<{1/(B+1):.5f}" if cnt == 0 else f"{p_ps:.4f}"
        print(f"  vs {m:26s}: dMatchAcc={obs*100:+6.2f}%p (W={wins:2d}, L={loses:2d}) | p_PS={p_str}")

    return part1


def load_5fold_generic(ctor, ckpt_fmt):
    nets = []
    for k in range(5):
        net = ctor().to(device)
        net.load_state_dict(torch.load(ckpt_fmt.format(k), map_location=device, weights_only=True))
        net.eval()
        if hasattr(net, "flag"):
            net.flag = "Test"
        nets.append(net)
    return nets


def infer_seq(nets, feat_np):
    feat_t = torch.from_numpy(feat_np).to(device, dtype=torch.float32)
    with torch.inference_mode():
        preds = []
        for net in nets:
            out = net(feat_t.unsqueeze(0))["frame"]
            arr = out.squeeze(0).cpu().numpy() if out.ndim == 2 else out.reshape(-1).cpu().numpy()
            preds.append(arr)
    return np.mean(preds, axis=0)


def expand_stride8_overlap(seq_scores, nf):
    """Exact stride-8 16-frame overlap-average upsampling matching eval_continuous_localization_tiou.py."""
    sf = np.zeros(nf, dtype=np.float32)
    scnt = np.zeros(nf, dtype=np.float32)
    for k, sc in enumerate(seq_scores):
        f0, f1 = k * 8, min(nf, k * 8 + 16)
        sf[f0:f1] += sc
        scnt[f0:f1] += 1.0
    return sf / np.maximum(1.0, scnt)


def infer_4s_clips(nets, feat_np, pool_mode="max"):
    clip_len_segs = 15
    c_starts = list(range(0, max(1, len(feat_np) - clip_len_segs + 1), clip_len_segs))
    scores = []
    for ci, s0 in enumerate(c_starts):
        sub_np = feat_np[s0:s0 + clip_len_segs]
        if len(sub_np) < 8 and ci > 0:
            continue
        sub_t = torch.from_numpy(sub_np).to(device, dtype=torch.float32)
        with torch.inference_mode():
            f_vals = []
            for net in nets:
                a = net(sub_t.unsqueeze(0))["frame"].mean(0)
                v = float(a.mean().item()) if pool_mode == "mean" else float(a.max().item())
                f_vals.append(v)
        scores.append(float(np.mean(f_vals)))
    return scores


def run_part2_external():
    print("\n" + "=" * 115)
    print("PART 2: EXTERNAL CONTINUOUS 39 ROUNDS (PRO 15R + CHEAT 24R) & OFFICIAL STRIDE-8 27R-UNION LOCALIZATION")
    print("=" * 115)

    pro_meta = json.load(open(os.path.join(CONT_RES, "pro_metadata.json"), encoding="utf-8"))
    cheat_meta = json.load(open(os.path.join(CONT_RES, "cheat_metadata_all24.json"), encoding="utf-8"))
    pro_feats_dir = os.path.join(CONT_RES, "pro_feats_v2")
    cheat_feats_dir = os.path.join(CONT_RES, "cheat_feats_v2")

    by_vid = defaultdict(list)
    with open(ANN_CSV, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            vf = row["video_file"].strip()
            if vf:
                by_vid[os.path.splitext(vf)[0]].append((float(row["start_sec"]), float(row["end_sec"])))

    pro_items = [(r, np.load(os.path.join(pro_feats_dir, f"{r['id']}.npy"))) for r in pro_meta]
    cheat_items = [(r, np.load(os.path.join(cheat_feats_dir, f"{r['id']}.npy"))) for r in cheat_meta]

    model_specs = [
        ("UR_DMU_v2_seg16", lambda: load_5fold_wsad(os.path.join(DEB_DIR, "v2_ur_dmu_s16_fold{}.pkl")), "max"),
        ("MGFN_v2_seg16", lambda: load_5fold_generic(lambda: MGFNNet(1024), os.path.join(DEB_DIR, "v2_mgfn_s16_fold{}.pkl")), "max"),
        ("TransMIL_v2_seg16", lambda: load_5fold_generic(lambda: BaselineTransformerNoDMU(1024), os.path.join(DEB_DIR, "v2_trans_s16_fold{}.pkl")), "max"),
        ("RTFM_v2_seg16", lambda: load_5fold_generic(lambda: RTFMNet(1024), os.path.join(DEB_DIR, "v2_rtfm_s16_fold{}.pkl")), "max"),
        ("Direct_5Fold_Mean", lambda: load_5fold_generic(lambda: DenseSupervisedNet(1024), os.path.join(DEB_DIR, "v2_direct_5fold_fold{}.pkl")), "mean"),
        ("Direct_5Fold_Max", lambda: load_5fold_generic(lambda: DenseSupervisedNet(1024), os.path.join(DEB_DIR, "v2_direct_5fold_fold{}.pkl")), "max"),
    ]

    part2 = {"models": {}}

    print(
        f"{'Model':18s} | {'Pro4sFPR':>8s} {'FP/hr':>5s} {'ProSeqMx':>8s} {'ProSeqMn':>8s} {'ProSeg>5':>8s} | "
        f"{'Cht4sHit':>8s} {'Cht24R':>6s} | {'4sROC':>6s} {'RndROC':>6s} {'SqMxROC':>7s} {'SqMnROC':>7s}"
    )
    print("-" * 116)

    loc_rows = []
    for mname, loader, clip_pool in model_specs:
        nets = loader()
        pro_4s, pro_rnd_means, pro_seq_maxs, pro_seq_means = [], [], [], []
        pro_tot_sec = 0.0
        pro_maj_gt05, pro_seq_max_gt05, pro_seq_mean_gt05 = 0, 0, 0
        pro_seq_map = {}

        for r, feat in pro_items:
            pro_tot_sec += r["dur_sec"]
            seq = infer_seq(nets, feat)
            clips = infer_4s_clips(nets, feat, pool_mode=clip_pool)
            pro_seq_map[r["id"]] = (r, seq)
            pro_4s.extend(clips)
            pro_rnd_means.append(float(np.mean(clips)))
            pro_seq_maxs.append(float(seq.max()))
            pro_seq_means.append(float(seq.mean()))
            if sum(c > 0.5 for c in clips) > len(clips) / 2.0:
                pro_maj_gt05 += 1
            if float(seq.max()) > 0.5:
                pro_seq_max_gt05 += 1
            if float(seq.mean()) > 0.5:
                pro_seq_mean_gt05 += 1

        cht_4s, cht_rnd_means, cht_seq_maxs, cht_seq_means = [], [], [], []
        m1_4s, m2_4s, m2_wh_4s, m2_sp_4s = [], [], [], []
        cht_any_gt05, cht_seq_max_gt05, cht_seq_mean_gt05 = 0, 0, 0
        cht_seq_map = {}

        for r, feat in cheat_items:
            seq = infer_seq(nets, feat)
            clips = infer_4s_clips(nets, feat, pool_mode=clip_pool)
            cht_seq_map[r["id"]] = (r, seq)
            cht_4s.extend(clips)
            cht_rnd_means.append(float(np.mean(clips)))
            cht_seq_maxs.append(float(seq.max()))
            cht_seq_means.append(float(seq.mean()))
            if r["match"] == "M1_Cancelled":
                m1_4s.extend(clips)
            else:
                m2_4s.extend(clips)
                if "Spinbot" in r["style"]:
                    m2_sp_4s.extend(clips)
                else:
                    m2_wh_4s.extend(clips)
            if any(c > 0.5 for c in clips):
                cht_any_gt05 += 1
            if float(seq.max()) > 0.5:
                cht_seq_max_gt05 += 1
            if float(seq.mean()) > 0.5:
                cht_seq_mean_gt05 += 1

        pro_hrs = pro_tot_sec / 3600.0
        pro_fp = int(sum(c > 0.5 for c in pro_4s))
        pro_fpr = pro_fp / len(pro_4s) * 100.0
        pro_fphr = pro_fp / pro_hrs
        cht_hit = sum(c > 0.5 for c in cht_4s) / len(cht_4s) * 100.0

        y_4s = np.array([0] * len(pro_4s) + [1] * len(cht_4s))
        s_4s = np.array(pro_4s + cht_4s)
        roc_4s = float(roc_auc_score(y_4s, s_4s) * 100.0)
        rec_at_2fpr = recall_at_fpr(y_4s, s_4s, 0.02) * 100.0

        y_rnd = np.array([0] * len(pro_rnd_means) + [1] * len(cht_rnd_means))
        roc_rnd = float(roc_auc_score(y_rnd, np.array(pro_rnd_means + cht_rnd_means)) * 100.0)
        roc_seq_max = float(roc_auc_score(y_rnd, np.array(pro_seq_maxs + cht_seq_maxs)) * 100.0)
        roc_seq_mean = float(roc_auc_score(y_rnd, np.array(pro_seq_means + cht_seq_means)) * 100.0)

        pro_seg_gt05 = sum(int((seq > 0.5).sum()) for _, seq in pro_seq_map.values())
        pro_seg_tot = sum(len(seq) for _, seq in pro_seq_map.values())
        pro_seg_fpr = pro_seg_gt05 / pro_seg_tot * 100.0

        # Exact official stride-8 frame-level localization (12 Cheat + 15 Pro = 27R Union)
        c12_gt, c12_sc, within_rocs = [], [], []
        for vid in sorted(by_vid.keys()):
            r, seq = cht_seq_map[vid]
            nf = int(r["frames_30fps"])
            gt_m = intervals_to_mask(by_vid[vid], nf, 30.0)
            sc_f = expand_stride8_overlap(seq, nf)
            c12_gt.append(gt_m)
            c12_sc.append(sc_f)
            if 0 < gt_m.sum() < len(gt_m):
                within_rocs.append(float(roc_auc_score(gt_m, sc_f) * 100.0))

        p15_gt, p15_sc = [], []
        for r, _ in pro_items:
            _, seq = pro_seq_map[r["id"]]
            nf = int(r["frames_30fps"])
            p15_gt.append(np.zeros(nf, dtype=int))
            p15_sc.append(expand_stride8_overlap(seq, nf))

        cat_c12_gt = np.concatenate(c12_gt)
        cat_c12_sc = np.concatenate(c12_sc)
        cat_27_gt = np.concatenate(c12_gt + p15_gt)
        cat_27_sc = np.concatenate(c12_sc + p15_sc)

        roc_c12 = float(roc_auc_score(cat_c12_gt, cat_c12_sc) * 100.0)
        roc_comb = float(roc_auc_score(cat_27_gt, cat_27_sc) * 100.0)
        in_rnd_mean = float(np.mean(within_rocs))
        n_lt50 = int(sum(x < 50.0 for x in within_rocs))

        # 12R Cheat-only Raw @0.50 tIoU & F1
        pr_c12 = (cat_c12_sc >= 0.5).astype(int)
        i12 = int(((pr_c12 == 1) & (cat_c12_gt == 1)).sum())
        u12 = int(((pr_c12 == 1) | (cat_c12_gt == 1)).sum())
        tiou_c12 = i12 / u12 * 100.0 if u12 else 0.0
        f1_c12 = float(f1_score(cat_c12_gt, pr_c12, zero_division=0) * 100.0)

        # 27R Union (12 Cheat + 15 Pro) Raw @0.50 tIoU & F1 (penalizes Pro frame FPs!)
        pr_27 = (cat_27_sc >= 0.5).astype(int)
        i27 = int(((pr_27 == 1) & (cat_27_gt == 1)).sum())
        u27 = int(((pr_27 == 1) | (cat_27_gt == 1)).sum())
        tiou_27 = i27 / u27 * 100.0 if u27 else 0.0
        f1_27 = float(f1_score(cat_27_gt, pr_27, zero_division=0) * 100.0)

        pro_frame_fp = int((np.concatenate(p15_sc) >= 0.5).sum())
        pro_frame_tot = int(len(np.concatenate(p15_sc)))
        pro_frame_fpr = pro_frame_fp / pro_frame_tot * 100.0

        print(
            f"{mname:18s} | {pro_fpr:7.2f}% {pro_fphr:5.1f} {pro_seq_max_gt05:4d}/15  {pro_seq_mean_gt05:4d}/15  {pro_seg_fpr:7.2f}% | "
            f"{cht_hit:7.1f}% {cht_any_gt05:2d}/24  | {roc_4s:5.2f}% {roc_rnd:5.2f}% {roc_seq_max:6.2f}% {roc_seq_mean:6.2f}%"
        )

        entry = {
            "clip_pool_mode": clip_pool,
            "pro_4s_weighted_mean": round(float(np.mean(pro_4s)), 4),
            "pro_4s_unweighted_round_mean": round(float(np.mean(pro_rnd_means)), 4),
            "pro_4s_fp": pro_fp,
            "pro_4s_total": len(pro_4s),
            "pro_4s_fpr_pct": round(pro_fpr, 2),
            "pro_4s_fp_per_hr": round(pro_fphr, 1),
            "pro_maj_fp_rounds": pro_maj_gt05,
            "pro_seq_max_gt05_rounds": pro_seq_max_gt05,
            "pro_seq_mean_gt05_rounds": pro_seq_mean_gt05,
            "pro_seg_gt05_pct": round(pro_seg_fpr, 2),
            "pro_frame_gt05_pct": round(pro_frame_fpr, 2),
            "cheat_4s_hit_pct": round(cht_hit, 1),
            "cheat_rounds_any_clip_gt05": cht_any_gt05,
            "cheat_seq_max_gt05_rounds": cht_seq_max_gt05,
            "cheat_seq_mean_gt05_rounds": cht_seq_mean_gt05,
            "cheat_m1_4s_mean": round(float(np.mean(m1_4s)), 4),
            "cheat_m2_4s_mean": round(float(np.mean(m2_4s)), 4),
            "cheat_m2_wh_4s_mean": round(float(np.mean(m2_wh_4s)), 4),
            "cheat_m2_spin_4s_mean": round(float(np.mean(m2_sp_4s)), 4),
            "ext_4s_roc_auc": round(roc_4s, 2),
            "ext_4s_rec_at_2fpr": round(rec_at_2fpr, 1),
            "ext_round_4s_mean_roc_auc": round(roc_rnd, 2),
            "ext_seq_max_roc_auc": round(roc_seq_max, 2),
            "ext_seq_mean_roc_auc": round(roc_seq_mean, 2),
            "loc_pooled_roc_c12": round(roc_c12, 2),
            "loc_pooled_roc_comb_27r": round(roc_comb, 2),
            "loc_within_round_raw_roc_mean": round(in_rnd_mean, 2),
            "loc_within_round_lt50_count": n_lt50,
            "loc_raw050_tiou_c12": round(tiou_c12, 2),
            "loc_raw050_f1_c12": round(f1_c12, 2),
            "loc_raw050_tiou_27r_union": round(tiou_27, 2),
            "loc_raw050_f1_27r_union": round(f1_27, 2),
        }
        part2["models"][mname] = entry
        loc_rows.append((mname, roc_c12, in_rnd_mean, n_lt50, tiou_c12, tiou_27, f1_27, pro_frame_fpr))

    # Gate 1 parity assertion against official UR-DMU localization results!
    u = part2["models"]["UR_DMU_v2_seg16"]
    assert abs(u["loc_pooled_roc_c12"] - 61.48) < 0.02, f"Mismatch roc_c12: {u['loc_pooled_roc_c12']}"
    assert abs(u["loc_pooled_roc_comb_27r"] - 87.39) < 0.02, f"Mismatch roc_comb: {u['loc_pooled_roc_comb_27r']}"
    assert abs(u["loc_raw050_tiou_27r_union"] - 27.22) < 0.02, f"Mismatch tIoU: {u['loc_raw050_tiou_27r_union']}"
    assert abs(u["loc_within_round_raw_roc_mean"] - 42.93) < 0.02, f"Mismatch within-round ROC: {u['loc_within_round_raw_roc_mean']}"
    assert u["loc_within_round_lt50_count"] == 7, f"Mismatch <50 count: {u['loc_within_round_lt50_count']}"

    print("\n--- Official Stride-8 Frame Localization: 12R Cheat-Only vs 27R Union (All-Positive Baseline = 40.58% / F1 57.73%) ---")
    print(f"{'Model':18s} | {'PoolROC12':>9s} {'InRndROC':>8s} {'<50%':>5s} | {'C12 tIoU':>8s} {'27R tIoU':>8s} {'27R F1':>7s} {'ProFrmFP':>8s}")
    print("-" * 88)
    for row in loc_rows:
        print(f"{row[0]:18s} | {row[1]:8.2f}% {row[2]:7.2f}% {row[3]:2d}/12 | {row[4]:7.2f}% {row[5]:7.2f}% {row[6]:6.2f}% {row[7]:7.2f}%")

    return part2


def run_part3_bayes_ppv(part1, audit_stats):
    print("\n" + "=" * 105)
    print("PART 3: REALISTIC PREVALENCE (CLASS PRIOR) BAYES PPV & TRIAGE WORKLOAD REDUCTION")
    print("=" * 105)

    # Exact verified operating points for v2_UR_DMU_seg16
    clip_rec = audit_stats["models"]["v2_UR_DMU_seg16"]["rec_mean"] / 100.0
    clip_fpr = audit_stats["models"]["v2_UR_DMU_seg16"]["fpr_mean"] / 100.0
    m05_rec = 134.0 / 134.0
    m05_fpr = 4.0 / 137.0
    oof = part1["models"]["v2_UR_DMU_seg16"]["cross_fold_oof_match"]
    moof_rec = (134.0 - oof["fn"]) / 134.0
    moof_fpr = oof["fp"] / 137.0

    regimes = [
        ("Clip_Fixed_0.50", "Clip-Level Fixed Thr=0.50", clip_rec, clip_fpr),
        ("Match_Fixed_0.50", "Match-Level Fixed Thr=0.50 (4/137 FP)", m05_rec, m05_fpr),
        ("Match_CrossFold_OOF", "Match-Level Cross-Fold OOF (1/137 FP)", moof_rec, moof_fpr),
    ]
    prevalences = [0.01, 0.02, 0.05, 0.10]
    part3 = {"prevalences_pct": [int(p * 100) for p in prevalences], "regimes": {}}

    print(f"{'Operating Point':38s} | {'Prev':>5s} | {'PPV':>7s} | {'Flagged':>7s} | {'WorkloadRed':>11s} | {'FP / 1000':>9s}")
    print("-" * 92)
    for key, label, rec, fpr in regimes:
        rows = []
        for pi in prevalences:
            tp_rate = pi * rec
            fp_rate = (1.0 - pi) * fpr
            flag = tp_rate + fp_rate
            ppv = tp_rate / flag if flag > 0 else 0.0
            rows.append({
                "prevalence_pct": int(round(pi * 100)),
                "ppv_pct": round(ppv * 100.0, 2),
                "flagged_rate_pct": round(flag * 100.0, 2),
                "workload_reduction_pct": round((1.0 - flag) * 100.0, 2),
                "expected_fp_per_1000": round(fp_rate * 1000.0, 1),
                "expected_tp_per_1000": round(tp_rate * 1000.0, 1),
            })
            print(
                f"{label:38s} | {pi*100:4.0f}% | {ppv*100:6.2f}% | {flag*100:6.2f}% | "
                f"{(1-flag)*100:10.2f}% | {fp_rate*1000:9.1f}"
            )
        part3["regimes"][key] = {
            "label": label,
            "recall_pct": round(rec * 100.0, 2),
            "fpr_pct": round(fpr * 100.0, 2),
            "by_prevalence": rows,
        }
        print("-" * 92)

    return part3


def main():
    with open(os.path.join(BASE_DIR, "gkf_splits", "gkf_5fold_idx.pickle"), "rb") as f:
        gkf = pickle.load(f)
    with open(os.path.join(REV_DIR, "exp11_phaseB_results.pickle"), "rb") as f:
        d11 = pickle.load(f)
    with open(os.path.join(REV_DIR, "claude_audit_recomputed_stats.json"), encoding="utf-8") as f:
        audit_stats = json.load(f)

    part1 = run_part1_internal(d11, gkf)
    part2 = run_part2_external()
    part3 = run_part3_bayes_ppv(part1, audit_stats)

    summary = {
        "description": "Clean multi-head benchmark (Fold-Mean iso-FPR, Cross-Fold OOF match calibration, external 39R apples-to-apples & official stride-8 27R-union localization) and Bayes PPV triage analysis.",
        "all_positive_baseline_12r": {"tiou_pct": 40.58, "frame_f1_pct": 57.73},
        "part1_internal_5fold": part1,
        "part2_external_39r": part2,
        "part3_bayes_ppv_triage": part3,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n[SAVED] {OUT_JSON} ({os.path.getsize(OUT_JSON)} bytes) | ALL GATE-1 ASSERTIONS PASSED.")


if __name__ == "__main__":
    main()
