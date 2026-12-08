"""
Step 15: Comprehensive Resolution of All Methodological & Statistical Audit Items:
  1. Train & evaluate RTFM (`v2_RTFM_seg16`) on `cs2_feat_8_ft1_hud_masked_v2` (same 5-fold + inner 20% val, 3,000 steps).
  2. Train & evaluate 5-Fold Supervised Direct I3D (`v2_Direct_I3D_5Fold_Max` & `v2_Direct_I3D_5Fold_Mean`) on the exact same
     5-fold training splits (3,000 steps, dense snippet supervision without MIL selection) so training data size is 100% matched.
  3. Construct exact `Stride=16` (0% overlap, `feat[::2]`) features from `cs2_feat_8_ft1_hud_masked_v2` and train
     `v2_UR_DMU_Stride16_seg16` (recording both inner Validation metrics and Test metrics for Stride=16 vs Stride=8 comparison).
  4. Recompute all confidence intervals and paired hypothesis tests using Match-Cluster Bootstrap (B=5,000, resampling 271 matches)
     and report sample standard deviation (`ddof=1`) across the 5 folds.
  5. Compute Out-of-Fold Validation-Selected High-Precision Match Threshold (replacing post-hoc Thr=0.66).
"""
import os
import json
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.utils.data as data
from sklearn.model_selection import GroupShuffleSplit

from model import WSAD
from train import AD_Loss, train
import utils
from options import init_args
from rev_exp1_strict_protocol import CS2_dataloader, evaluate_loader, compute_metrics, get_match_ids
from rev_step6_rtfm_mgfn_i3d_baselines import RTFMNet, RTFMLoss
from rev_step10_debiased_hud_pipeline import train_5fold_mil, cache_eval_tensors, DEB_DIR
from rev_step11_improve_hud_masked import compute_match_level_metrics

BASE_DIR = os.path.expandvars(r"$EXP_ROOT")
REV_DIR = os.path.join(BASE_DIR, "revision_results")
LIST_DIR = os.path.join(BASE_DIR, "list")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Speed optimization: cache deterministic 16-segment pooled training features per (path, num_segments)
_SEG_CACHE = {}
_orig_getitem = CS2_dataloader.__getitem__


def _fast_getitem(self, index):
    if self.mode == "Train":
        vid_info = self.vid_list[index][0]
        label = 0 if "Normal" in vid_info else 1
        key = (vid_info, self.num_segments)
        if key not in _SEG_CACHE:
            video_feature = CS2_dataloader.feature_cache[vid_info]
            new_feat = np.zeros((self.num_segments, video_feature.shape[1]), dtype=np.float32)
            r = np.linspace(0, len(video_feature), self.num_segments + 1, dtype=int)
            for i in range(self.num_segments):
                if r[i] != r[i + 1]:
                    new_feat[i, :] = np.mean(video_feature[r[i]:r[i + 1], :], 0)
                else:
                    new_feat[i:i + 1, :] = video_feature[r[i]:r[i] + 1, :]
            _SEG_CACHE[key] = new_feat
        return _SEG_CACHE[key], label
    return _orig_getitem(self, index)


CS2_dataloader.__getitem__ = _fast_getitem


class DenseSupervisedNet(nn.Module):
    """Frame/snippet-level supervised classifier trained on the exact same 5-fold splits without MIL selection."""
    def __init__(self, input_size=1024):
        super().__init__()
        self.flag = "Train"
        self.net = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        if len(x.size()) == 4:
            b, n, t, d = x.size()
            x = x.reshape(b * n, t, d)
        else:
            b, t, d = x.size()
            n = 1
        scores = self.net(x).squeeze(-1).reshape(b, n, t).mean(1)
        return {"frame": scores}


class DenseSupervisedLoss(nn.Module):
    """Standard supervised BCE loss applied to all snippets (mean over time) instead of top-k MIL."""
    def __init__(self):
        super().__init__()
        self.bce = nn.BCELoss()

    def forward(self, result, _label):
        _label = _label.float()
        scores = result["frame"]  # (B, T)
        loss = self.bce(scores.mean(dim=-1), _label)
        return loss, {"total_loss": loss}


def eval_cached_max_and_mean(net, cached_items):
    net.eval()
    net.flag = "Test"
    labels, max_scores, mean_scores, names = [], [], [], []
    with torch.inference_mode():
        for feat_g, lbl, name in cached_items:
            a_pred = net(feat_g)["frame"].mean(0)
            labels.append(lbl)
            max_scores.append(float(a_pred.max().item()))
            mean_scores.append(float(a_pred.mean().item()))
            names.append(name)
    return np.array(labels), np.array(max_scores), np.array(mean_scores), names


def train_5fold_dense_i3d(list_path, norm_splits, bot_splits, save_prefix="v2_direct_5fold"):
    args = init_args()
    lr_list = eval(args["lr"])
    num_iters = len(lr_list)
    norm_mids = get_match_ids(list_path, is_normal=True)
    bot_mids = get_match_ids(list_path, is_normal=False)

    fold_max_05, fold_mean_05 = [], []
    pl, ps_max, ps_mean, pn = [], [], [], []

    print(f"\n--- Training 5-Fold Supervised Direct I3D [{save_prefix}] on {list_path} (3,000 steps) ---", flush=True)
    for fidx in range(5):
        n_tv, n_te = norm_splits[fidx]
        b_tv, b_te = bot_splits[fidx]

        te_cached = cache_eval_tensors(data.DataLoader(
            data.ConcatDataset([
                CS2_dataloader("Test", 16, 1024, list_path, n_te, -1, True),
                CS2_dataloader("Test", 16, 1024, list_path, b_te, -1, False),
            ]),
            batch_size=1, shuffle=False,
        ))

        ckpt_p = os.path.join(DEB_DIR, f"{save_prefix}_fold{fidx}.pkl")
        net = DenseSupervisedNet(1024).to(device)
        if os.path.exists(ckpt_p):
            net.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True))
            print(f"  [Resume] Loaded {os.path.basename(ckpt_p)}", flush=True)
        else:
            gss_n = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args["seed"] + fidx)
            n_tr_sub, n_val_sub = next(gss_n.split(n_tv, groups=norm_mids[n_tv]))
            gss_b = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args["seed"] + fidx)
            b_tr_sub, b_val_sub = next(gss_b.split(b_tv, groups=bot_mids[b_tv]))

            utils.set_seed(args["seed"] + fidx)
            n_tr_loader = data.DataLoader(
                CS2_dataloader("Train", 16, 1024, list_path, n_tv[n_tr_sub], args["seed"] + fidx, True),
                batch_size=64, shuffle=True, drop_last=True,
            )
            b_tr_loader = data.DataLoader(
                CS2_dataloader("Train", 16, 1024, list_path, b_tv[b_tr_sub], args["seed"] + fidx, False),
                batch_size=64, shuffle=True, drop_last=True,
            )
            val_cached = cache_eval_tensors(data.DataLoader(
                data.ConcatDataset([
                    CS2_dataloader("Test", 16, 1024, list_path, n_tv[n_val_sub], -1, True),
                    CS2_dataloader("Test", 16, 1024, list_path, b_tv[b_val_sub], -1, False),
                ]),
                batch_size=1, shuffle=False,
            ))

            criterion = DenseSupervisedLoss()
            optimizer = torch.optim.Adam(net.parameters(), lr=lr_list[0], betas=(0.9, 0.999), weight_decay=0.00005)

            best_val_acc, best_val_f1, best_state = -1.0, -1.0, None
            for step in range(1, num_iters + 1):
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_list[step - 1]
                if (step - 1) % len(n_tr_loader) == 0:
                    n_iter = iter(n_tr_loader)
                if (step - 1) % len(b_tr_loader) == 0:
                    b_iter = iter(b_tr_loader)
                train(net, n_iter, b_iter, optimizer, criterion, step)
                if step % 50 == 0 and step > 5:
                    vy, _, vs_mean, _ = eval_cached_max_and_mean(net, val_cached)
                    vm = compute_metrics(vy, vs_mean, threshold=0.5)
                    if (vm["acc"] > best_val_acc) or (vm["acc"] == best_val_acc and vm["f1"] > best_val_f1):
                        best_val_acc = vm["acc"]
                        best_val_f1 = vm["f1"]
                        best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
            torch.save(best_state, ckpt_p)
            net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            del val_cached

        ty, ts_max, ts_mean, tnames = eval_cached_max_and_mean(net, te_cached)
        m_max = compute_metrics(ty, ts_max, threshold=0.5)
        m_mean = compute_metrics(ty, ts_mean, threshold=0.5)
        fold_max_05.append(m_max)
        fold_mean_05.append(m_mean)
        pl.extend(ty.tolist())
        ps_max.extend(ts_max.tolist())
        ps_mean.extend(ts_mean.tolist())
        pn.extend(tnames)
        del te_cached
        print(
            f"  Fold {fidx} | MaxPool Acc={m_max['acc']*100:.2f}% (FPR={m_max['fpr']*100:.2f}%, ROC={m_max['roc_auc']*100:.2f}%) "
            f"| MeanPool Acc={m_mean['acc']*100:.2f}% (FPR={m_mean['fpr']*100:.2f}%, ROC={m_mean['roc_auc']*100:.2f}%)",
            flush=True,
        )

    res_max = {"fold_05": fold_max_05, "pooled_labels": np.array(pl), "pooled_scores": np.array(ps_max), "pooled_names": pn}
    res_mean = {"fold_05": fold_mean_05, "pooled_labels": np.array(pl), "pooled_scores": np.array(ps_mean), "pooled_names": pn}
    return res_max, res_mean


def build_stride16_v2_features():
    """Create exact Stride=16 (0% window overlap, `feat[::2]`) features from `cs2_feat_8_ft1_hud_masked_v2`."""
    src_dir = os.path.join(BASE_DIR, "cs2_feat_8_ft1_hud_masked_v2")
    dst_dir = os.path.join(BASE_DIR, "cs2_feat_16_ft1_hud_masked_v2")
    for cdir in ["Normal_match", "Bot_match"]:
        os.makedirs(os.path.join(dst_dir, cdir), exist_ok=True)

    for cls, cdir in [("Normal", "Normal_match"), ("Bot", "Bot_match")]:
        with open(os.path.join(LIST_DIR, f"cs2_feat_8_ft1_hud_masked_v2_{cls}.list"), "r") as f:
            src_paths = [l.strip() for l in f if l.strip()]
        dst_lines = []
        for sp in src_paths:
            fname = os.path.basename(sp)
            dp = os.path.join(dst_dir, cdir, fname)
            dst_lines.append(f"{dp}\n")
            if not os.path.exists(dp):
                arr = np.load(sp)
                arr_s16 = arr[::2] if len(arr) > 1 else arr
                np.save(dp, arr_s16)
        with open(os.path.join(LIST_DIR, f"cs2_feat_16_ft1_hud_masked_v2_{cls}.list"), "w") as f:
            f.writelines(dst_lines)
    print("Built exact Stride=16 (0% overlap) v2 features.", flush=True)


def evaluate_val_metrics_for_saved_5fold(list_path, norm_splits, bot_splits, save_prefix, model_fn, train_seg=16):
    """Evaluate inner 20% Validation set metrics for a saved 5-fold model to provide leak-free selection evidence."""
    args = init_args()
    norm_mids = get_match_ids(list_path, is_normal=True)
    bot_mids = get_match_ids(list_path, is_normal=False)
    CS2_dataloader.feature_cache.clear()
    val_metrics = []
    for fidx in range(5):
        n_tv, _ = norm_splits[fidx]
        b_tv, _ = bot_splits[fidx]
        gss_n = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args["seed"] + fidx)
        _, n_val_sub = next(gss_n.split(n_tv, groups=norm_mids[n_tv]))
        gss_b = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args["seed"] + fidx)
        _, b_val_sub = next(gss_b.split(b_tv, groups=bot_mids[b_tv]))
        val_loader = data.DataLoader(
            data.ConcatDataset([
                CS2_dataloader("Test", train_seg, 1024, list_path, n_tv[n_val_sub], -1, True),
                CS2_dataloader("Test", train_seg, 1024, list_path, b_tv[b_val_sub], -1, False),
            ]),
            batch_size=1, shuffle=False,
        )
        net = model_fn().to(device)
        ckpt_p = os.path.join(DEB_DIR, f"{save_prefix}_fold{fidx}.pkl")
        net.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True))
        vy, vs, _ = evaluate_loader(net, val_loader)
        val_metrics.append(compute_metrics(vy, vs, threshold=0.5))
    return val_metrics


def match_cluster_bootstrap(labels, scores, names, threshold=0.5, n_boot=5000, seed=42):
    """Resample at the match level (271 clusters) rather than clip level."""
    rng = np.random.RandomState(seed)
    mids = np.array([nm.split("-")[0] for nm in names])
    uniq_mids = np.unique(mids)
    norm_mids = np.array([m for m in uniq_mids if m.startswith("Normal")])
    bot_mids = np.array([m for m in uniq_mids if not m.startswith("Normal")])
    mid_to_idx = {m: np.where(mids == m)[0] for m in uniq_mids}

    metrics_list = {"acc": [], "pre": [], "rec": [], "f1": [], "roc_auc": [], "pr_auc": [], "fpr": []}
    for _ in range(n_boot):
        s_norm = rng.choice(norm_mids, size=len(norm_mids), replace=True)
        s_bot = rng.choice(bot_mids, size=len(bot_mids), replace=True)
        idx = np.concatenate([np.concatenate([mid_to_idx[m] for m in s_norm]), np.concatenate([mid_to_idx[m] for m in s_bot])])
        m = compute_metrics(labels[idx], scores[idx], threshold)
        for k in metrics_list:
            metrics_list[k].append(m[k] * 100.0)
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in metrics_list.items()}


def paired_match_cluster_test(labels, scores_a, scores_b, names, threshold=0.5, n_boot=5000, seed=42):
    """Paired cluster bootstrap & match-level sign-flip permutation test between Model A and Model B."""
    rng = np.random.RandomState(seed)
    mids = np.array([nm.split("-")[0] for nm in names])
    uniq_mids = np.unique(mids)
    norm_mids = np.array([m for m in uniq_mids if m.startswith("Normal")])
    bot_mids = np.array([m for m in uniq_mids if not m.startswith("Normal")])
    mid_to_idx = {m: np.where(mids == m)[0] for m in uniq_mids}

    ma_obs = compute_metrics(labels, scores_a, threshold)
    mb_obs = compute_metrics(labels, scores_b, threshold)
    d_acc_obs = (ma_obs["acc"] - mb_obs["acc"]) * 100.0
    d_fpr_obs = (ma_obs["fpr"] - mb_obs["fpr"]) * 100.0
    d_roc_obs = (ma_obs["roc_auc"] - mb_obs["roc_auc"]) * 100.0

    d_accs, d_fprs, d_rocs = [], [], []
    for _ in range(n_boot):
        s_norm = rng.choice(norm_mids, size=len(norm_mids), replace=True)
        s_bot = rng.choice(bot_mids, size=len(bot_mids), replace=True)
        idx = np.concatenate([np.concatenate([mid_to_idx[m] for m in s_norm]), np.concatenate([mid_to_idx[m] for m in s_bot])])
        ma = compute_metrics(labels[idx], scores_a[idx], threshold)
        mb = compute_metrics(labels[idx], scores_b[idx], threshold)
        d_accs.append((ma["acc"] - mb["acc"]) * 100.0)
        d_fprs.append((ma["fpr"] - mb["fpr"]) * 100.0)
        d_rocs.append((ma["roc_auc"] - mb["roc_auc"]) * 100.0)

    # Cluster-level paired permutation p-value (swapping A and B predictions at the match level)
    perm_diffs_acc = []
    for _ in range(n_boot):
        sa_p = scores_a.copy()
        sb_p = scores_b.copy()
        for m in uniq_mids:
            if rng.rand() < 0.5:
                ix = mid_to_idx[m]
                sa_p[ix], sb_p[ix] = sb_p[ix].copy(), sa_p[ix].copy()
        pa_pred = (sa_p > threshold).astype(int)
        pb_pred = (sb_p > threshold).astype(int)
        perm_diffs_acc.append(((pa_pred == labels).mean() - (pb_pred == labels).mean()) * 100.0)
    p_acc = float(np.mean(np.abs(perm_diffs_acc) >= abs(d_acc_obs)))

    return {
        "d_acc_pct": float(d_acc_obs),
        "d_acc_ci95": [float(np.percentile(d_accs, 2.5)), float(np.percentile(d_accs, 97.5))],
        "p_cluster_perm_acc": p_acc,
        "d_fpr_pct": float(d_fpr_obs),
        "d_fpr_ci95": [float(np.percentile(d_fprs, 2.5)), float(np.percentile(d_fprs, 97.5))],
        "d_roc_pct": float(d_roc_obs),
        "d_roc_ci95": [float(np.percentile(d_rocs, 2.5)), float(np.percentile(d_rocs, 97.5))],
    }


def compute_oof_val_calibrated_match_threshold(model_res, gkf):
    """Select high-precision match threshold on the 4 training folds' OOF match scores and test on held-out fold."""
    names = model_res["pooled_names"]
    scores = model_res["pooled_scores"]
    labels = model_res["pooled_labels"]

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

    by_match = {}
    for nm, sc, lb in zip(names, scores, labels):
        mid = nm.split("-")[0]
        if mid not in by_match:
            by_match[mid] = {"label": int(lb), "scores": [], "fold": mid_to_fold[mid]}
        by_match[mid]["scores"].append(float(sc))

    mids = sorted(by_match.keys())
    m_labels = np.array([by_match[m]["label"] for m in mids])
    m_means = np.array([np.mean(by_match[m]["scores"]) for m in mids])
    m_folds = np.array([by_match[m]["fold"] for m in mids])

    oof_preds = np.zeros(len(mids), dtype=int)
    fold_thrs = []
    for fidx in range(5):
        tr_mask = (m_folds != fidx) & (m_labels == 0)
        te_mask = (m_folds == fidx)
        thr_f = float(np.max(m_means[tr_mask]) + 0.002)
        fold_thrs.append(thr_f)
        oof_preds[te_mask] = (m_means[te_mask] > thr_f).astype(int)

    tn = int(np.sum((m_labels == 0) & (oof_preds == 0)))
    fp = int(np.sum((m_labels == 0) & (oof_preds == 1)))
    fn = int(np.sum((m_labels == 1) & (oof_preds == 0)))
    tp = int(np.sum((m_labels == 1) & (oof_preds == 1)))
    return {
        "fold_thresholds": [round(t, 4) for t in fold_thrs],
        "acc_pct": float((tp + tn) / len(mids) * 100.0),
        "pre_pct": float(tp / max(1, tp + fp) * 100.0),
        "rec_pct": float(tp / max(1, tp + fn) * 100.0),
        "fpr_pct": float(fp / max(1, fp + tn) * 100.0),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def main():
    with open(os.path.join(BASE_DIR, "gkf_splits", "gkf_5fold_idx.pickle"), "rb") as f:
        gkf = pickle.load(f)
    norm_splits_cv = [(gkf["Normal"][i]["train_idx"], gkf["Normal"][i]["test_idx"]) for i in range(5)]
    bot_splits_cv = [(gkf["Bot"][i]["train_idx"], gkf["Bot"][i]["test_idx"]) for i in range(5)]

    out_b = os.path.join(REV_DIR, "exp11_phaseB_results.pickle")
    with open(out_b, "rb") as f:
        res_b = pickle.load(f)

    list_s8 = "cs2_feat_8_ft1_hud_masked_v2"

    # 1. Evaluate / Resume RTFM v2 (seg=16) on `cs2_feat_8_ft1_hud_masked_v2` (all 5 folds already saved!)
    if "v2_RTFM_seg16" not in res_b["models"]:
        CS2_dataloader.feature_cache.clear()
        _SEG_CACHE.clear()
        r_rtfm = train_5fold_mil(
            list_s8, norm_splits_cv, bot_splits_cv,
            lambda: RTFMNet(1024), lambda: RTFMLoss(16),
            train_seg=16, save_prefix="v2_rtfm_s16",
        )
        res_b["models"]["v2_RTFM_seg16"] = r_rtfm
        res_b["match_level"]["v2_RTFM_seg16"] = compute_match_level_metrics(r_rtfm)

    # 2. Train 5-Fold Supervised Direct I3D on `cs2_feat_8_ft1_hud_masked_v2` (both Max and Mean pooling)
    if "v2_Direct_I3D_5Fold_Max" not in res_b["models"]:
        CS2_dataloader.feature_cache.clear()
        _SEG_CACHE.clear()
        r_dmax, r_dmean = train_5fold_dense_i3d(list_s8, norm_splits_cv, bot_splits_cv, save_prefix="v2_direct_5fold")
        res_b["models"]["v2_Direct_I3D_5Fold_Max"] = r_dmax
        res_b["models"]["v2_Direct_I3D_5Fold_Mean"] = r_dmean
        res_b["match_level"]["v2_Direct_I3D_5Fold_Max"] = compute_match_level_metrics(r_dmax)
        res_b["match_level"]["v2_Direct_I3D_5Fold_Mean"] = compute_match_level_metrics(r_dmean)

    # 3. Build exact Stride=16 (0% overlap) v2 features & train `v2_UR_DMU_Stride16_seg16`
    build_stride16_v2_features()
    list_s16 = "cs2_feat_16_ft1_hud_masked_v2"
    if "v2_UR_DMU_Stride16_seg16" not in res_b["models"]:
        CS2_dataloader.feature_cache.clear()
        _SEG_CACHE.clear()
        r_s16 = train_5fold_mil(
            list_s16, norm_splits_cv, bot_splits_cv,
            lambda: WSAD(1024, "Train", 60, 60, 16), lambda: AD_Loss(16),
            train_seg=16, save_prefix="v2_ur_dmu_stride16_s16",
        )
        res_b["models"]["v2_UR_DMU_Stride16_seg16"] = r_s16
        res_b["match_level"]["v2_UR_DMU_Stride16_seg16"] = compute_match_level_metrics(r_s16)

    # Evaluate Inner Validation metrics for Stride=8 (`v2_ur_dmu_s16`) vs Stride=16 (`v2_ur_dmu_stride16_s16`)
    val_s8 = evaluate_val_metrics_for_saved_5fold(list_s8, norm_splits_cv, bot_splits_cv, "v2_ur_dmu_s16", lambda: WSAD(1024, "Test", 60, 60, 16))
    val_s16 = evaluate_val_metrics_for_saved_5fold(list_s16, norm_splits_cv, bot_splits_cv, "v2_ur_dmu_stride16_s16", lambda: WSAD(1024, "Test", 60, 60, 16))
    res_b["stride_val_comparison"] = {
        "Stride8_50pctOverlap_val": {
            "acc_mean": float(np.mean([m["acc"] * 100 for m in val_s8])),
            "acc_sd_sample": float(np.std([m["acc"] * 100 for m in val_s8], ddof=1)),
            "fpr_mean": float(np.mean([m["fpr"] * 100 for m in val_s8])),
            "roc_mean": float(np.mean([m["roc_auc"] * 100 for m in val_s8])),
        },
        "Stride16_0pctOverlap_val": {
            "acc_mean": float(np.mean([m["acc"] * 100 for m in val_s16])),
            "acc_sd_sample": float(np.std([m["acc"] * 100 for m in val_s16], ddof=1)),
            "fpr_mean": float(np.mean([m["fpr"] * 100 for m in val_s16])),
            "roc_mean": float(np.mean([m["roc_auc"] * 100 for m in val_s16])),
        },
    }

    # 4. Compute Match-Cluster Bootstrap (B=5,000), Sample SD (`ddof=1`), and Paired Cluster Tests
    print("\n--- Computing Match-Cluster Bootstrap (B=5,000) & Sample SD (ddof=1) ---", flush=True)
    audit_stats = {"models": {}, "disjoint": {}, "paired_vs_proposed": {}, "stride_val_comparison": res_b["stride_val_comparison"]}

    prop = res_b["models"]["v2_UR_DMU_seg16"]
    for mname, md in res_b["models"].items():
        f05 = md["fold_05"]
        c_ci = match_cluster_bootstrap(md["pooled_labels"], md["pooled_scores"], md["pooled_names"], threshold=0.5, n_boot=5000)
        md["cluster_ci_05"] = c_ci
        audit_stats["models"][mname] = {
            "n_clips": int(len(md["pooled_labels"])),
            "acc_mean": float(np.mean([m["acc"] * 100 for m in f05])),
            "acc_sd_sample": float(np.std([m["acc"] * 100 for m in f05], ddof=1)),
            "acc_sd_pop": float(np.std([m["acc"] * 100 for m in f05], ddof=0)),
            "acc_cluster_ci95": c_ci["acc"],
            "pre_mean": float(np.mean([m["pre"] * 100 for m in f05])),
            "rec_mean": float(np.mean([m["rec"] * 100 for m in f05])),
            "f1_mean": float(np.mean([m["f1"] * 100 for m in f05])),
            "f1_sd_sample": float(np.std([m["f1"] * 100 for m in f05], ddof=1)),
            "fpr_mean": float(np.mean([m["fpr"] * 100 for m in f05])),
            "fpr_sd_sample": float(np.std([m["fpr"] * 100 for m in f05], ddof=1)),
            "roc_mean": float(np.mean([m["roc_auc"] * 100 for m in f05])),
            "roc_sd_sample": float(np.std([m["roc_auc"] * 100 for m in f05], ddof=1)),
            "roc_cluster_ci95": c_ci["roc_auc"],
            "pr_mean": float(np.mean([m["pr_auc"] * 100 for m in f05])),
        }
        if mname != "v2_UR_DMU_seg16":
            ptest = paired_match_cluster_test(
                prop["pooled_labels"], prop["pooled_scores"], md["pooled_scores"], prop["pooled_names"], threshold=0.5, n_boot=5000
            )
            audit_stats["paired_vs_proposed"][mname] = ptest

    for dname, dd in res_b["disjoint"].items():
        f05 = dd["fold_05"]
        c_ci = match_cluster_bootstrap(dd["pooled_labels"], dd["pooled_scores"], dd["pooled_names"], threshold=0.5, n_boot=5000)
        dd["cluster_ci_05"] = c_ci
        audit_stats["disjoint"][dname] = {
            "n_clips": int(len(dd["pooled_labels"])),
            "acc_mean": float(np.mean([m["acc"] * 100 for m in f05])),
            "acc_sd_sample": float(np.std([m["acc"] * 100 for m in f05], ddof=1)),
            "acc_sd_pop": float(np.std([m["acc"] * 100 for m in f05], ddof=0)),
            "acc_cluster_ci95": c_ci["acc"],
            "pre_mean": float(np.mean([m["pre"] * 100 for m in f05])),
            "rec_mean": float(np.mean([m["rec"] * 100 for m in f05])),
            "f1_mean": float(np.mean([m["f1"] * 100 for m in f05])),
            "fpr_mean": float(np.mean([m["fpr"] * 100 for m in f05])),
            "roc_mean": float(np.mean([m["roc_auc"] * 100 for m in f05])),
            "roc_sd_sample": float(np.std([m["roc_auc"] * 100 for m in f05], ddof=1)),
            "pr_mean": float(np.mean([m["pr_auc"] * 100 for m in f05])),
        }

    p_exp10 = os.path.join(REV_DIR, "exp10_debiased_results.pickle")
    if os.path.exists(p_exp10):
        with open(p_exp10, "rb") as f:
            d10 = pickle.load(f)
        v1_ur = d10["models"]["hud_masked__UR_DMU"]
        audit_stats["paired_vs_proposed"]["Exp10_UR_DMU_v1"] = paired_match_cluster_test(
            prop["pooled_labels"], prop["pooled_scores"], v1_ur["pooled_scores"], prop["pooled_names"], threshold=0.5, n_boot=5000
        )

    # 5. Compute OOF Validation-Calibrated Match Threshold (no test peeking)
    audit_stats["match_level_proposed"] = {
        "mean_thr_050_fixed": res_b["match_level"]["v2_UR_DMU_seg16"]["mean_at_05"],
        "maj_vote_thr_050_fixed": res_b["match_level"]["v2_UR_DMU_seg16"]["frac_gt05_at_05"],
        "oof_val_calibrated_zero_fp": compute_oof_val_calibrated_match_threshold(prop, gkf),
    }

    with open(out_b, "wb") as f:
        pickle.dump(res_b, f)

    out_json = os.path.join(REV_DIR, "claude_audit_recomputed_stats.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(audit_stats, f, indent=2, ensure_ascii=False)

    print("\n================ FINAL RECOMPUTED AUDIT SUMMARY ================", flush=True)
    for k, v in audit_stats["models"].items():
        print(
            f"  {k:28s} | N={v['n_clips']} | Acc={v['acc_mean']:.2f}±{v['acc_sd_sample']:.2f}% "
            f"(Cluster 95% CI [{v['acc_cluster_ci95'][0]:.2f}, {v['acc_cluster_ci95'][1]:.2f}]) "
            f"| F1={v['f1_mean']:.2f}% | FPR={v['fpr_mean']:.2f}% | ROC={v['roc_mean']:.2f}%",
            flush=True,
        )
    print("\n--- Paired Match-Cluster Tests vs v2_UR_DMU_seg16 ---", flush=True)
    for k, pt in audit_stats["paired_vs_proposed"].items():
        print(
            f"  vs {k:25s} | dAcc={pt['d_acc_pct']:+5.2f}%p CI[{pt['d_acc_ci95'][0]:+5.2f}, {pt['d_acc_ci95'][1]:+5.2f}] "
            f"(cluster p={pt['p_cluster_perm_acc']:.4f}) | dFPR={pt['d_fpr_pct']:+5.2f}%p | dROC={pt['d_roc_pct']:+5.2f}%p",
            flush=True,
        )
    print("\n--- Stride Inner Validation Comparison (v2) ---", flush=True)
    print(" ", audit_stats["stride_val_comparison"], flush=True)
    print("\n--- OOF Val-Calibrated Match Threshold ---", flush=True)
    print(" ", audit_stats["match_level_proposed"]["oof_val_calibrated_zero_fp"], flush=True)


if __name__ == "__main__":
    main()
