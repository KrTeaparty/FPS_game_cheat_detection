"""
Step 7b Diagnostic: Pinpoints why Step 7 `hud_only` achieved 98.30% Acc (99.51% ROC)
while `hud_masked` dropped to 59.53% Acc (53.12% ROC).

Modes:
  1. --visual-only : Renders side-by-side 1080p sample grids of Normal vs Bot clips
     (both `finetuning_data` and Fold 4 test clips) with HUD_BOXES_NORM overlaid,
     plus 224x224 `hud_masked` / `hud_only` visualizations for manual inspection.
  2. --fold 4 : Runs Fold 4 unseen test ablation across:
     - clean
     - hud_masked_zero (original zero-fill)
     - hud_masked_mean (gray/mean-fill to isolate OOD black-box shift)
     - hud_masked_blur (Gaussian blurred HUD boxes)
     - hud_only (all 6 HUD boxes)
     - only_minimap, only_scoreboard, only_killfeed, only_chat, only_bottom_bar
     - mask_except_<single_box> OR leave-one-HUD-box-out from hud_only
"""
import argparse
import os
import pickle
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import torch

from model import WSAD
from rev_step4_extract_and_train_strides import load_local_i3d
from rev_exp1_strict_protocol import compute_metrics
from rev_step7_visual_robustness_audit import HUD_BOXES_NORM, extract_features_gpu_fast

BASE_DIR = os.path.expandvars(r"$EXP_ROOT")
RAW_DIR = os.path.expandvars(r"$REPO_ROOT\raw_data\Preprocessed_match_data")
FT_DIR = os.path.expandvars(r"$REPO_ROOT\raw_data\finetuning_data")
REV_DIR = os.path.join(BASE_DIR, "revision_results")
OUT_DIAG_DIR = os.path.join(REV_DIR, "metadata_audit")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NAMED_BOXES = {
    "minimap": [HUD_BOXES_NORM[0]],
    "scoreboard": [HUD_BOXES_NORM[1]],
    "killfeed": [HUD_BOXES_NORM[2]],
    "chat": [HUD_BOXES_NORM[3]],
    "bottom": [HUD_BOXES_NORM[4], HUD_BOXES_NORM[5]],
}


def read_list_paths(is_normal):
    cls_s = "Normal" if is_normal else "Bot"
    with open(os.path.join(BASE_DIR, "list", f"cs2_feat_8_ft1_{cls_s}.list"), "r") as f:
        return [line.strip().split()[0] for line in f if line.strip()]


def npy_to_mp4(p):
    name = os.path.basename(p).replace(".npy", "")
    mid = name.split("-")[0]
    cdir = "Normal_match" if name.startswith("Normal") else "Bot_match"
    return os.path.join(RAW_DIR, cdir, mid, name + ".mp4")


def read_mid_frame(mp4_p):
    cap = cv2.VideoCapture(mp4_p)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n // 2))
    ret, frm = cap.read()
    cap.release()
    return frm if ret else None


def draw_hud_overlay(img_bgr):
    vis = img_bgr.copy()
    h, w = vis.shape[:2]
    colors = [(0, 255, 255), (0, 255, 0), (255, 180, 0), (255, 0, 255), (0, 128, 255), (0, 128, 255)]
    labels = ["minimap", "scoreboard", "killfeed", "chat", "weapon", "bottom"]
    for idx, (y1, y2, x1, x2) in enumerate(HUD_BOXES_NORM):
        p1 = (int(round(w * x1)), int(round(h * y1)))
        p2 = (int(round(w * x2)), int(round(h * y2)))
        cv2.rectangle(vis, p1, p2, colors[idx], 3)
        cv2.putText(vis, labels[idx], (p1[0] + 6, min(h - 10, p1[1] + 28)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colors[idx], 2)
    return vis


def run_visual_grid():
    os.makedirs(OUT_DIAG_DIR, exist_ok=True)
    with open(os.path.join(BASE_DIR, "gkf_splits", "gkf_5fold_idx.pickle"), "rb") as f:
        gkf = pickle.load(f)
    norm_npys = read_list_paths(True)
    bot_npys = read_list_paths(False)

    # Pick 4 distinct Normal and 4 distinct Bot clips from Fold 4 test set
    def pick_distinct(idxs, npys, k=4):
        seen_m, picked = set(), []
        for idx in idxs:
            p = npy_to_mp4(npys[idx])
            mid = os.path.basename(p).split("-")[0]
            if mid not in seen_m and os.path.exists(p):
                seen_m.add(mid)
                picked.append((mid, os.path.basename(p), p))
            if len(picked) >= k:
                break
        return picked

    norm_samples = pick_distinct(gkf["Normal"][4]["test_idx"], norm_npys, 4)
    bot_samples = pick_distinct(gkf["Bot"][4]["test_idx"], bot_npys, 4)

    rows = []
    for (nmid, nname, np_), (bmid, bname, bp) in zip(norm_samples, bot_samples):
        nf = read_mid_frame(np_)
        bf = read_mid_frame(bp)
        if nf is None or bf is None:
            continue
        nf_v = cv2.resize(draw_hud_overlay(nf), (960, 540))
        bf_v = cv2.resize(draw_hud_overlay(bf), (960, 540))
        cv2.putText(nf_v, f"NORMAL: {nname} ({nf.shape[1]}x{nf.shape[0]})", (20, 480), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
        cv2.putText(bf_v, f"BOT: {bname} ({bf.shape[1]}x{bf.shape[0]})", (20, 480), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
        rows.append(np.hstack([nf_v, bf_v]))

    grid_p = os.path.join(OUT_DIAG_DIR, "hud_diag_normal_vs_bot.jpg")
    if rows:
        cv2.imwrite(grid_p, np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        print(f"Saved visual grid: {grid_p}")

    # Also inspect finetuning_data Normal_001..005 vs Bot_001..005
    ft_rows = []
    for i in range(1, 6):
        n_dir = os.path.join(FT_DIR, "Normal_match", f"Normal_{i:03d}")
        b_dir = os.path.join(FT_DIR, "Bot_match", f"Bot_{i:03d}")
        if not (os.path.isdir(n_dir) and os.path.isdir(b_dir)):
            continue
        n_mp4s = [os.path.join(n_dir, x) for x in sorted(os.listdir(n_dir)) if x.endswith(".mp4")]
        b_mp4s = [os.path.join(b_dir, x) for x in sorted(os.listdir(b_dir)) if x.endswith(".mp4")]
        if n_mp4s and b_mp4s:
            nf = read_mid_frame(n_mp4s[0])
            bf = read_mid_frame(b_mp4s[0])
            if nf is not None and bf is not None:
                nf_v = cv2.resize(draw_hud_overlay(nf), (960, 540))
                bf_v = cv2.resize(draw_hud_overlay(bf), (960, 540))
                cv2.putText(nf_v, f"FT NORMAL_{i:03d}: {os.path.basename(n_mp4s[0])} ({nf.shape[1]}x{nf.shape[0]})", (20, 480), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(bf_v, f"FT BOT_{i:03d}: {os.path.basename(b_mp4s[0])} ({bf.shape[1]}x{bf.shape[0]})", (20, 480), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                ft_rows.append(np.hstack([nf_v, bf_v]))
    ft_grid_p = os.path.join(OUT_DIAG_DIR, "hud_diag_finetune_normal_vs_bot.jpg")
    if ft_rows:
        cv2.imwrite(ft_grid_p, np.vstack(ft_rows), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        print(f"Saved FT visual grid: {ft_grid_p}")


def prepare_fold_clip(item):
    fidx, y, mp4_p, cname = item
    cap = cv2.VideoCapture(mp4_p)
    arr = []
    while True:
        ret, frm = cap.read()
        if not ret:
            break
        arr.append(cv2.cvtColor(cv2.resize(frm, (224, 224)), cv2.COLOR_BGR2RGB))
    cap.release()
    if not arr:
        return fidx, y, cname, None
    return fidx, y, cname, np.stack(arr).astype(np.uint8)


def apply_mask_mode(clean_u8, mode):
    n = len(clean_u8)
    if mode == "clean":
        return clean_u8
    if mode == "hud_masked_zero":
        out = clean_u8.copy()
        for y1, y2, x1, x2 in HUD_BOXES_NORM:
            out[:, int(round(224 * y1)):int(round(224 * y2)), int(round(224 * x1)):int(round(224 * x2)), :] = 0
        return out
    if mode == "hud_masked_mean":
        out = clean_u8.copy()
        mean_rgb = clean_u8.mean(axis=(0, 1, 2), keepdims=True).astype(np.uint8)
        for y1, y2, x1, x2 in HUD_BOXES_NORM:
            ry1, ry2, rx1, rx2 = int(round(224 * y1)), int(round(224 * y2)), int(round(224 * x1)), int(round(224 * x2))
            out[:, ry1:ry2, rx1:rx2, :] = mean_rgb
        return out
    if mode == "hud_masked_blur":
        out = clean_u8.copy()
        for i in range(n):
            blr = cv2.GaussianBlur(out[i], (31, 31), 15)
            for y1, y2, x1, x2 in HUD_BOXES_NORM:
                ry1, ry2, rx1, rx2 = int(round(224 * y1)), int(round(224 * y2)), int(round(224 * x1)), int(round(224 * x2))
                out[i, ry1:ry2, rx1:rx2, :] = blr[ry1:ry2, rx1:rx2, :]
        return out
    if mode == "hud_only":
        out = np.zeros_like(clean_u8)
        for y1, y2, x1, x2 in HUD_BOXES_NORM:
            ry1, ry2, rx1, rx2 = int(round(224 * y1)), int(round(224 * y2)), int(round(224 * x1)), int(round(224 * x2))
            out[:, ry1:ry2, rx1:rx2, :] = clean_u8[:, ry1:ry2, rx1:rx2, :]
        return out
    if mode.startswith("only_"):
        bname = mode.replace("only_", "")
        out = np.zeros_like(clean_u8)
        for y1, y2, x1, x2 in NAMED_BOXES[bname]:
            ry1, ry2, rx1, rx2 = int(round(224 * y1)), int(round(224 * y2)), int(round(224 * x1)), int(round(224 * x2))
            out[:, ry1:ry2, rx1:rx2, :] = clean_u8[:, ry1:ry2, rx1:rx2, :]
        return out
    if mode == "center_crop_nohud":
        # Strictly inside [y=0.16..0.85, x=0.19..0.69] -> excludes minimap(x<0.18), scoreboard(y<0.15), killfeed(x>0.70), chat(y>0.64, x<0.28? wait chat reaches x=0.28 at y=0.64..0.86)
        # Wait: crop [y=0.16..0.63, x=0.19..0.69] OR use [y=0.16..0.85, x=0.29..0.69] so ZERO chat/minimap/scoreboard/killfeed/bottom pixels remain!
        crop = clean_u8[:, 36:190, 65:155, :]
        out = np.empty_like(clean_u8)
        for i in range(n):
            out[i] = cv2.resize(crop[i], (224, 224))
        return out
    if mode.startswith("mask_one_mean_"):
        bname = mode.replace("mask_one_mean_", "")
        out = clean_u8.copy()
        mean_rgb = clean_u8.mean(axis=(0, 1, 2), keepdims=True).astype(np.uint8)
        for y1, y2, x1, x2 in NAMED_BOXES[bname]:
            ry1, ry2, rx1, rx2 = int(round(224 * y1)), int(round(224 * y2)), int(round(224 * x1)), int(round(224 * x2))
            out[:, ry1:ry2, rx1:rx2, :] = mean_rgb
        return out
    raise ValueError(mode)


def run_fold_ablation(fold_idx=4, max_clips=0):
    extractor_ft1 = load_local_i3d(ft_flag=1)
    extractor_ft0 = load_local_i3d(ft_flag=0)
    with open(os.path.join(BASE_DIR, "gkf_splits", "gkf_5fold_idx.pickle"), "rb") as f:
        gkf = pickle.load(f)
    norm_npys = read_list_paths(True)
    bot_npys = read_list_paths(False)

    n_items = [(fold_idx, 0, npy_to_mp4(norm_npys[idx]), os.path.basename(norm_npys[idx]).replace(".npy", "")) for idx in gkf["Normal"][fold_idx]["test_idx"]]
    b_items = [(fold_idx, 1, npy_to_mp4(bot_npys[idx]), os.path.basename(bot_npys[idx]).replace(".npy", "")) for idx in gkf["Bot"][fold_idx]["test_idx"]]
    if max_clips > 0:
        n_half = min(max_clips // 2, len(n_items), len(b_items))
        n_sel = np.linspace(0, len(n_items) - 1, n_half, dtype=int)
        b_sel = np.linspace(0, len(b_items) - 1, n_half, dtype=int)
        items = [n_items[i] for i in n_sel] + [b_items[i] for i in b_sel]
    else:
        items = n_items + b_items

    net_ft1 = WSAD(input_size=1024, flag="Test", a_nums=60, n_nums=60, frame_window=16).to(device)
    ckpt1 = os.path.join(REV_DIR, "models_val_selected", f"cs2_feat_8_ft1_fold{fold_idx}.pkl")
    net_ft1.load_state_dict(torch.load(ckpt1, map_location=device, weights_only=True))
    net_ft1.eval()

    net_ft0 = WSAD(input_size=1024, flag="Test", a_nums=60, n_nums=60, frame_window=16).to(device)
    ckpt0 = os.path.join(REV_DIR, "models_val_selected", f"cs2_feat_8_ft0_fold{fold_idx}.pkl")
    net_ft0.load_state_dict(torch.load(ckpt0, map_location=device, weights_only=True))
    net_ft0.eval()

    modes = [
        "clean",
        "hud_masked_zero",
        "hud_masked_mean",
        "hud_masked_blur",
        "center_crop_nohud",
        "hud_only",
        "only_minimap",
        "only_scoreboard",
        "only_killfeed",
        "only_chat",
        "only_bottom",
        "mask_one_mean_minimap",
        "mask_one_mean_scoreboard",
        "mask_one_mean_killfeed",
        "mask_one_mean_chat",
        "mask_one_mean_bottom",
    ]
    ft0_modes = ["clean", "hud_masked_zero", "hud_masked_mean", "center_crop_nohud", "hud_only"]

    scores_ft1 = {m: [] for m in modes}
    scores_ft0 = {m: [] for m in ft0_modes}
    labels = []
    print(f"Running Fold {fold_idx} HUD Diagnostic Ablation on {len(items)} clips across {len(modes)} FT1 + {len(ft0_modes)} FT0 modes...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for c0 in range(0, len(items), 32):
            prepared = list(pool.map(prepare_fold_clip, items[c0:c0 + 32]))
            for _, y, cname, clean_u8 in prepared:
                if clean_u8 is None:
                    continue
                labels.append(y)
                for m in modes:
                    arr = apply_mask_mode(clean_u8, m)
                    feat_gpu = extract_features_gpu_fast(arr, extractor_ft1, batch_size=16)
                    with torch.inference_mode():
                        sc = float(net_ft1(feat_gpu.unsqueeze(0))["frame"].mean(0).max().item())
                    scores_ft1[m].append(sc)
                    if m in ft0_modes:
                        feat0_gpu = extract_features_gpu_fast(arr, extractor_ft0, batch_size=16)
                        with torch.inference_mode():
                            sc0 = float(net_ft0(feat0_gpu.unsqueeze(0))["frame"].mean(0).max().item())
                        scores_ft0[m].append(sc0)
            print(f"  Processed {len(labels)}/{len(items)} clips...", flush=True)

    y_arr = np.array(labels)
    summary = {"ft1": {}, "ft0": {}}
    print("\n=== FOLD 4 HUD ABLATION DIAGNOSTIC (FT=1) ===")
    for m in modes:
        s_arr = np.array(scores_ft1[m])
        met = compute_metrics(y_arr, s_arr, threshold=0.5)
        summary["ft1"][m] = {"metrics": met, "mean_score_norm": float(s_arr[y_arr == 0].mean()), "mean_score_bot": float(s_arr[y_arr == 1].mean())}
        print(f"  FT1 | {m:24s} | Acc={met['acc']*100:6.2f}% | Pre={met['pre']*100:6.2f}% | Rec={met['rec']*100:6.2f}% | F1={met['f1']*100:6.2f}% | FPR={met['fpr']*100:6.2f}% | ROC={met['roc_auc']*100:6.2f}% | muN={s_arr[y_arr==0].mean():.3f} muB={s_arr[y_arr==1].mean():.3f}")

    print("\n=== FOLD 4 HUD ABLATION DIAGNOSTIC (FT=0 Kinetics) ===")
    for m in ft0_modes:
        s_arr = np.array(scores_ft0[m])
        met = compute_metrics(y_arr, s_arr, threshold=0.5)
        summary["ft0"][m] = {"metrics": met, "mean_score_norm": float(s_arr[y_arr == 0].mean()), "mean_score_bot": float(s_arr[y_arr == 1].mean())}
        print(f"  FT0 | {m:24s} | Acc={met['acc']*100:6.2f}% | Pre={met['pre']*100:6.2f}% | Rec={met['rec']*100:6.2f}% | F1={met['f1']*100:6.2f}% | FPR={met['fpr']*100:6.2f}% | ROC={met['roc_auc']*100:6.2f}% | muN={s_arr[y_arr==0].mean():.3f} muB={s_arr[y_arr==1].mean():.3f}")

    out_p = os.path.join(REV_DIR, f"exp7b_hud_diag_fold{fold_idx}.pickle")
    with open(out_p, "wb") as f:
        pickle.dump(summary, f)
    print("Saved", out_p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--visual-only", action="store_true")
    ap.add_argument("--fold", type=int, default=4)
    ap.add_argument("--max-clips", type=int, default=0)
    args = ap.parse_args()
    run_visual_grid()
    if not args.visual_only:
        run_fold_ablation(fold_idx=args.fold, max_clips=args.max_clips)
