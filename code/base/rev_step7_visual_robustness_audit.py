"""
Phase 1 - Step 7: Shortcut Confounder & Visual Robustness Audit (R1 #3, #10 / Prof #4 & 중-강건성).
Evaluates ALREADY-TRAINED Strict Val-selected models (FT=1, Stride=8) on perturbed versions of
all 5 unseen test folds (zero retraining, purely testing reliance on UI/resolution/compression/cuts):
  1. hud_masked: zeros out Minimap, Top Scoreboard, Killfeed, Chat, Bottom Player Banner, Weapon slots
  2. hud_only: zeros out center gameplay, leaves ONLY HUD regions (checks UI shortcut signal)
  3. trim_transitions: drops first 24f and last 24f of each clip to eliminate highlight fade/cut transitions
  4. lowres_360p: downscales raw 1080p frame to 640x360 then to 224x224
  5. compressed_q25: JPEG quality=25 roundtrip on 1080p frames before 224x224 resize

Fast, exact, low-VRAM implementation:
  - Resizes once / uses ThreadPoolExecutor for GIL-free OpenCV C++ resize & JPEG encode/decode
  - Uploads video tensor ONCE per mode to GPU and slices sliding windows on GPU (no redundant np.stack / PCIe copies)
  - Uses batch_size=16 (~4.6 GB VRAM, zero Windows WDDM shared-RAM spilling)
  - Saves incremental progress every 200 clips (resumable if interrupted)
"""
import os
import sys
import time
import pickle
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import torch

from model import WSAD
from feature_extraction_v2 import load_video_frames, split_clips, extract_features_from_clips
from rev_step4_extract_and_train_strides import load_local_i3d
from rev_exp1_strict_protocol import compute_metrics, bootstrap_ci

BASE_DIR = os.path.expandvars(r"$EXP_ROOT")
RAW_DIR = os.path.expandvars(r"$REPO_ROOT\raw_data\Preprocessed_match_data")
REV_DIR = os.path.join(BASE_DIR, "revision_results")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Visually verified CS2 16:9 spectator HUD bounding boxes in normalized coordinates (y1, y2, x1, x2)
HUD_BOXES_NORM = [
    (0.00, 0.31, 0.00, 0.18),  # Top-left minimap + location callout text
    (0.00, 0.15, 0.24, 0.76),  # Top scoreboard + player avatars + money/weapons
    (0.00, 0.30, 0.70, 1.00),  # Top-right killfeed
    (0.64, 0.86, 0.00, 0.28),  # Left text chat
    (0.76, 1.00, 0.87, 1.00),  # Bottom-right weapon slot icons
    (0.86, 1.00, 0.00, 1.00),  # Bottom full bar (HP, armor, player banner/avatar, ammo)
]


def prepare_clip_all_modes(item):
    """CPU worker (GIL-free OpenCV C++): decodes mp4 once and prepares uint8 (T, 224, 224, 3) RGB arrays for all 5 modes."""
    fidx, y, mp4_p, cname = item
    cap = cv2.VideoCapture(mp4_p)
    raw = []
    while True:
        ret, frm = cap.read()
        if not ret:
            break
        raw.append(frm)
    cap.release()
    if not raw:
        return fidx, y, cname, {}

    n = len(raw)
    h, w = raw[0].shape[:2]

    # Allocate compact 224x224 uint8 arrays directly
    clean_arr = np.empty((n, 224, 224, 3), dtype=np.uint8)
    lowres_arr = np.empty((n, 224, 224, 3), dtype=np.uint8)
    comp_arr = np.empty((n, 224, 224, 3), dtype=np.uint8)

    for i, frm in enumerate(raw):
        # Clean -> 224x224 RGB
        f224 = cv2.resize(frm, (224, 224))
        clean_arr[i] = cv2.cvtColor(f224, cv2.COLOR_BGR2RGB)

        # Low-res 360p -> 224x224 RGB
        f360 = cv2.resize(frm, (640, 360), interpolation=cv2.INTER_AREA)
        lowres_arr[i] = cv2.cvtColor(cv2.resize(f360, (224, 224)), cv2.COLOR_BGR2RGB)

        # Heavy JPEG Q=25 on full 1080p frame -> 224x224 RGB
        _, enc = cv2.imencode(".jpg", frm, [int(cv2.IMWRITE_JPEG_QUALITY), 25])
        f_cmp = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        comp_arr[i] = cv2.cvtColor(cv2.resize(f_cmp, (224, 224)), cv2.COLOR_BGR2RGB)

    # Derive HUD-masked and HUD-only cleanly on 224x224 (normalized boxes map cleanly to 224x224 UI perimeter)
    hud_masked_arr = clean_arr.copy()
    hud_only_arr = np.zeros_like(clean_arr)
    for y1, y2, x1, x2 in HUD_BOXES_NORM:
        ry1, ry2, rx1, rx2 = int(round(224 * y1)), int(round(224 * y2)), int(round(224 * x1)), int(round(224 * x2))
        hud_masked_arr[:, ry1:ry2, rx1:rx2, :] = 0
        hud_only_arr[:, ry1:ry2, rx1:rx2, :] = clean_arr[:, ry1:ry2, rx1:rx2, :]

    trim_arr = clean_arr[24:-24] if n > 64 else clean_arr

    return fidx, y, cname, {
        "hud_masked": hud_masked_arr,
        "hud_only": hud_only_arr,
        "trim_transitions": trim_arr,
        "lowres_360p": lowres_arr,
        "compressed_q25": comp_arr,
    }


def extract_features_gpu_fast(frames_uint8_rgb, extractor, batch_size=16):
    """Transfers (N, 224, 224, 3) once to GPU, slices 16-frame stride=8 windows on GPU, and runs I3D bs=16."""
    n = len(frames_uint8_rgb)
    if n == 0:
        return None
    # Convert on CPU/GPU cleanly matching float32/255.0
    vid_t = torch.from_numpy(frames_uint8_rgb).to(device=device, dtype=torch.float32) / 255.0
    vid_t = vid_t.permute(3, 0, 1, 2)  # (3, N, 224, 224)

    win_starts = list(range(0, max(0, n - 16 + 1), 8))
    windows = [vid_t[:, i:i + 16] for i in win_starts]
    last_covered = win_starts[-1] + 8 if win_starts else 0
    if not win_starts or last_covered < n:
        # Exact match to split_clips(..., clip_len=16, stride=8, pad_last=True)
        last_w = vid_t[:, -16:] if n >= 16 else torch.cat([vid_t, torch.zeros((3, 16 - n, 224, 224), device=device)], dim=1)
        windows.append(last_w)

    if not windows:
        return None

    win_stack = torch.stack(windows, dim=0)  # (T_win, 3, 16, 224, 224)
    feats = []
    with torch.inference_mode():
        for b0 in range(0, win_stack.size(0), batch_size):
            feats.append(extractor(win_stack[b0:b0 + batch_size]))
    return torch.cat(feats, dim=0)  # stay on GPU for WSAD!


def verify_equivalence(extractor, sample_mp4):
    frames = load_video_frames(sample_mp4)
    clips = split_clips(frames, clip_len=16, stride=8, pad_last=True)
    f_ref = extract_features_from_clips(clips, extractor, device)
    arr_u8 = np.stack(frames).astype(np.uint8)
    f_fast = extract_features_gpu_fast(arr_u8, extractor, batch_size=16).cpu()
    assert f_ref.shape == f_fast.shape, f"Shape mismatch {f_ref.shape} vs {f_fast.shape}"
    mean_d = float((f_ref - f_fast).abs().mean().item())
    max_d = float((f_ref - f_fast).abs().max().item())
    print(f"[Equivalence check] shape={f_fast.shape}, mean|ref-fast|={mean_d:.2e}, max|ref-fast|={max_d:.2e}", flush=True)
    assert mean_d < 1e-4 and max_d < 1e-3, f"Mismatch: mean={mean_d}, max={max_d}"


def main():
    extractor = load_local_i3d(ft_flag=1)
    with open(os.path.join(BASE_DIR, "gkf_splits", "gkf_5fold_idx.pickle"), "rb") as f:
        gkf_splits = pickle.load(f)

    def read_list_paths(is_normal):
        cls_s = "Normal" if is_normal else "Bot"
        with open(os.path.join(BASE_DIR, "list", f"cs2_feat_8_ft1_{cls_s}.list"), "r") as f:
            return [line.strip().split()[0] for line in f if line.strip()]

    norm_npys = read_list_paths(True)
    bot_npys = read_list_paths(False)

    def npy_to_mp4(p):
        name = os.path.basename(p).replace(".npy", "")
        mid = name.split("-")[0]
        cdir = "Normal_match" if name.startswith("Normal") else "Bot_match"
        return os.path.join(RAW_DIR, cdir, mid, name + ".mp4")

    fold_nets = []
    for fold_idx in range(5):
        net = WSAD(input_size=1024, flag="Test", a_nums=60, n_nums=60, frame_window=16).to(device)
        ckpt = os.path.join(REV_DIR, "models_val_selected", f"cs2_feat_8_ft1_fold{fold_idx}.pkl")
        net.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        net.eval()
        fold_nets.append(net)

    clip_fold_list = []
    for fold_idx in range(5):
        for idx in gkf_splits["Normal"][fold_idx]["test_idx"]:
            clip_fold_list.append((fold_idx, 0, npy_to_mp4(norm_npys[idx]), os.path.basename(norm_npys[idx]).replace(".npy", "")))
        for idx in gkf_splits["Bot"][fold_idx]["test_idx"]:
            clip_fold_list.append((fold_idx, 1, npy_to_mp4(bot_npys[idx]), os.path.basename(bot_npys[idx]).replace(".npy", "")))

    verify_equivalence(extractor, clip_fold_list[0][2])

    modes = ["hud_masked", "hud_only", "trim_transitions", "lowres_360p", "compressed_q25"]
    ckpt_prog_p = os.path.join(REV_DIR, "exp7_progress_partial.pickle")
    per_mode_scores = {m: {} for m in modes}
    done_names = set()
    if os.path.exists(ckpt_prog_p):
        saved = pickle.load(open(ckpt_prog_p, "rb"))
        per_mode_scores = saved["per_mode_scores"]
        done_names = saved["done_names"]
        print(f"Resuming Step 7 from {len(done_names)}/{len(clip_fold_list)} clips...", flush=True)

    todo_items = [it for it in clip_fold_list if it[3] not in done_names]
    print(f"\n========== Running Fast Pipelined 5-Mode Robustness Audit ({len(todo_items)} remaining clips) ==========", flush=True)
    t0 = time.time()

    # Stream in small chunks using ThreadPoolExecutor(max_workers=4) so memory stays <1 GB and CPU runs ahead of GPU
    chunk_size = 16
    processed_now = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for c0 in range(0, len(todo_items), chunk_size):
            batch_items = todo_items[c0:c0 + chunk_size]
            prepared = list(pool.map(prepare_clip_all_modes, batch_items))
            for fidx, y, cname, mode_dict in prepared:
                if not mode_dict:
                    continue
                for mode in modes:
                    feat_gpu = extract_features_gpu_fast(mode_dict[mode], extractor, batch_size=16)
                    if feat_gpu is None:
                        continue
                    with torch.inference_mode():
                        res = fold_nets[fidx](feat_gpu.unsqueeze(0))
                        score = float(res["frame"].mean(0).max().item())
                    per_mode_scores[mode][cname] = (fidx, y, score)
                done_names.add(cname)
                processed_now += 1

            if processed_now == chunk_size or (processed_now % 200 < chunk_size and processed_now > 0):
                el_min = (time.time() - t0) / 60.0
                rate = processed_now / max(1e-3, time.time() - t0)
                eta_min = (len(todo_items) - processed_now) / max(1e-3, rate) / 60.0
                print(f"  Processed {len(done_names)}/{len(clip_fold_list)} clips ({el_min:.1f}m elapsed, {rate:.2f} clips/s, ETA ~{eta_min:.1f}m)", flush=True)
                if processed_now >= 200 or processed_now == len(todo_items):
                    with open(ckpt_prog_p, "wb") as f:
                        pickle.dump({"per_mode_scores": per_mode_scores, "done_names": done_names}, f)

    all_results = {}
    for mode in modes:
        per_fold_data = {i: {"y": [], "s": []} for i in range(5)}
        for fidx, y, mp4_p, cname in clip_fold_list:
            if cname in per_mode_scores[mode]:
                _, yv, sv = per_mode_scores[mode][cname]
                per_fold_data[fidx]["y"].append(yv)
                per_fold_data[fidx]["s"].append(sv)

        fold_05 = []
        pooled_labels, pooled_scores = [], []
        for fidx in range(5):
            yf = np.array(per_fold_data[fidx]["y"])
            sf = np.array(per_fold_data[fidx]["s"])
            fold_05.append(compute_metrics(yf, sf, threshold=0.5))
            pooled_labels.extend(yf.tolist())
            pooled_scores.extend(sf.tolist())
        pooled_labels = np.array(pooled_labels)
        pooled_scores = np.array(pooled_scores)
        all_results[mode] = {
            "fold_05": fold_05,
            "pooled_labels": pooled_labels,
            "pooled_scores": pooled_scores,
            "ci_05": bootstrap_ci(pooled_labels, pooled_scores, threshold=0.5)
        }
        print(f"Summary [{mode:16s}]: Acc={np.mean([m['acc']*100 for m in fold_05]):.2f}±{np.std([m['acc']*100 for m in fold_05]):.2f}%, Pre={np.mean([m['pre']*100 for m in fold_05]):.2f}%, Rec={np.mean([m['rec']*100 for m in fold_05]):.2f}%, F1={np.mean([m['f1']*100 for m in fold_05]):.2f}%, FPR={np.mean([m['fpr']*100 for m in fold_05]):.2f}%, ROC={np.mean([m['roc_auc']*100 for m in fold_05]):.2f}%", flush=True)

    out_p = os.path.join(REV_DIR, "exp7_visual_robustness_results.pickle")
    with open(out_p, "wb") as f:
        pickle.dump(all_results, f)
    print("\nSaved", out_p, flush=True)


if __name__ == "__main__":
    main()
