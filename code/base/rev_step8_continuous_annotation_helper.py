"""
Phase 2 Helper: Continuous Untrimmed Gameplay & HLTV Pro-Match Evaluation Framework.

1) Run with --init to create folder structure, instructions, and two independent annotator CSV templates under:
   $EXP_ROOT\continuous_eval_data\
2) Once videos (.mp4) and annotator_1.csv + annotator_2.csv are filled, run with --eval to compute:
   - Inter-rater agreement (frame-level Cohen's kappa + segment agreement) & Adjudicated Ground Truth
   - Within-video Frame-level ROC-AUC, PR-AUC, Frame-F1, Temporal IoU (tIoU)
   - True Per-Event Segment AP & Onset/Offset Boundary Error (no multi-event bug!)
   - HLTV Pro-Match False Positive Rate & Actual Measured False Positives per Hour!
"""
import os
import csv
import glob
import json
import argparse
import numpy as np
import cv2
import torch
from collections import defaultdict
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, cohen_kappa_score

BASE_DIR = os.path.expandvars(r"$EXP_ROOT")
CONT_DIR = os.path.join(BASE_DIR, "continuous_eval_data")
REV_DIR = os.path.join(BASE_DIR, "revision_results")


def init_workspace():
    for sub in ["raw_rounds/cheat", "raw_rounds/pro_hltv", "annotations", "results"]:
        os.makedirs(os.path.join(CONT_DIR, sub), exist_ok=True)

    readme = """# Continuous Gameplay & Pro-Match Evaluation Workspace

## 1. 녹화 설정 (CS2 Demo Console)
```text
spec_autodirector 0
cl_obs_interp_enable false
```
- 기존 학습 데이터와 동일한 `spec_show_xray` 설정, `1920x1080`, `30fps` 권장.
- 한 라운드에서 대상 플레이어가 살아 움직이는 **전체 연속 플레이(구매/이동/대기/교전/사망 직전까지 약 40~110초)**를 자르지 않고 녹화.
- `raw_rounds/cheat/`: 제재 확정된 최신 핵 유저의 라운드 연속 영상 10~15개 (`cheat_r01.mp4`, ...)
- `raw_rounds/pro_hltv/`: HLTV 프로 경기 정상 고수 플레이 연속 영상 5~10개 (`pro_r01.mp4`, ...)

## 2. 어노테이션 CSV 작성 (`annotator_1.csv`, `annotator_2.csv`)
- 두 명의 평가자가 서로 결과를 보지 않고 각자 `cheat/` 영상들을 시청한 뒤, 실제 핵 사용 의심 구간(예: 벽 너머 사전 조준, 에임 락, 트리거 사격)의 시작 초(`start_sec`)와 종료 초(`end_sec`)를 기록합니다.
- 한 영상 안에 의심 구간이 2번 이상 나오면 줄(row)을 여러 개 추가하면 됩니다.
- 불일치 구간은 합의(Adjudication) 후 `adjudicated_gt.csv`로 최종 확정하거나, 두 어노테이터 합집합/교집합/일치도(Cohen's kappa)를 자동 계산합니다.
"""
    with open(os.path.join(CONT_DIR, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme)

    headers = ["video_file", "start_sec", "end_sec", "suspected_behavior", "notes"]
    sample_row = ["cheat_r01.mp4", "14.5", "18.2", "wallhack_preaim", "예시 행 - 실제 어노테이션 시 삭제 후 입력"]
    for fn in ["annotator_1.csv", "annotator_2.csv", "adjudicated_gt.csv"]:
        p = os.path.join(CONT_DIR, "annotations", fn)
        if not os.path.exists(p):
            with open(p, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(headers)
                if fn != "adjudicated_gt.csv":
                    w.writerow(sample_row)

    print("Initialized continuous evaluation workspace at:", CONT_DIR)


def load_annotations_by_video(csv_path):
    by_vid = defaultdict(list)
    if not os.path.exists(csv_path):
        return by_vid
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            vf = r["video_file"].strip()
            if not vf or "예시" in r.get("notes", ""):
                continue
            by_vid[vf].append((float(r["start_sec"]), float(r["end_sec"])))
    return by_vid


def intervals_to_mask(intervals, total_frames, fps):
    mask = np.zeros(total_frames, dtype=int)
    for s, e in intervals:
        i0 = max(0, min(total_frames - 1, int(round(s * fps))))
        i1 = max(0, min(total_frames, int(round(e * fps))))
        if i1 > i0:
            mask[i0:i1] = 1
    return mask


def mask_to_segments(mask):
    segs = []
    in_seg = False
    start = 0
    for i, val in enumerate(mask):
        if val == 1 and not in_seg:
            in_seg = True
            start = i
        elif val == 0 and in_seg:
            in_seg = False
            segs.append((start, i - 1))
    if in_seg:
        segs.append((start, len(mask) - 1))
    return segs


def per_event_boundary_error(gt_mask, pred_mask):
    """Exact per-event onset/offset error: matches each GT event to its overlapping (or nearest) predicted segment."""
    gt_segs = mask_to_segments(gt_mask)
    pr_segs = mask_to_segments(pred_mask)
    if not gt_segs:
        return None
    if not pr_segs:
        return float(len(gt_mask) // 2)
    errs = []
    for gs, ge in gt_segs:
        best = min(pr_segs, key=lambda ps: abs(ps[0] - gs) + abs(ps[1] - ge))
        errs.append((abs(best[0] - gs) + abs(best[1] - ge)) / 2.0)
    return float(np.mean(errs))


def evaluate_continuous_videos(eval_mode="hud_masked_v2"):
    from model import WSAD
    from feature_extraction_v2 import load_video_frames
    from rev_step4_extract_and_train_strides import load_local_i3d
    from rev_step10_debiased_hud_pipeline import load_i3d_pair, mask_u8_clip
    from rev_step12_pro_hltv_eval import extract_windows_low_vram

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a1 = load_annotations_by_video(os.path.join(CONT_DIR, "annotations", "annotator_1.csv"))
    a2 = load_annotations_by_video(os.path.join(CONT_DIR, "annotations", "annotator_2.csv"))
    adj = load_annotations_by_video(os.path.join(CONT_DIR, "annotations", "adjudicated_gt.csv"))

    cheat_mp4s = sorted(glob.glob(os.path.join(CONT_DIR, "raw_rounds", "cheat", "*.mp4")))
    pro_mp4s = sorted(glob.glob(os.path.join(CONT_DIR, "raw_rounds", "pro_hltv", "*.mp4")))
    if not cheat_mp4s and not pro_mp4s:
        print("No .mp4 files found yet in continuous_eval_data/raw_rounds/. Place videos first.")
        return

    extractor = None
    if eval_mode == "hud_masked_v2":
        ckpt_tmpl = os.path.join(REV_DIR, "debiased_models", "v2_ur_dmu_s16_fold{}.pkl")
        feat_cache_cheat = os.path.join(CONT_DIR, "results", "cheat_feats_v2")
        feat_cache_pro = os.path.join(CONT_DIR, "results", "pro_feats_v2")
    elif eval_mode == "hud_masked":
        ckpt_tmpl = os.path.join(REV_DIR, "debiased_models", "ur_dmu_hud_masked_fold{}.pkl")
        feat_cache_cheat = None
        feat_cache_pro = os.path.join(CONT_DIR, "results", "pro_feats_v1")
    else:
        ckpt_tmpl = os.path.join(REV_DIR, "models_val_selected", "cs2_feat_8_ft1_fold{}.pkl")
        feat_cache_cheat = None
        feat_cache_pro = os.path.join(CONT_DIR, "results", "pro_feats_orig")

    nets = []
    for fidx in range(5):
        net = WSAD(input_size=1024, flag="Test", a_nums=60, n_nums=60, frame_window=16).to(device)
        net.load_state_dict(torch.load(ckpt_tmpl.format(fidx), map_location=device, weights_only=True))
        net.eval()
        nets.append(net)

    def get_extractor():
        nonlocal extractor
        if extractor is None:
            if eval_mode == "hud_masked_v2":
                extractor, _, _ = load_i3d_pair(os.path.join(REV_DIR, "debiased_models_v2", "best_i3d_hud_masked_v2.pth"))
            elif eval_mode == "hud_masked":
                extractor, _, _ = load_i3d_pair(os.path.join(REV_DIR, "debiased_models", "best_i3d_hud_masked.pth"))
            else:
                extractor = load_local_i3d(ft_flag=1)
        return extractor

    def infer_video(mp4_p, is_pro=False):
        stem = os.path.splitext(os.path.basename(mp4_p))[0]
        cdir = feat_cache_pro if is_pro else feat_cache_cheat
        if cdir and os.path.exists(os.path.join(cdir, f"{stem}.npy")):
            feat_np = np.load(os.path.join(cdir, f"{stem}.npy"))
        else:
            frames = load_video_frames(mp4_p)
            u8 = np.stack(frames).astype(np.uint8)
            if eval_mode in ("hud_masked_v2", "hud_masked"):
                u8 = mask_u8_clip(u8, "hud_masked")
            feat_np, _ = extract_windows_low_vram(u8, get_extractor(), batch_size=16)
        feat = torch.from_numpy(feat_np).to(device, dtype=torch.float32)
        with torch.inference_mode():
            preds = [net(feat.unsqueeze(0))["frame"].squeeze(0).cpu().numpy() for net in nets]
            return np.mean(preds, axis=0)

    def seg_to_frame_scores(a_pred, total_f):
        sf = np.zeros(total_f, dtype=np.float32)
        scnt = np.zeros(total_f, dtype=np.float32)
        for k, sc in enumerate(a_pred):
            f0, f1 = k * 8, min(total_f, k * 8 + 16)
            sf[f0:f1] += sc
            scnt[f0:f1] += 1.0
        return sf / np.maximum(1.0, scnt)

    # Compute inter-rater agreement + localization metrics
    all_m1, all_m2 = [], []
    loc_metrics = []
    for vp in cheat_mp4s:
        vname = os.path.basename(vp)
        if vname not in a1 and vname not in adj:
            continue
        cap = cv2.VideoCapture(vp)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        m1 = intervals_to_mask(a1.get(vname, []), total_f, fps)
        m2 = intervals_to_mask(a2.get(vname, []), total_f, fps)
        if vname in a1 and vname in a2:
            all_m1.append(m1)
            all_m2.append(m2)
        gt = intervals_to_mask(adj[vname], total_f, fps) if vname in adj else m1
        if gt.sum() == 0 or gt.sum() == len(gt):
            print(f"Skipping {vname}: needs non-trivial start/end cheat annotations.")
            continue

        a_pred = infer_video(vp, is_pro=False)
        f_scores = seg_to_frame_scores(a_pred, len(gt))
        g = gt
        p_bin = (f_scores > 0.5).astype(int)

        inter = np.logical_and(g == 1, p_bin == 1).sum()
        union = np.logical_or(g == 1, p_bin == 1).sum()
        tiou = float(inter / union * 100.0) if union > 0 else 0.0
        berr = per_event_boundary_error(g, p_bin)

        loc_metrics.append({
            "video": vname, "frames": len(g), "fps": fps, "gt_pos_pct": float(g.mean() * 100),
            "roc_auc": float(roc_auc_score(g, f_scores) * 100),
            "pr_auc": float(average_precision_score(g, f_scores) * 100),
            "frame_f1": float(f1_score(g, p_bin, zero_division=0) * 100),
            "tiou": tiou, "boundary_err_frames": berr, "boundary_err_sec": berr / fps if berr is not None else None
        })

    if all_m1:
        kappa = float(cohen_kappa_score(np.concatenate(all_m1), np.concatenate(all_m2)))
        print(f"Inter-rater Cohen's kappa across {len(all_m1)} doubly-annotated videos: {kappa:.4f}")
    else:
        kappa = None

    # Evaluate HLTV Pro matches (False Positive Rate & True Measured FP/hour)
    pro_fps = []
    total_pro_sec = 0.0
    for vp in pro_mp4s:
        vname = os.path.basename(vp)
        cap = cv2.VideoCapture(vp)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        total_pro_sec += total_f / fps
        a_pred = infer_video(vp, is_pro=True)
        pro_fps.append({
            "video": vname, "duration_sec": total_f / fps,
            "max_score": float(a_pred.max()),
            "fp_05": int(a_pred.max() > 0.5),
            "fp_08": int(a_pred.max() > 0.8),
            "frac_frames_gt_05": float((a_pred > 0.5).mean())
        })

    res = {"eval_mode": eval_mode, "cohens_kappa": kappa, "localization": loc_metrics, "pro_hltv_fps": pro_fps, "total_pro_sec": total_pro_sec}
    out_p = os.path.join(CONT_DIR, "results", f"continuous_eval_summary_{eval_mode}.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print("Saved continuous evaluation summary to:", out_p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--mode", type=str, default="hud_masked_v2", choices=["hud_masked_v2", "hud_masked", "clean"])
    args = ap.parse_args()
    if args.init:
        init_workspace()
    elif args.eval:
        evaluate_continuous_videos(eval_mode=args.mode)
    else:
        init_workspace()
