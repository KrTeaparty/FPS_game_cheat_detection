"""
Step 12: Clean/Standardize HLTV Pro Round Videos & Run Full False-Positive Audit
with Debiased `v2_UR_DMU_seg16` (`hud_masked_v2`), `Direct I3D v2`, `Exp10 UR-DMU`,
and Original Biased `FT=1 UR-DMU` (for UI-shortcut comparison).

1. Safely backs up original raw recordings to `continuous_eval_data/raw_rounds/_raw_backup_pro/`.
2. Produces standardized `pro_r01.mp4 .. pro_r15.mp4` (`1920x1080`, `30.00 fps`),
   trimmed cleanly right before each visually-verified round-transition / player-switch frame.
3. Evaluates BOTH:
   - Mode A: Untrimmed full-round sequence (`T = all segments`), matching continuous deployment
   - Mode B: Non-overlapping 4-second clips (`T = 16` segments), plus Round-level & Player-level mean aggregation
4. Saves full JSON + CSV report and visual strips of the top-scoring pro moments for inspection.
"""
import csv
import glob
import json
import os
import shutil
import time
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn as nn

from model import WSAD
from rev_step4_extract_and_train_strides import load_local_i3d
from rev_step7_visual_robustness_audit import HUD_BOXES_NORM, extract_features_gpu_fast
from rev_step10_debiased_hud_pipeline import load_i3d_pair, mask_u8_clip

BASE_DIR = os.path.expandvars(r"$EXP_ROOT")
CONT_DIR = os.path.join(BASE_DIR, "continuous_eval_data")
PRO_DIR = os.path.join(CONT_DIR, "raw_rounds", "pro_hltv")
BAK_DIR = os.path.join(CONT_DIR, "raw_rounds", "_raw_backup_pro")
RES_DIR = os.path.join(CONT_DIR, "results")
FEAT_V2_DIR = os.path.join(RES_DIR, "pro_feats_v2")
FEAT_V1_DIR = os.path.join(RES_DIR, "pro_feats_v1")
FEAT_ORIG_DIR = os.path.join(RES_DIR, "pro_feats_orig")

REV_DIR = os.path.join(BASE_DIR, "revision_results")
DEB_DIR = os.path.join(REV_DIR, "debiased_models")
DEB_V2_DIR = os.path.join(REV_DIR, "debiased_models_v2")
ORIG_DIR = os.path.join(REV_DIR, "models_val_selected")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Visually verified metadata & exact frame cut index (exclusive) BEFORE next-round spawn / switch
PRO_SPEC = [
    {"id": "pro_r01", "orig": "Counter-strike 2 2026.11.16 - 15.33.02.02.mp4", "map": "Inferno", "player": "KSCERATO", "team": "FURIA", "keep_until_orig_frame": 6320, "src_fps": 60},
    {"id": "pro_r02", "orig": "Counter-strike 2 2026.11.16 - 16.01.05.08.mp4", "map": "Inferno", "player": "FalleN",   "team": "FURIA", "keep_until_orig_frame": 3010, "src_fps": 30},
    {"id": "pro_r03", "orig": "Counter-strike 2 2026.11.16 - 16.03.58.09.mp4", "map": "Inferno", "player": "dumau",    "team": "Legacy","keep_until_orig_frame": 3618, "src_fps": 30},
    {"id": "pro_r04", "orig": "Counter-strike 2 2026.11.16 - 16.07.31.10.mp4", "map": "Inferno", "player": "try",      "team": "Legacy","keep_until_orig_frame": 3371, "src_fps": 30},
    {"id": "pro_r05", "orig": "Counter-strike 2 2026.11.16 - 16.11.16.11.mp4", "map": "Dust2",   "player": "m0NESY",   "team": "Falcons","keep_until_orig_frame": 3777, "src_fps": 30},
    {"id": "pro_r06", "orig": "Counter-strike 2 2026.11.16 - 16.14.18.12.mp4", "map": "Dust2",   "player": "ropz",     "team": "Vitality","keep_until_orig_frame": 3778, "src_fps": 30},
    {"id": "pro_r07", "orig": "Counter-strike 2 2026.11.16 - 16.16.55.13.mp4", "map": "Dust2",   "player": "ZywOo",    "team": "Vitality","keep_until_orig_frame": 2693, "src_fps": 30},
    {"id": "pro_r08", "orig": "Counter-strike 2 2026.11.16 - 16.19.17.14.mp4", "map": "Dust2",   "player": "ZywOo",    "team": "Vitality","keep_until_orig_frame": 4476, "src_fps": 30},
    {"id": "pro_r09", "orig": "Counter-strike 2 2026.11.16 - 16.23.13.15.mp4", "map": "Nuke",    "player": "donk",     "team": "Spirit","keep_until_orig_frame": 1337, "src_fps": 30},
    {"id": "pro_r10", "orig": "Counter-strike 2 2026.11.16 - 16.26.51.16.mp4", "map": "Nuke",    "player": "SunPayus", "team": "FUT",   "keep_until_orig_frame": 2478, "src_fps": 30},
    {"id": "pro_r11", "orig": "Counter-strike 2 2026.11.16 - 16.29.53.17.mp4", "map": "Nuke",    "player": "xfl0ud",   "team": "FUT",   "keep_until_orig_frame": 3770, "src_fps": 30},
    {"id": "pro_r12", "orig": "Counter-strike 2 2026.11.16 - 16.33.47.18.mp4", "map": "Nuke",    "player": "dem0n",    "team": "FUT",   "keep_until_orig_frame": 1943, "src_fps": 30},
    {"id": "pro_r13", "orig": "Counter-strike 2 2026.11.16 - 16.41.12.20.mp4", "map": "Ancient", "player": "xertioN",  "team": "MOUZ",  "keep_until_orig_frame": 2274, "src_fps": 30},
    {"id": "pro_r14", "orig": "Counter-strike 2 2026.11.16 - 16.46.02.21.mp4", "map": "Ancient", "player": "Spinx",    "team": "MOUZ",  "keep_until_orig_frame": 2225, "src_fps": 30},
    {"id": "pro_r15", "orig": "Counter-strike 2 2026.11.16 - 16.50.09.23.mp4", "map": "Ancient", "player": "NertZ",    "team": "G2",    "keep_until_orig_frame": 2834, "src_fps": 30},
]


def prepare_clean_pro_videos():
    os.makedirs(BAK_DIR, exist_ok=True)
    os.makedirs(RES_DIR, exist_ok=True)

    # First ensure originals are in BAK_DIR so we always read cleanly from raw backup
    for spec in PRO_SPEC:
        raw_in_pro = os.path.join(PRO_DIR, spec["orig"])
        raw_in_bak = os.path.join(BAK_DIR, spec["orig"])
        if os.path.exists(raw_in_pro) and not os.path.exists(raw_in_bak):
            print(f"[Backup] Moving {spec['orig']} -> _raw_backup_pro/", flush=True)
            shutil.move(raw_in_pro, raw_in_bak)
        elif os.path.exists(raw_in_pro) and os.path.exists(raw_in_bak):
            os.remove(raw_in_pro)

    meta_rows = []
    for spec in PRO_SPEC:
        src_p = os.path.join(BAK_DIR, spec["orig"])
        dst_p = os.path.join(PRO_DIR, f"{spec['id']}.mp4")
        if os.path.exists(dst_p):
            cap = cv2.VideoCapture(dst_p)
            nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            if w == 1920 and h == 1080 and abs(fps - 30.0) < 0.1 and nf > 100:
                print(f"[Prep] Existing clean video OK: {spec['id']}.mp4 ({nf}f, {nf/fps:.2f}s)", flush=True)
                row = dict(spec)
                row.update({"clean_file": f"{spec['id']}.mp4", "frames_30fps": nf, "dur_sec": round(nf / fps, 2), "res": f"{w}x{h}"})
                meta_rows.append(row)
                continue

        cap = cv2.VideoCapture(src_p)
        step = 2 if spec["src_fps"] == 60 else 1
        max_f = spec["keep_until_orig_frame"]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(dst_p, fourcc, 30.0, (1920, 1080))
        written = 0
        fi = 0
        while fi < max_f:
            ret, frm = cap.read()
            if not ret:
                break
            if fi % step == 0:
                if frm.shape[1] != 1920 or frm.shape[0] != 1080:
                    frm = cv2.resize(frm, (1920, 1080), interpolation=cv2.INTER_AREA)
                writer.write(frm)
                written += 1
            fi += 1
        cap.release()
        writer.release()
        dur = round(written / 30.0, 2)
        print(f"[Prep] Saved {spec['id']}.mp4 | {spec['map']:7s} | {spec['player']:9s} | {written}f ({dur:.2f}s)", flush=True)
        row = dict(spec)
        row.update({"clean_file": f"{spec['id']}.mp4", "frames_30fps": written, "dur_sec": dur, "res": "1920x1080"})
        meta_rows.append(row)

    with open(os.path.join(RES_DIR, "pro_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta_rows, f, indent=2, ensure_ascii=False)
    with open(os.path.join(RES_DIR, "pro_metadata.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(meta_rows[0].keys()))
        w.writeheader()
        w.writerows(meta_rows)
    return meta_rows


def decode_video_u8_224(mp4_p):
    cap = cv2.VideoCapture(mp4_p)
    frames = []
    while True:
        ret, frm = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(cv2.resize(frm, (224, 224)), cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(frames).astype(np.uint8)


def extract_windows_low_vram(u8_rgb, extractor, cls_head=None, batch_size=16):
    """Slices 16-frame stride-8 windows on CPU and runs I3D in small GPU batches (<1.5 GB VRAM)."""
    n = len(u8_rgb)
    win_starts = list(range(0, max(0, n - 16 + 1), 8))
    last_c = win_starts[-1] + 8 if win_starts else 0
    v_cpu = (torch.from_numpy(u8_rgb).to(dtype=torch.float32) / 255.0).permute(3, 0, 1, 2)  # CPU (3, N, 224, 224)
    ws = [v_cpu[:, i:i + 16] for i in win_starts]
    if not ws or last_c < n:
        ws.append(v_cpu[:, -16:] if n >= 16 else torch.cat([v_cpu, torch.zeros((3, 16 - n, 224, 224))], dim=1))

    f_list, p_list = [], []
    with torch.inference_mode():
        for b0 in range(0, len(ws), batch_size):
            batch_t = torch.stack(ws[b0:b0 + batch_size], dim=0).to(device, non_blocking=True)
            if cls_head is not None:
                bb = extractor.backbone(batch_t)
                f_list.append(extractor.fc(extractor.pool(bb).flatten(1)).cpu())
                p_list.append(torch.softmax(cls_head(bb), dim=-1)[:, 1].cpu())
            else:
                f_list.append(extractor(batch_t).cpu())
    feats = torch.cat(f_list, dim=0).numpy()
    probs = torch.cat(p_list, dim=0).numpy() if cls_head is not None else None
    return feats, probs


def extract_all_model_features(meta_rows):
    for d in [FEAT_V2_DIR, FEAT_V1_DIR, FEAT_ORIG_DIR]:
        os.makedirs(d, exist_ok=True)

    direct_p = os.path.join(RES_DIR, "pro_direct_i3d_v2.json")
    direct_scores = json.load(open(direct_p, encoding="utf-8")) if os.path.exists(direct_p) else {}
    hud_rects = [[int(round(224 * v)) for v in b] for b in HUD_BOXES_NORM]

    def mask_u8(u8):
        mean_rgb = u8.mean(axis=(0, 1, 2), keepdims=True).astype(np.uint8)
        out = u8.copy()
        for ry1, ry2, rx1, rx2 in hud_rects:
            out[:, ry1:ry2, rx1:rx2, :] = mean_rgb
        return out

    # Pass 1: v2 + Direct I3D v2
    todo_v2 = [r for r in meta_rows if not (os.path.exists(os.path.join(FEAT_V2_DIR, f"{r['id']}.npy")) and r["id"] in direct_scores)]
    if todo_v2:
        ext_v2, head_v2, _ = load_i3d_pair(os.path.join(DEB_V2_DIR, "best_i3d_hud_masked_v2.pth"))
        for r in todo_v2:
            pid = r["id"]
            u8 = mask_u8(decode_video_u8_224(os.path.join(PRO_DIR, r["clean_file"])))
            f2, p2 = extract_windows_low_vram(u8, ext_v2, cls_head=head_v2, batch_size=16)
            np.save(os.path.join(FEAT_V2_DIR, f"{pid}.npy"), f2)
            direct_scores[pid] = p2.tolist()
            with open(direct_p, "w", encoding="utf-8") as f:
                json.dump(direct_scores, f)
            print(f"  [Extract v2] {pid} ({r['player']}, {r['map']}): {len(u8)}f -> T={len(f2)} | DirectI3D max={p2.max():.3f}, mean={p2.mean():.3f}", flush=True)
        del ext_v2, head_v2
        torch.cuda.empty_cache()

    # Pass 2: v1 (Exp 10)
    todo_v1 = [r for r in meta_rows if not os.path.exists(os.path.join(FEAT_V1_DIR, f"{r['id']}.npy"))]
    if todo_v1:
        ext_v1, _, _ = load_i3d_pair(os.path.join(DEB_DIR, "best_i3d_hud_masked.pth"))
        for r in todo_v1:
            pid = r["id"]
            u8 = mask_u8(decode_video_u8_224(os.path.join(PRO_DIR, r["clean_file"])))
            f1, _ = extract_windows_low_vram(u8, ext_v1, batch_size=16)
            np.save(os.path.join(FEAT_V1_DIR, f"{pid}.npy"), f1)
            print(f"  [Extract v1] {pid}: T={len(f1)}", flush=True)
        del ext_v1
        torch.cuda.empty_cache()

    # Pass 3: Orig FT=1 (Unmasked)
    todo_orig = [r for r in meta_rows if not os.path.exists(os.path.join(FEAT_ORIG_DIR, f"{r['id']}.npy"))]
    if todo_orig:
        ext_orig = load_local_i3d(ft_flag=1).to(device).eval()
        for r in todo_orig:
            pid = r["id"]
            u8 = decode_video_u8_224(os.path.join(PRO_DIR, r["clean_file"]))
            fo, _ = extract_windows_low_vram(u8, ext_orig, batch_size=16)
            np.save(os.path.join(FEAT_ORIG_DIR, f"{pid}.npy"), fo)
            print(f"  [Extract Orig] {pid}: T={len(fo)}", flush=True)
        del ext_orig
        torch.cuda.empty_cache()

    return direct_scores


def load_5fold_wsad(ckpt_tmpl):
    nets = []
    for fidx in range(5):
        net = WSAD(1024, "Test", 60, 60, 16).to(device)
        net.load_state_dict(torch.load(ckpt_tmpl.format(fidx), map_location=device, weights_only=True))
        net.eval()
        nets.append(net)
    return nets


def count_contiguous_episodes(binary_arr):
    episodes = []
    in_ep = False
    st = 0
    for i, val in enumerate(binary_arr):
        if val and not in_ep:
            in_ep = True
            st = i
        elif not val and in_ep:
            in_ep = False
            episodes.append((st, i - 1))
    if in_ep:
        episodes.append((st, len(binary_arr) - 1))
    return episodes


def run_evaluation(meta_rows, direct_scores):
    models_to_eval = {
        "v2_UR_DMU_seg16 (Proposed)": (FEAT_V2_DIR, os.path.join(DEB_DIR, "v2_ur_dmu_s16_fold{}.pkl")),
        "v2_UR_DMU_seg1": (FEAT_V2_DIR, os.path.join(DEB_DIR, "v2_ur_dmu_s1_fold{}.pkl")),
        "Exp10_UR_DMU_v1": (FEAT_V1_DIR, os.path.join(DEB_DIR, "ur_dmu_hud_masked_fold{}.pkl")),
        "Orig_Biased_FT1_UR_DMU": (FEAT_ORIG_DIR, os.path.join(ORIG_DIR, "cs2_feat_8_ft1_fold{}.pkl")),
    }

    total_sec = sum(r["dur_sec"] for r in meta_rows)
    total_hours = total_sec / 3600.0
    print(f"\n========== HLTV Pro Evaluation ({len(meta_rows)} rounds, {total_sec:.1f}s = {total_hours:.3f} hrs) ==========", flush=True)

    full_results = {"total_sec": total_sec, "total_hours": total_hours, "n_rounds": len(meta_rows), "models": {}}

    # Store top scoring clips for Proposed v2 visual inspection
    proposed_top_clips = []

    for mname, (fdir, ckpt_t) in models_to_eval.items():
        nets = load_5fold_wsad(ckpt_t)

        # Evaluate both Mode A (Untrimmed Full-Round) and Mode B (Non-overlapping 4s clips, 15 segs = 128 frames = 4.27s)
        round_untrimmed = []
        clip_records = []
        per_fold_clip_scores = [[] for _ in range(5)]

        for r in meta_rows:
            pid = r["id"]
            feat_np = np.load(os.path.join(fdir, f"{pid}.npy"))
            feat_t = torch.from_numpy(feat_np).to(device, dtype=torch.float32)

            # Mode A: Untrimmed full-round sequence
            with torch.inference_mode():
                fold_seqs = [net(feat_t.unsqueeze(0))["frame"].squeeze(0).cpu().numpy() for net in nets]
            ens_seq = np.mean(fold_seqs, axis=0)
            eps_05 = count_contiguous_episodes(ens_seq > 0.50)
            eps_066 = count_contiguous_episodes(ens_seq > 0.66)

            # Mode B: Non-overlapping 4-second clips (15 stride-8 windows = 128 frames = 4.27s, closest to CV clips ~4-8s)
            clip_len_segs = 15
            c_starts = list(range(0, max(1, len(feat_np) - clip_len_segs + 1), clip_len_segs))
            r_clip_scores = []
            for ci, s0 in enumerate(c_starts):
                sub_np = feat_np[s0:s0 + clip_len_segs]
                if len(sub_np) < 8 and ci > 0:
                    continue
                sub_t = torch.from_numpy(sub_np).to(device, dtype=torch.float32)
                with torch.inference_mode():
                    # Match CV evaluate_loader: res["frame"].mean(0).max()
                    f_maxes = [float(net(sub_t.unsqueeze(0))["frame"].mean(0).max().item()) for net in nets]
                for fi in range(5):
                    per_fold_clip_scores[fi].append(f_maxes[fi])
                ens_c = float(np.mean(f_maxes))
                t0_sec = round(s0 * 8 / 30.0, 2)
                t1_sec = round(min(r["dur_sec"], (s0 + len(sub_np) - 1) * 8 / 30.0 + 16 / 30.0), 2)
                r_clip_scores.append(ens_c)
                rec = {
                    "round": pid, "player": r["player"], "map": r["map"],
                    "clip_idx": ci, "t0": t0_sec, "t1": t1_sec,
                    "score_ens": ens_c, "fold_scores": f_maxes,
                }
                clip_records.append(rec)
                if mname.startswith("v2_UR_DMU_seg16"):
                    proposed_top_clips.append(rec)

            round_mean_clip = float(np.mean(r_clip_scores)) if r_clip_scores else 0.0
            round_frac_05 = float(np.mean(np.array(r_clip_scores) > 0.50)) if r_clip_scores else 0.0
            round_untrimmed.append({
                "id": pid, "player": r["player"], "team": r["team"], "map": r["map"], "dur_sec": r["dur_sec"],
                "n_segs": len(feat_np), "n_clips": len(r_clip_scores),
                "seq_max": float(ens_seq.max()), "seq_mean": float(ens_seq.mean()),
                "seq_frac_05": float((ens_seq > 0.50).mean()), "seq_frac_066": float((ens_seq > 0.66).mean()),
                "seq_episodes_05": len(eps_05), "seq_episodes_066": len(eps_066),
                "clip_max": float(np.max(r_clip_scores)), "clip_mean": round_mean_clip,
                "clip_frac_gt_05": round_frac_05,
                "round_fp_mean_05": int(round_mean_clip > 0.50),
                "round_fp_mean_066": int(round_mean_clip > 0.66),
                "round_fp_maj_05": int(round_frac_05 > 0.50),
            })

        all_ens_c = np.array([c["score_ens"] for c in clip_records])
        n_clips = len(all_ens_c)
        fold_fpr05 = [float((np.array(per_fold_clip_scores[fi]) > 0.50).mean() * 100.0) for fi in range(5)]
        fold_fpr066 = [float((np.array(per_fold_clip_scores[fi]) > 0.66).mean() * 100.0) for fi in range(5)]

        tot_eps_05 = sum(x["seq_episodes_05"] for x in round_untrimmed)
        tot_eps_066 = sum(x["seq_episodes_066"] for x in round_untrimmed)
        rnd_fp_mean05 = sum(x["round_fp_mean_05"] for x in round_untrimmed)
        rnd_fp_mean066 = sum(x["round_fp_mean_066"] for x in round_untrimmed)
        rnd_fp_maj05 = sum(x["round_fp_maj_05"] for x in round_untrimmed)

        # Player-level aggregation (14 unique pro players)
        by_p = defaultdict(list)
        for x in round_untrimmed:
            by_p[x["player"]].append(x["clip_mean"])
        player_means = {p: float(np.mean(v)) for p, v in by_p.items()}
        player_fp05 = sum(1 for v in player_means.values() if v > 0.50)

        m_summary = {
            "n_clips_4s": n_clips,
            "clip_ens_mean": float(all_ens_c.mean()),
            "clip_ens_fpr_05_pct": float((all_ens_c > 0.50).mean() * 100.0),
            "clip_ens_fpr_066_pct": float((all_ens_c > 0.66).mean() * 100.0),
            "clip_ens_fp_cnt_05": int((all_ens_c > 0.50).sum()),
            "clip_ens_fp_cnt_066": int((all_ens_c > 0.66).sum()),
            "clip_fold_fpr_05_mean": float(np.mean(fold_fpr05)),
            "clip_fold_fpr_05_std": float(np.std(fold_fpr05)),
            "clip_fold_fpr_066_mean": float(np.mean(fold_fpr066)),
            "clip_fold_fpr_066_std": float(np.std(fold_fpr066)),
            "clip_fp_per_hour_05": float((all_ens_c > 0.50).sum() / total_hours),
            "clip_fp_per_hour_066": float((all_ens_c > 0.66).sum() / total_hours),
            "seq_episodes_05": int(tot_eps_05),
            "seq_episodes_066": int(tot_eps_066),
            "seq_fp_per_hour_05": float(tot_eps_05 / total_hours),
            "seq_fp_per_hour_066": float(tot_eps_066 / total_hours),
            "round_fp_mean_05": f"{rnd_fp_mean05}/{len(meta_rows)} ({rnd_fp_mean05/len(meta_rows)*100:.2f}%)",
            "round_fp_mean_066": f"{rnd_fp_mean066}/{len(meta_rows)} ({rnd_fp_mean066/len(meta_rows)*100:.2f}%)",
            "round_fp_maj_05": f"{rnd_fp_maj05}/{len(meta_rows)} ({rnd_fp_maj05/len(meta_rows)*100:.2f}%)",
            "player_fp_05": f"{player_fp05}/{len(player_means)}",
            "rounds": round_untrimmed,
            "player_means": player_means,
        }
        full_results["models"][mname] = m_summary

        print(f"\n--- {mname} ---", flush=True)
        print(f"  4s Clip FPR@0.50: Ens={m_summary['clip_ens_fpr_05_pct']:.2f}% ({m_summary['clip_ens_fp_cnt_05']}/{n_clips}, {m_summary['clip_fp_per_hour_05']:.1f} FP/hr) | 5-Fold={m_summary['clip_fold_fpr_05_mean']:.2f}±{m_summary['clip_fold_fpr_05_std']:.2f}%", flush=True)
        print(f"  4s Clip FPR@0.66: Ens={m_summary['clip_ens_fpr_066_pct']:.2f}% ({m_summary['clip_ens_fp_cnt_066']}/{n_clips}, {m_summary['clip_fp_per_hour_066']:.1f} FP/hr) | 5-Fold={m_summary['clip_fold_fpr_066_mean']:.2f}±{m_summary['clip_fold_fpr_066_std']:.2f}%", flush=True)
        print(f"  Untrimmed Seq Alarms: @0.50={tot_eps_05} ({m_summary['seq_fp_per_hour_05']:.1f}/hr) | @0.66={tot_eps_066} ({m_summary['seq_fp_per_hour_066']:.1f}/hr)", flush=True)
        print(f"  Round-Level FP: Mean@0.50={m_summary['round_fp_mean_05']} | Mean@0.66={m_summary['round_fp_mean_066']} | Maj@0.50={m_summary['round_fp_maj_05']} | Player@0.50={m_summary['player_fp_05']}", flush=True)

        del nets
        torch.cuda.empty_cache()

    # Also summarize Direct I3D v2
    d_all = np.concatenate([np.array(direct_scores[r["id"]]) for r in meta_rows])
    full_results["models"]["v2_Direct_I3D"] = {
        "n_windows": int(len(d_all)),
        "mean_score": float(d_all.mean()),
        "win_fpr_05_pct": float((d_all > 0.50).mean() * 100.0),
        "win_fpr_066_pct": float((d_all > 0.66).mean() * 100.0),
        "round_mean_fp_05": f"{sum(np.mean(direct_scores[r['id']]) > 0.50 for r in meta_rows)}/{len(meta_rows)}",
    }
    print(f"\n--- v2_Direct_I3D ---", flush=True)
    print(f"  Window FPR@0.50={full_results['models']['v2_Direct_I3D']['win_fpr_05_pct']:.2f}% | Round Mean FP@0.50={full_results['models']['v2_Direct_I3D']['round_mean_fp_05']}", flush=True)

    # Save visual collage of Top-8 highest-scoring 4s pro clips from Proposed `v2_UR_DMU_seg16`
    proposed_top_clips.sort(key=lambda x: x["score_ens"], reverse=True)
    full_results["top_15_pro_clips_v2"] = proposed_top_clips[:15]
    top_rows = []
    for rec in proposed_top_clips[:8]:
        vp = os.path.join(PRO_DIR, f"{rec['round']}.mp4")
        cap = cv2.VideoCapture(vp)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        ts = np.linspace(rec["t0"], rec["t1"] - 0.1, 4)
        strip = []
        for t in ts:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(round(t * fps))))
            ret, frm = cap.read()
            if not ret:
                frm = np.zeros((180, 320, 3), dtype=np.uint8)
            else:
                frm = cv2.resize(frm, (320, 180))
            cv2.putText(frm, f"t={t:.1f}s", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            strip.append(frm)
        cap.release()
        lbl = np.zeros((180, 230, 3), dtype=np.uint8)
        cv2.putText(lbl, f"{rec['round']} ({rec['map']})", (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(lbl, f"Player: {rec['player']}", (8, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.putText(lbl, f"Score: {rec['score_ens']:.3f}", (8, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 165, 255) if rec['score_ens'] > 0.5 else (200, 200, 200), 2)
        cv2.putText(lbl, f"[{rec['t0']:.1f}-{rec['t1']:.1f}s]", (8, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
        top_rows.append(np.hstack([lbl] + strip))

    if top_rows:
        out_vis = os.path.join(RES_DIR, "pro_top8_scoring_clips.jpg")
        cv2.imwrite(out_vis, np.vstack(top_rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("Saved top scoring pro clips visual sheet:", out_vis, flush=True)

    out_json = os.path.join(RES_DIR, "pro_hltv_eval_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(full_results, f, indent=2, ensure_ascii=False)
    print("Saved full JSON:", out_json, flush=True)


if __name__ == "__main__":
    t_all = time.time()
    meta = prepare_clean_pro_videos()
    dp = extract_all_model_features(meta)
    run_evaluation(meta, dp)
    print(f"\nAll done in {time.time() - t_all:.1f}s.")
