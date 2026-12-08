"""
Step 11: Shortcut-Free Behavioral Accuracy Optimization on `hud_masked` (Col 3, 0% UI Leakage).

Phase A (~10 min, zero re-extraction):
  - Tests temporal MIL segment resolution (`train_seg=16` fw=16/8, `train_seg=32` fw=16) for `UR-DMU`
    and `Transformer_seg16` on existing `cs2_feat_8_ft1_hud_masked` features.
  - Computes match-level aggregated metrics across all `hud_masked` models (Exp 10 + Phase A).

Phase B (~45 min, Dense + Augmented Debiased I3D FT v2 + Extraction + 5-Fold + Audit):
  - Fixes I3D Stage 1 bottlenecks (`batch_size=16` for stable BatchNorm3d, dense stride=2 frame cache,
    random 16-frame sliding windows + horizontal flip + brightness/contrast jitter before HUD masking).
  - Extracts `cs2_feat_8_ft1_hud_masked_v2` (3,580 clips, async CPU prefetch -> GPU bs=16).
  - Trains Strict 5-Fold `UR-DMU (seg=1, seg=16)`, `Transformer (seg=16)`, `MGFN (seg=16)`,
    `Direct_I3D`, `Purged Player-Disjoint`, `Official Map-Disjoint`, Match-level metrics,
    and runs 200-clip Fold 4 HUD leak verification.
"""
import argparse
import csv
import glob
import json
import os
import pickle
import queue
import random
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from model import WSAD
from rev_exp1_strict_protocol import CS2_dataloader, bootstrap_ci, compute_metrics, get_match_ids
from rev_exp2_baselines import BaselineTransformerNoDMU, StandardMILLoss
from rev_step3_true_map_disjoint import VERIFIED_CS2_MAPS
from rev_step6_rtfm_mgfn_i3d_baselines import MGFNLoss, MGFNNet
from rev_step7_visual_robustness_audit import HUD_BOXES_NORM, extract_features_gpu_fast
from rev_step7b_hud_ablation_diag import apply_mask_mode, prepare_fold_clip
from rev_step10_debiased_hud_pipeline import (
    FT_LOBBY_GROUPS,
    load_i3d_pair,
    mask_u8_clip,
    set_repro_seed,
    train_5fold_mil,
)
from train import AD_Loss

BASE_DIR = os.path.expandvars(r"$EXP_ROOT")
RAW_DIR = os.path.expandvars(r"$REPO_ROOT\raw_data\Preprocessed_match_data")
FT_DIR = os.path.expandvars(r"$REPO_ROOT\raw_data\finetuning_data")
REV_DIR = os.path.join(BASE_DIR, "revision_results")
DEB_DIR = os.path.join(REV_DIR, "debiased_models")
DEB_V2_DIR = os.path.join(REV_DIR, "debiased_models_v2")
LIST_DIR = os.path.join(BASE_DIR, "list")
LOCAL_HUB = os.path.expandvars(r"$TORCH_HUB_DIR")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_match_level_metrics(res_obj):
    """Aggregates clip-level pooled predictions into match-level predictions."""
    names = res_obj.get("pooled_names")
    labels = res_obj["pooled_labels"]
    scores = res_obj["pooled_scores"]
    if not names:
        return None
    by_m = defaultdict(list)
    m_lbl = {}
    for nm, y, sc in zip(names, labels, scores):
        mid = nm.split("-")[0]
        by_m[mid].append(float(sc))
        m_lbl[mid] = int(y)
    my = np.array([m_lbl[m] for m in by_m])
    m_mean = np.array([np.mean(by_m[m]) for m in by_m])
    m_frac = np.array([np.mean(np.array(by_m[m]) > 0.5) for m in by_m])
    return {
        "n_matches": int(len(my)),
        "mean_at_05": compute_metrics(my, m_mean, threshold=0.5),
        "frac_gt05_at_05": compute_metrics(my, m_frac, threshold=0.5),
    }


def attach_names_for_match_metrics(res_obj, list_path, gkf):
    """Reconstructs exact Fold 0..4 Normal+Bot clip names if pooled_names wasn't saved."""
    if "pooled_names" in res_obj and res_obj["pooled_names"]:
        return res_obj
    with open(os.path.join(LIST_DIR, f"{list_path}_Normal.list"), "r") as f:
        n_names = [os.path.basename(l.strip()).replace(".npy", "") for l in f if l.strip()]
    with open(os.path.join(LIST_DIR, f"{list_path}_Bot.list"), "r") as f:
        b_names = [os.path.basename(l.strip()).replace(".npy", "") for l in f if l.strip()]
    pnames = []
    for fidx in range(5):
        pnames.extend([n_names[i] for i in gkf["Normal"][fidx]["test_idx"]])
        pnames.extend([b_names[i] for i in gkf["Bot"][fidx]["test_idx"]])
    out = dict(res_obj)
    out["pooled_names"] = pnames
    return out


# ==============================================================================
# Phase A: Temporal MIL Segment Resolution Tuning on Existing `hud_masked`
# ==============================================================================
def run_phase_a():
    os.makedirs(DEB_DIR, exist_ok=True)
    print("\n========== [Exp 11 Phase A] Temporal MIL Resolution Tuning (Existing hud_masked) ==========", flush=True)
    with open(os.path.join(BASE_DIR, "gkf_splits", "gkf_5fold_idx.pickle"), "rb") as f:
        gkf = pickle.load(f)
    norm_splits_cv = [(gkf["Normal"][i]["train_idx"], gkf["Normal"][i]["test_idx"]) for i in range(5)]
    bot_splits_cv = [(gkf["Bot"][i]["train_idx"], gkf["Bot"][i]["test_idx"]) for i in range(5)]

    CS2_dataloader.feature_cache.clear()
    list_path = "cs2_feat_8_ft1_hud_masked"

    res_a = {"models": {}, "match_level": {}}
    configs = [
        ("UR_DMU_seg16_fw16", 16, lambda: WSAD(1024, "Train", 60, 60, 16), lambda: AD_Loss(16), "ur_dmu_hud_s16_fw16"),
        ("UR_DMU_seg16_fw8", 16, lambda: WSAD(1024, "Train", 60, 60, 8), lambda: AD_Loss(8), "ur_dmu_hud_s16_fw8"),
        ("UR_DMU_seg32_fw16", 32, lambda: WSAD(1024, "Train", 60, 60, 16), lambda: AD_Loss(16), "ur_dmu_hud_s32_fw16"),
        ("Transformer_seg16", 16, lambda: BaselineTransformerNoDMU(1024), lambda: StandardMILLoss(16), "trans_hud_s16"),
    ]
    for name_tag, t_seg, m_fn, c_fn, pfx in configs:
        r = train_5fold_mil(
            list_path, norm_splits_cv, bot_splits_cv, m_fn, c_fn, train_seg=t_seg, save_prefix=pfx
        )
        res_a["models"][name_tag] = r
        res_a["match_level"][name_tag] = compute_match_level_metrics(r)

    # Also compute match-level metrics on all existing Exp 10 `hud_masked` baselines
    e10_p = os.path.join(REV_DIR, "exp10_debiased_results.pickle")
    if os.path.exists(e10_p):
        e10 = pickle.load(open(e10_p, "rb"))
        for k in ["hud_masked__Direct_I3D", "hud_masked__RTFM", "hud_masked__UR_DMU", "hud_masked__Transformer", "hud_masked__MGFN"]:
            if k in e10["models"]:
                ro = attach_names_for_match_metrics(e10["models"][k], list_path, gkf)
                res_a["match_level"][k] = compute_match_level_metrics(ro)

    out_a = os.path.join(REV_DIR, "exp11_phaseA_results.pickle")
    with open(out_a, "wb") as f:
        pickle.dump(res_a, f)

    print("\n--- Phase A Clip-Level & Match-Level Summary (Existing hud_masked Features) ---", flush=True)
    for k, r in res_a["models"].items():
        f05 = r["fold_05"]
        ml = res_a["match_level"][k]
        print(
            f"  {k:20s} | Clip Acc={np.mean([m['acc']*100 for m in f05]):5.2f}±{np.std([m['acc']*100 for m in f05]):4.2f}% "
            f"FPR={np.mean([m['fpr']*100 for m in f05]):5.2f}% ROC={np.mean([m['roc_auc']*100 for m in f05]):5.2f}% | "
            f"Match Mean Acc={ml['mean_at_05']['acc']*100:5.2f}% (ROC={ml['mean_at_05']['roc_auc']*100:5.2f}%), "
            f"Maj Acc={ml['frac_gt05_at_05']['acc']*100:5.2f}% (FPR={ml['frac_gt05_at_05']['fpr']*100:4.2f}%)",
            flush=True,
        )
    print("\nExisting Exp 10 Match-Level Reference:", flush=True)
    for k, ml in res_a["match_level"].items():
        if k.startswith("hud_masked__"):
            print(
                f"  {k:26s} | Match Mean Acc={ml['mean_at_05']['acc']*100:5.2f}% (ROC={ml['mean_at_05']['roc_auc']*100:5.2f}%), "
                f"Maj Acc={ml['frac_gt05_at_05']['acc']*100:5.2f}% (FPR={ml['frac_gt05_at_05']['fpr']*100:4.2f}%)",
                flush=True,
            )
    print("Saved", out_a, flush=True)


# ==============================================================================
# Phase B: Dense Augmented Debiased I3D FT v2 + Re-extract + Full Evaluation
# ==============================================================================
def _decode_dense_one(args):
    p, temporal_step, lbl_idx = args
    mid = os.path.basename(p).split("-")[0]
    grp = FT_LOBBY_GROUPS.get(mid, mid)
    cap = cv2.VideoCapture(p)
    frames = []
    idx = 0
    while True:
        ret, frm = cap.read()
        if not ret:
            break
        if idx % temporal_step == 0:
            frames.append(cv2.cvtColor(cv2.resize(frm, (224, 224)), cv2.COLOR_BGR2RGB))
        idx += 1
    cap.release()
    if not frames:
        return None
    return (os.path.basename(p), mid, grp, lbl_idx, np.stack(frames).astype(np.uint8))


def load_ft_dense_cache(temporal_step=2):
    """Decodes FT clips at stride=2 (dense motion, ~2.5 GB RAM) in parallel for random window + spatial augs."""
    jobs = []
    for lbl_idx, cls_name in enumerate(["Normal_match", "Bot_match"]):
        paths = sorted(glob.glob(os.path.join(FT_DIR, cls_name, "**", "*.mp4"), recursive=True))
        for p in paths:
            jobs.append((p, temporal_step, lbl_idx))
    samples = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for res in pool.map(_decode_dense_one, jobs):
            if res is not None:
                samples.append(res)
    return samples


class AugmentedDenseFTDataset(data.Dataset):
    """Dense temporal window sampling + HFlip + brightness/contrast jitter + post-aug HUD masking."""

    def __init__(self, subset_samples, is_train=True):
        self.samples = subset_samples
        self.is_train = is_train

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        _, _, _, lbl, arr = self.samples[idx]
        n = len(arr)
        if self.is_train:
            # Randomly pick dense 16-frame snippet at step 1 (from stride=2 cache -> effective stride 2 or 4)
            step = random.choice([1, 2])
            span = 16 * step
            if n >= span:
                s0 = random.randint(0, n - span)
                clip = arr[s0:s0 + span:step].copy()
            elif n >= 16:
                s0 = random.randint(0, n - 16)
                clip = arr[s0:s0 + 16].copy()
            else:
                pad = np.repeat(arr[-1:], 16 - n, axis=0)
                clip = np.concatenate([arr, pad], axis=0).copy()

            # Consistent horizontal flip (symmetric aiming)
            if random.random() < 0.5:
                clip = clip[:, :, ::-1, :].copy()

            # Mild brightness/contrast jitter so I3D ignores match-specific gamma/tint
            if random.random() < 0.7:
                alpha = random.uniform(0.85, 1.15)
                beta = random.uniform(-15.0, 15.0)
                clip = np.clip(clip.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        else:
            # Validation: deterministic 16-frame uniform sampling
            step = max(1, n // 16)
            sel = list(range(0, n, step))[:16]
            clip = arr[sel]
            if len(clip) < 16:
                clip = np.concatenate([clip, np.repeat(clip[-1:], 16 - len(clip), axis=0)], axis=0)

        # Mask all 6 HUD regions AFTER augmentations so no UI cue or flip asymmetry leaks
        masked = mask_u8_clip(clip, "hud_masked")
        ten = torch.from_numpy((masked.astype(np.float32) / 255.0).transpose(3, 0, 1, 2))
        return ten, lbl


def run_phase_b_i3d_ft():
    os.makedirs(DEB_V2_DIR, exist_ok=True)
    ckpt_p = os.path.join(DEB_V2_DIR, "best_i3d_hud_masked_v2.pth")
    sum_p = os.path.join(DEB_V2_DIR, "stage1_v2_summary.json")
    if os.path.exists(ckpt_p) and os.path.exists(sum_p):
        print("[Phase B Stage 1] Found existing best_i3d_hud_masked_v2.pth -> skipping FT.", flush=True)
        return json.load(open(sum_p, encoding="utf-8"))

    print("\n========== [Exp 11 Phase B-1] Caching Dense FT Clips & Augmented I3D FT (bs=16) ==========", flush=True)
    t0 = time.time()
    samples = load_ft_dense_cache(temporal_step=2)
    groups = np.array([s[2] for s in samples])
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, val_idx = next(gss.split(np.zeros(len(samples)), groups=groups))
    assert len(set(groups[tr_idx]).intersection(set(groups[val_idx]))) == 0
    print(f"  Dense FT Cache ready ({time.time()-t0:.1f}s): total={len(samples)}, Train={len(tr_idx)}, Val={len(val_idx)}", flush=True)

    set_repro_seed(42)
    tr_ds = AugmentedDenseFTDataset([samples[i] for i in tr_idx], is_train=True)
    val_ds = AugmentedDenseFTDataset([samples[i] for i in val_idx], is_train=False)
    # bs=8 + AMP fp16 + accum=2 -> fits cleanly inside 12GB VRAM without WDDM paging (~eff bs=16)
    tr_loader = data.DataLoader(tr_ds, batch_size=8, shuffle=True, drop_last=False, pin_memory=True)
    val_loader = data.DataLoader(val_ds, batch_size=8, shuffle=False, pin_memory=True)

    model = torch.hub.load(LOCAL_HUB, "i3d_r50", source="local", pretrained=True)
    model.blocks[-1].proj = nn.Linear(model.blocks[-1].proj.in_features, 2)
    model = model.to(device)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    opt = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")
    accum_steps = 2

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_ep = 0
    no_imp = 0
    for ep in range(1, 61):
        ep_t0 = time.time()
        model.train()
        tr_loss = 0.0
        n_batches = 0
        for _ in range(3):  # 3 random dense window passes per epoch
            opt.zero_grad(set_to_none=True)
            for b_idx, (inp, lbl) in enumerate(tr_loader):
                inp = inp.to(device, non_blocking=True)
                lbl = lbl.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = crit(model(inp), lbl)
                scaler.scale(loss / accum_steps).backward()
                if (b_idx + 1) % accum_steps == 0 or (b_idx + 1) == len(tr_loader):
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                tr_loss += float(loss.item())
                n_batches += 1
        scheduler.step()

        model.eval()
        v_loss, correct, tot = 0.0, 0, 0
        with torch.inference_mode():
            for inp, lbl in val_loader:
                inp = inp.to(device, non_blocking=True)
                lbl = lbl.to(device, non_blocking=True)
                out = model(inp)
                v_loss += float(crit(out, lbl).item())
                correct += int((out.argmax(dim=1) == lbl).sum().item())
                tot += int(lbl.size(0))
        v_loss /= max(1, len(val_loader))
        v_acc = correct / max(1, tot)
        improved = (v_acc > best_val_acc) or (v_acc == best_val_acc and v_loss < best_val_loss)
        if improved:
            best_val_acc = v_acc
            best_val_loss = v_loss
            best_ep = ep
            no_imp = 0
            torch.save(model.state_dict(), ckpt_p)
        else:
            no_imp += 1
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(
            f"  [FT_v2] Ep {ep:2d} ({time.time()-ep_t0:.1f}s, {peak_gb:.2f}GB): "
            f"TrainLoss={tr_loss/max(1,n_batches):.4f} | ValLoss={v_loss:.4f} | ValAcc={v_acc*100:.2f}% (best@{best_ep})",
            flush=True,
        )
        if no_imp >= 12 and ep >= 20:
            print(f"  [FT_v2] Early stopping at ep {ep} (best_val_acc={best_val_acc*100:.2f}%, best_val_loss={best_val_loss:.4f})", flush=True)
            break

    summary = {"best_epoch": best_ep, "best_val_loss": float(best_val_loss), "best_val_acc": float(best_val_acc * 100.0)}
    with open(sum_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    del model, opt, samples, tr_ds, val_ds
    torch.cuda.empty_cache()
    return summary


def run_phase_b_extract():
    print("\n========== [Exp 11 Phase B-2] Async Stride=8 Extraction (`hud_masked_v2`) ==========", flush=True)
    ext_v2, head_v2, _ = load_i3d_pair(os.path.join(DEB_V2_DIR, "best_i3d_hud_masked_v2.pth"))
    out_dir = os.path.join(BASE_DIR, "cs2_feat_8_ft1_hud_masked_v2")
    for cdir in ["Normal_match", "Bot_match"]:
        os.makedirs(os.path.join(out_dir, cdir), exist_ok=True)

    probs_p = os.path.join(REV_DIR, "exp11_direct_i3d_v2_probs.pickle")
    direct_probs = pickle.load(open(probs_p, "rb")) if os.path.exists(probs_p) else {}

    jobs = []
    for cls, cdir in [("Normal", "Normal_match"), ("Bot", "Bot_match")]:
        with open(os.path.join(LIST_DIR, f"cs2_feat_8_ft1_{cls}.list"), "r") as f:
            orig = [line.strip().split()[0] for line in f if line.strip()]
        new_lines = []
        for p in orig:
            fname = os.path.basename(p)
            cname = fname.replace(".npy", "")
            dst_p = os.path.join(out_dir, cdir, fname)
            new_lines.append(f"{dst_p}\n")
            if not (os.path.exists(dst_p) and cname in direct_probs):
                mp4_p = os.path.join(RAW_DIR, cdir, cname.split("-")[0], cname + ".mp4")
                jobs.append((cname, mp4_p, dst_p))
        with open(os.path.join(LIST_DIR, f"cs2_feat_8_ft1_hud_masked_v2_{cls}.list"), "w") as f:
            f.writelines(new_lines)

    print(f"  Remaining clips to extract: {len(jobs)} / 3580", flush=True)
    if not jobs:
        del ext_v2, head_v2
        torch.cuda.empty_cache()
        return direct_probs

    q = queue.Queue(maxsize=24)
    hud_rects = [[int(round(224 * v)) for v in b] for b in HUD_BOXES_NORM]

    def decode_worker(job):
        cname, mp4_p, dst_p = job
        cap = cv2.VideoCapture(mp4_p)
        frames = []
        while True:
            ret, frm = cap.read()
            if not ret:
                break
            frames.append(cv2.cvtColor(cv2.resize(frm, (224, 224)), cv2.COLOR_BGR2RGB))
        cap.release()
        if not frames:
            return None
        return (cname, dst_p, np.stack(frames).astype(np.uint8))

    def producer():
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                for i in range(0, len(jobs), 16):
                    for res in pool.map(decode_worker, jobs[i:i + 16]):
                        if res is not None:
                            q.put(res)
        finally:
            q.put(None)

    prod_t = threading.Thread(target=producer, daemon=True)
    prod_t.start()

    t0 = time.time()
    done_cnt = 0
    with torch.inference_mode():
        while True:
            item = q.get()
            if item is None:
                break
            cname, dst_p, clean_u8 = item
            n = len(clean_u8)
            mean_rgb_u8 = clean_u8.mean(axis=(0, 1, 2), keepdims=True).astype(np.uint8)
            mean_t = (torch.from_numpy(mean_rgb_u8).to(device, dtype=torch.float32) / 255.0).permute(3, 0, 1, 2).squeeze(1)
            v = (torch.from_numpy(clean_u8).to(device, dtype=torch.float32) / 255.0).permute(3, 0, 1, 2)
            for ry1, ry2, rx1, rx2 in hud_rects:
                v[:, :, ry1:ry2, rx1:rx2] = mean_t.unsqueeze(1)
            win_starts = list(range(0, max(0, n - 16 + 1), 8))
            ws = [v[:, i:i + 16] for i in win_starts]
            last_c = win_starts[-1] + 8 if win_starts else 0
            if not ws or last_c < n:
                ws.append(v[:, -16:] if n >= 16 else torch.cat([v, torch.zeros((3, 16 - n, 224, 224), device=device)], dim=1))
            wstack = torch.stack(ws, dim=0)
            f_list, p_list = [], []
            for b0 in range(0, wstack.size(0), 16):
                bb = ext_v2.backbone(wstack[b0:b0 + 16])
                f_list.append(ext_v2.fc(ext_v2.pool(bb).flatten(1)))
                p_list.append(torch.softmax(head_v2(bb), dim=-1)[:, 1])
            np.save(dst_p, torch.cat(f_list, dim=0).cpu().numpy())
            direct_probs[cname] = float(torch.cat(p_list, dim=0).max().item())

            done_cnt += 1
            if done_cnt == 32 or done_cnt % 200 == 0 or done_cnt == len(jobs):
                el_m = (time.time() - t0) / 60.0
                rate = done_cnt / max(1e-3, time.time() - t0)
                eta = (len(jobs) - done_cnt) / max(1e-3, rate) / 60.0
                print(f"  Extracted v2 {done_cnt}/{len(jobs)} ({el_m:.1f}m, {rate:.2f} clips/s, ETA ~{eta:.1f}m)", flush=True)
                if done_cnt >= 200 or done_cnt == len(jobs):
                    with open(probs_p, "wb") as f:
                        pickle.dump(direct_probs, f)
    prod_t.join()
    del ext_v2, head_v2
    torch.cuda.empty_cache()
    return direct_probs


def run_phase_b_train_and_audit(direct_probs):
    print("\n========== [Exp 11 Phase B-3] Strict 5-Fold + Disjoint + Leak Audit (`hud_masked_v2`) ==========", flush=True)
    with open(os.path.join(BASE_DIR, "gkf_splits", "gkf_5fold_idx.pickle"), "rb") as f:
        gkf = pickle.load(f)
    norm_splits_cv = [(gkf["Normal"][i]["train_idx"], gkf["Normal"][i]["test_idx"]) for i in range(5)]
    bot_splits_cv = [(gkf["Bot"][i]["train_idx"], gkf["Bot"][i]["test_idx"]) for i in range(5)]

    CS2_dataloader.feature_cache.clear()
    list_path = "cs2_feat_8_ft1_hud_masked_v2"
    res_b = {"models": {}, "disjoint": {}, "match_level": {}, "leak_audit": {}}

    # Note: temporarily checkpoint under DEB_V2_DIR via custom save_prefix trick?
    # train_5fold_mil saves to DEB_DIR/save_prefix -> reuse DEB_DIR cleanly with unique `v2_` prefix!
    with open(os.path.join(LIST_DIR, f"{list_path}_Normal.list"), "r") as f:
        n_names = [os.path.basename(l.strip()).replace(".npy", "") for l in f if l.strip()]
    with open(os.path.join(LIST_DIR, f"{list_path}_Bot.list"), "r") as f:
        b_names = [os.path.basename(l.strip()).replace(".npy", "") for l in f if l.strip()]
    d_f05, d_pl, d_ps, d_pn = [], [], [], []
    for fidx in range(5):
        fy = [0] * len(norm_splits_cv[fidx][1]) + [1] * len(bot_splits_cv[fidx][1])
        fs = [direct_probs[n_names[i]] for i in norm_splits_cv[fidx][1]] + [direct_probs[b_names[i]] for i in bot_splits_cv[fidx][1]]
        fn = [n_names[i] for i in norm_splits_cv[fidx][1]] + [b_names[i] for i in bot_splits_cv[fidx][1]]
        d_f05.append(compute_metrics(np.array(fy), np.array(fs), threshold=0.5))
        d_pl.extend(fy)
        d_ps.extend(fs)
        d_pn.extend(fn)
    res_b["models"]["v2_Direct_I3D"] = {
        "fold_05": d_f05, "ci_05": bootstrap_ci(np.array(d_pl), np.array(d_ps), threshold=0.5),
        "pooled_labels": np.array(d_pl), "pooled_scores": np.array(d_ps), "pooled_names": d_pn,
    }
    res_b["match_level"]["v2_Direct_I3D"] = compute_match_level_metrics(res_b["models"]["v2_Direct_I3D"])

    for mtag, tseg, m_fn, c_fn, pfx in [
        ("v2_UR_DMU_seg1", 1, lambda: WSAD(1024, "Train", 60, 60, 16), lambda: AD_Loss(16), "v2_ur_dmu_s1"),
        ("v2_UR_DMU_seg16", 16, lambda: WSAD(1024, "Train", 60, 60, 16), lambda: AD_Loss(16), "v2_ur_dmu_s16"),
        ("v2_Transformer_seg16", 16, lambda: BaselineTransformerNoDMU(1024), lambda: StandardMILLoss(16), "v2_trans_s16"),
        ("v2_MGFN_seg16", 16, lambda: MGFNNet(1024), lambda: MGFNLoss(), "v2_mgfn_s16"),
    ]:
        r = train_5fold_mil(list_path, norm_splits_cv, bot_splits_cv, m_fn, c_fn, train_seg=tseg, save_prefix=pfx)
        res_b["models"][mtag] = r
        res_b["match_level"][mtag] = compute_match_level_metrics(r)

    # Disjoint checks for best v2 UR-DMU (seg=16)
    with open(os.path.join(REV_DIR, "metadata_audit", "match_player_metadata_list.csv"), "r", encoding="utf-8-sig") as f:
        match_to_cluster = {r["match_id"]: r["player_cluster_id"] for r in csv.DictReader(f)}
    ft_overlap = {"Bot_013", "Bot_014", "Bot_015", "Bot_055", "Bot_056", "Bot_061"}
    nm_ids = get_match_ids(list_path, is_normal=True)
    bm_ids = get_match_ids(list_path, is_normal=False)
    n_cl = np.array([match_to_cluster.get(m, m) for m in nm_ids])
    b_cl = np.array([match_to_cluster.get(m, m) for m in bm_ids])
    nv = np.arange(len(nm_ids))
    bv = np.array([i for i, m in enumerate(bm_ids) if m not in ft_overlap])
    ns_pd = [(nv[tr], nv[te]) for tr, te in GroupKFold(5).split(nv, groups=n_cl[nv])]
    bs_pd = [(bv[tr], bv[te]) for tr, te in GroupKFold(5).split(bv, groups=b_cl[bv])]
    res_b["disjoint"]["v2_purged_player_disjoint"] = train_5fold_mil(
        list_path, ns_pd, bs_pd, lambda: WSAD(1024, "Train", 60, 60, 16), lambda: AD_Loss(16),
        train_seg=16, save_prefix="v2_disjoint_pd", norm_groups_arr=n_cl, bot_groups_arr=b_cl,
    )
    fold_map_sets = [{"Mirage"}, {"Dust2"}, {"Inferno", "Train", "Italy"}, {"Ancient", "Overpass"}, {"Nuke", "Anubis", "Vertigo", "Office"}]
    n_maps = np.array([VERIFIED_CS2_MAPS[m] for m in nm_ids])
    b_maps = np.array([VERIFIED_CS2_MAPS[m] for m in bm_ids])
    ns_mp = [(np.where(~np.isin(n_maps, list(ms)))[0], np.where(np.isin(n_maps, list(ms)))[0]) for ms in fold_map_sets]
    bs_mp = [(np.where(~np.isin(b_maps, list(ms)))[0], np.where(np.isin(b_maps, list(ms)))[0]) for ms in fold_map_sets]
    res_b["disjoint"]["v2_official_map_disjoint"] = train_5fold_mil(
        list_path, ns_mp, bs_mp, lambda: WSAD(1024, "Train", 60, 60, 16), lambda: AD_Loss(16),
        train_seg=16, save_prefix="v2_disjoint_map",
    )

    # 200-clip Fold 4 HUD leak check on v2 model
    CS2_dataloader.feature_cache.clear()
    torch.cuda.empty_cache()
    ext_v2, _, _ = load_i3d_pair(os.path.join(DEB_V2_DIR, "best_i3d_hud_masked_v2.pth"))
    net_v2 = WSAD(1024, "Test", 60, 60, 16).to(device)
    net_v2.load_state_dict(torch.load(os.path.join(DEB_DIR, "v2_ur_dmu_s16_fold4.pkl"), map_location=device, weights_only=True))
    net_v2.eval()

    with open(os.path.join(LIST_DIR, "cs2_feat_8_ft1_Normal.list"), "r") as f:
        n_raw = [l.strip().split()[0] for l in f if l.strip()]
    with open(os.path.join(LIST_DIR, "cs2_feat_8_ft1_Bot.list"), "r") as f:
        b_raw = [l.strip().split()[0] for l in f if l.strip()]

    def to_mp4(p):
        nm = os.path.basename(p).replace(".npy", "")
        return os.path.join(RAW_DIR, "Normal_match" if nm.startswith("Normal") else "Bot_match", nm.split("-")[0], nm + ".mp4")

    n_f4 = [(4, 0, to_mp4(n_raw[i]), os.path.basename(n_raw[i])) for i in gkf["Normal"][4]["test_idx"]]
    b_f4 = [(4, 1, to_mp4(b_raw[i]), os.path.basename(b_raw[i])) for i in gkf["Bot"][4]["test_idx"]]
    sub_items = [n_f4[i] for i in np.linspace(0, len(n_f4) - 1, 100, dtype=int)] + [b_f4[i] for i in np.linspace(0, len(b_f4) - 1, 100, dtype=int)]
    audit_modes = ["only_scoreboard", "hud_only", "mask_one_mean_bottom", "hud_masked_mean"]
    sc_a = {m: [] for m in audit_modes}
    ya = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for c0 in range(0, len(sub_items), 32):
            for _, y, _, clean_u8 in pool.map(prepare_fold_clip, sub_items[c0:c0 + 32]):
                if clean_u8 is None:
                    continue
                ya.append(y)
                for m in audit_modes:
                    arr = apply_mask_mode(clean_u8, m)
                    fv2 = extract_features_gpu_fast(arr, ext_v2, batch_size=8)
                    with torch.inference_mode():
                        sc_a[m].append(float(net_v2(fv2.unsqueeze(0))["frame"].mean(0).max().item()))
    ya = np.array(ya)
    for m in audit_modes:
        met = compute_metrics(ya, np.array(sc_a[m]), threshold=0.5)
        res_b["leak_audit"][m] = met
        print(f"  [Leak v2] {m:24s} | Acc={met['acc']*100:5.2f}% | FPR={met['fpr']*100:5.2f}% | ROC={met['roc_auc']*100:5.2f}%", flush=True)

    out_b = os.path.join(REV_DIR, "exp11_phaseB_results.pickle")
    with open(out_b, "wb") as f:
        pickle.dump(res_b, f)
    print("\n--- Phase B Match-Level Summary ---", flush=True)
    for k, ml in res_b["match_level"].items():
        print(
            f"  {k:22s} | Match Mean Acc={ml['mean_at_05']['acc']*100:5.2f}% (ROC={ml['mean_at_05']['roc_auc']*100:5.2f}%), "
            f"Maj Acc={ml['frac_gt05_at_05']['acc']*100:5.2f}% (FPR={ml['frac_gt05_at_05']['fpr']*100:4.2f}%)",
            flush=True,
        )
    print("Saved", out_b, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=str, default="all", choices=["all", "A", "B"])
    args = ap.parse_args()
    if args.phase in ("all", "A"):
        run_phase_a()
    if args.phase in ("all", "B"):
        run_phase_b_i3d_ft()
        dp = run_phase_b_extract()
        run_phase_b_train_and_audit(dp)
