"""
Step 10: Debiased HUD-Masked Training & Full Evaluation Pipeline
  - Mode 2 (Col 2): `sb_masked`  -- masks ONLY top-center Scoreboard with per-clip mean color (~92% real screen intact)
  - Mode 3 (Col 3): `hud_masked` -- masks ALL 6 CS2 HUD boxes with per-clip mean color (0% UI exposure)

Pipeline stages (fully resumable):
  Stage 1: Fine-tune fresh I3D backbones on `finetuning_data` masked frames (lobby-cluster disjoint Val split)
  Stage 2: Single-decode async CPU-prefetch -> GPU batched (`bs=16`) Stride=8 feature + logit extraction (3,580 clips)
  Stage 3: Strict 5-Fold Train/Val/Test (`UR-DMU`, `Transformer`, `RTFM`, `MGFN`, `Direct I3D`),
           Disjoint generalization (`Purged Player`, `Official 11-Map`), Cross-mask (`Col 2 -> Col 3`),
           and Fold 4 200-clip shortcut leak verification (`only_scoreboard`, `hud_only`, `mask_one_mean_bottom`).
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
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from feature_extraction_v2 import I3DFeatureExtractor
from model import WSAD
from options import init_args
from rev_exp1_strict_protocol import (
    CS2_dataloader,
    bootstrap_ci,
    compute_metrics,
    evaluate_loader,
    get_match_ids,
)
from rev_exp2_baselines import BaselineTransformerNoDMU, StandardMILLoss
from rev_step3_true_map_disjoint import VERIFIED_CS2_MAPS
from rev_step6_rtfm_mgfn_i3d_baselines import MGFNLoss, MGFNNet, RTFMLoss, RTFMNet
from rev_step7_visual_robustness_audit import HUD_BOXES_NORM, extract_features_gpu_fast
from rev_step7b_hud_ablation_diag import apply_mask_mode, prepare_fold_clip
from train import AD_Loss, train
import utils

BASE_DIR = os.path.expandvars(r"$EXP_ROOT")
RAW_DIR = os.path.expandvars(r"$REPO_ROOT\raw_data\Preprocessed_match_data")
FT_DIR = os.path.expandvars(r"$REPO_ROOT\raw_data\finetuning_data")
REV_DIR = os.path.join(BASE_DIR, "revision_results")
DEB_DIR = os.path.join(REV_DIR, "debiased_models")
LIST_DIR = os.path.join(BASE_DIR, "list")
LOCAL_HUB = os.path.expandvars(r"$TORCH_HUB_DIR")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Lobby-cluster mapping discovered in FT scoreboard inspection so FT Train/Val has 0 lobby overlap
FT_LOBBY_GROUPS = {
    "Bot_001": "FT_Bot_L1", "Bot_002": "FT_Bot_L1",
    "Bot_003": "FT_Bot_L2", "Bot_004": "FT_Bot_L2",
    "Bot_005": "FT_Bot_L3",
    "Bot_006": "FT_Bot_L4", "Bot_007": "FT_Bot_L4", "Bot_008": "FT_Bot_L4",
    "Bot_009": "FT_Bot_L5", "Bot_010": "FT_Bot_L5",
}


def set_repro_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_i3d_pair(weight_path=None):
    """Loads I3D classifier and wraps unified backbone + head + FC projection."""
    i3d_cls = torch.hub.load(LOCAL_HUB, "i3d_r50", source="local", pretrained=(weight_path is None))
    i3d_cls.blocks[-1].proj = nn.Linear(i3d_cls.blocks[-1].proj.in_features, 2)
    if weight_path is not None:
        i3d_cls.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=True))
    i3d_cls = i3d_cls.to(device).eval()

    extractor = I3DFeatureExtractor(i3d_cls, fc_weights_path=os.path.join(BASE_DIR, "fc_weights.pth")).to(device)
    extractor.eval()
    cls_head = i3d_cls.blocks[-1]
    return extractor, cls_head, i3d_cls


def mask_u8_clip(clean_u8, mode):
    """Masks 224x224 uint8 RGB clip (T, 224, 224, 3) cleanly with clip mean color."""
    out = clean_u8.copy()
    mean_rgb = clean_u8.mean(axis=(0, 1, 2), keepdims=True).astype(np.uint8)
    boxes = [HUD_BOXES_NORM[1]] if mode == "sb_masked" else HUD_BOXES_NORM
    for y1, y2, x1, x2 in boxes:
        ry1, ry2 = int(round(224 * y1)), int(round(224 * y2))
        rx1, rx2 = int(round(224 * x1)), int(round(224 * x2))
        out[:, ry1:ry2, rx1:rx2, :] = mean_rgb
    return out


# ==============================================================================
# Stage 1: Fine-tune Debiased I3D Models (`sb_masked` and `hud_masked`)
# ==============================================================================
def load_ft_uniform16_cache():
    """Decodes all 413 finetuning clips uniformly (16f, 224x224) once into RAM."""
    samples = []
    for lbl_idx, cls_name in enumerate(["Normal_match", "Bot_match"]):
        paths = sorted(glob.glob(os.path.join(FT_DIR, cls_name, "**", "*.mp4"), recursive=True))
        for p in paths:
            mid = os.path.basename(p).split("-")[0]
            grp = FT_LOBBY_GROUPS.get(mid, mid)
            cap = cv2.VideoCapture(p)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            step = max(1, total // 16)
            frames = []
            for f_idx in range(0, total, step):
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                ret, frm = cap.read()
                if not ret:
                    break
                frames.append(cv2.cvtColor(cv2.resize(frm, (224, 224)), cv2.COLOR_BGR2RGB))
                if len(frames) >= 16:
                    break
            cap.release()
            while len(frames) < 16:
                frames.append(np.zeros((224, 224, 3), dtype=np.uint8) if not frames else frames[0].copy())
            samples.append((os.path.basename(p), mid, grp, lbl_idx, np.stack(frames[:16]).astype(np.uint8)))
    return samples


class CachedTensorDS(data.Dataset):
    def __init__(self, tensors, labels):
        self.tensors = tensors
        self.labels = labels

    def __len__(self):
        return len(self.tensors)

    def __getitem__(self, idx):
        return self.tensors[idx], self.labels[idx]


def run_stage1_debiased_i3d_ft():
    os.makedirs(DEB_DIR, exist_ok=True)
    summary_p = os.path.join(DEB_DIR, "stage1_ft_summary.json")
    sb_ckpt = os.path.join(DEB_DIR, "best_i3d_sb_masked.pth")
    hud_ckpt = os.path.join(DEB_DIR, "best_i3d_hud_masked.pth")
    if os.path.exists(summary_p) and os.path.exists(sb_ckpt) and os.path.exists(hud_ckpt):
        print("[Stage 1] Found existing debiased I3D checkpoints -> skipping FT.", flush=True)
        return json.load(open(summary_p, encoding="utf-8"))

    print("\n========== [Stage 1/3] Caching 413 FT Clips & Fine-tuning Debiased I3D ==========", flush=True)
    t0 = time.time()
    samples = load_ft_uniform16_cache()
    groups = np.array([s[2] for s in samples])
    labels_all = np.array([s[3] for s in samples])
    raw_u8_all = [s[4] for s in samples]

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, val_idx = next(gss.split(np.zeros(len(samples)), groups=groups))
    tr_grps = set(groups[tr_idx])
    val_grps = set(groups[val_idx])
    assert len(tr_grps.intersection(val_grps)) == 0, "FT lobby overlap!"
    print(f"  FT Cache ready ({time.time()-t0:.1f}s): total={len(samples)}, Train={len(tr_idx)} ({len(tr_grps)} groups), Val={len(val_idx)} ({len(val_grps)} groups)", flush=True)

    summary = {}
    for mode, ckpt_p in [("sb_masked", sb_ckpt), ("hud_masked", hud_ckpt)]:
        if os.path.exists(ckpt_p):
            print(f"  [Skip FT] {ckpt_p} already exists.", flush=True)
            continue
        set_repro_seed(42)
        tensors = []
        for u8 in raw_u8_all:
            masked = mask_u8_clip(u8, mode)
            t = torch.from_numpy((masked.astype(np.float32) / 255.0).transpose(3, 0, 1, 2))
            tensors.append(t)

        tr_ds = CachedTensorDS([tensors[i] for i in tr_idx], [int(labels_all[i]) for i in tr_idx])
        val_ds = CachedTensorDS([tensors[i] for i in val_idx], [int(labels_all[i]) for i in val_idx])
        tr_loader = data.DataLoader(tr_ds, batch_size=2, shuffle=True)
        val_loader = data.DataLoader(val_ds, batch_size=4, shuffle=False)

        model = torch.hub.load(LOCAL_HUB, "i3d_r50", source="local", pretrained=True)
        model.blocks[-1].proj = nn.Linear(model.blocks[-1].proj.in_features, 2)
        model = model.to(device)
        crit = nn.CrossEntropyLoss()
        opt = optim.Adam(model.parameters(), lr=1e-4)

        best_val_loss = float("inf")
        best_val_acc = 0.0
        best_epoch = 0
        no_imp = 0
        t_m = time.time()
        for ep in range(1, 51):
            model.train()
            tr_loss = 0.0
            for inp, lbl in tr_loader:
                inp, lbl = inp.to(device), lbl.to(device)
                opt.zero_grad()
                loss = crit(model(inp), lbl)
                loss.backward()
                opt.step()
                tr_loss += float(loss.item())

            model.eval()
            v_loss, correct, tot = 0.0, 0, 0
            with torch.inference_mode():
                for inp, lbl in val_loader:
                    inp, lbl = inp.to(device), lbl.to(device)
                    out = model(inp)
                    v_loss += float(crit(out, lbl).item())
                    correct += int((out.argmax(dim=1) == lbl).sum().item())
                    tot += int(lbl.size(0))
            v_loss /= max(1, len(val_loader))
            v_acc = correct / max(1, tot)
            if v_loss < best_val_loss:
                best_val_loss = v_loss
                best_val_acc = v_acc
                best_epoch = ep
                no_imp = 0
                torch.save(model.state_dict(), ckpt_p)
            else:
                no_imp += 1
            if ep == 1 or ep % 5 == 0 or no_imp == 0:
                print(f"  [{mode}] Ep {ep:2d}: TrainLoss={tr_loss/len(tr_loader):.4f} | ValLoss={v_loss:.4f} | ValAcc={v_acc*100:.2f}% (best@{best_epoch})", flush=True)
            if no_imp >= 7:
                print(f"  [{mode}] Early stopping at epoch {ep} (best_val_loss={best_val_loss:.4f}, best_val_acc={best_val_acc*100:.2f}%)", flush=True)
                break
        summary[mode] = {
            "best_epoch": best_epoch,
            "best_val_loss": float(best_val_loss),
            "best_val_acc": float(best_val_acc * 100.0),
            "elapsed_sec": float(time.time() - t_m),
            "val_groups": sorted(val_grps),
        }
        del model, opt, tensors, tr_ds, val_ds, tr_loader, val_loader
        torch.cuda.empty_cache()
    with open(summary_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


# ==============================================================================
# Stage 2: Shared-Decode Async GPU Feature + Logit Extraction (3,580 clips)
# ==============================================================================
def run_stage2_shared_extraction():
    print("\n========== [Stage 2/3] Shared-Decode Async Stride=8 Extraction (Col 2 + Col 3) ==========", flush=True)
    modes = ["sb_masked", "hud_masked"]
    ext_sb, head_sb, cls_sb = load_i3d_pair(os.path.join(DEB_DIR, "best_i3d_sb_masked.pth"))
    ext_hud, head_hud, cls_hud = load_i3d_pair(os.path.join(DEB_DIR, "best_i3d_hud_masked.pth"))

    # Startup exactness check: unified backbone pass == reference I3DFeatureExtractor + full cls forward
    with torch.inference_mode():
        dx = torch.rand(4, 3, 16, 224, 224, device=device)
        bb = ext_sb.backbone(dx)
        f_uni = ext_sb.fc(ext_sb.pool(bb).flatten(1))
        f_ref = ext_sb(dx)
        l_uni = head_sb(bb)
        l_ref = cls_sb(dx)
        assert float((f_uni - f_ref).abs().max().item()) < 1e-5
        assert float((l_uni - l_ref).abs().max().item()) < 1e-5
    del cls_sb, cls_hud
    torch.cuda.empty_cache()

    sb_ry1, sb_ry2, sb_rx1, sb_rx2 = [int(round(224 * v)) for v in HUD_BOXES_NORM[1]]
    hud_rects = [[int(round(224 * v)) for v in b] for b in HUD_BOXES_NORM]

    # Equivalence check between GPU mean-fill masking and CPU mask_u8_clip
    dummy_u8 = np.random.randint(0, 255, (20, 224, 224, 3), dtype=np.uint8)
    cpu_sb = torch.from_numpy((mask_u8_clip(dummy_u8, "sb_masked").astype(np.float32) / 255.0).transpose(3, 0, 1, 2)).to(device)
    cpu_hud = torch.from_numpy((mask_u8_clip(dummy_u8, "hud_masked").astype(np.float32) / 255.0).transpose(3, 0, 1, 2)).to(device)
    dm_t = (torch.from_numpy(dummy_u8.mean(axis=(0, 1, 2), keepdims=True).astype(np.uint8)).to(device, dtype=torch.float32) / 255.0).permute(3, 0, 1, 2).squeeze(1)
    dv = (torch.from_numpy(dummy_u8).to(device, dtype=torch.float32) / 255.0).permute(3, 0, 1, 2)
    dv_sb, dv_hud = dv.clone(), dv.clone()
    dv_sb[:, :, sb_ry1:sb_ry2, sb_rx1:sb_rx2] = dm_t.unsqueeze(1)
    for ry1, ry2, rx1, rx2 in hud_rects:
        dv_hud[:, :, ry1:ry2, rx1:rx2] = dm_t.unsqueeze(1)
    assert float((cpu_sb - dv_sb).abs().max().item()) < 1e-6
    assert float((cpu_hud - dv_hud).abs().max().item()) < 1e-6

    def read_orig_list(cls):
        with open(os.path.join(LIST_DIR, f"cs2_feat_8_ft1_{cls}.list"), "r") as f:
            return [line.strip().split()[0] for line in f if line.strip()]

    def npy_to_mp4(npy_p):
        name = os.path.basename(npy_p).replace(".npy", "")
        mid = name.split("-")[0]
        cdir = "Normal_match" if name.startswith("Normal") else "Bot_match"
        return os.path.join(RAW_DIR, cdir, mid, name + ".mp4")

    for m in modes:
        for cdir in ["Normal_match", "Bot_match"]:
            os.makedirs(os.path.join(BASE_DIR, f"cs2_feat_8_ft1_{m}", cdir), exist_ok=True)

    logits_ckpt_p = os.path.join(REV_DIR, "exp10_direct_i3d_probs.pickle")
    if os.path.exists(logits_ckpt_p):
        direct_probs = pickle.load(open(logits_ckpt_p, "rb"))
    else:
        direct_probs = {"sb_masked": {}, "hud_masked": {}}

    all_jobs = []
    list_rows = {m: {"Normal": [], "Bot": []} for m in modes}
    for cls, cdir in [("Normal", "Normal_match"), ("Bot", "Bot_match")]:
        orig = read_orig_list(cls)
        for p in orig:
            fname = os.path.basename(p)
            cname = fname.replace(".npy", "")
            p_sb = os.path.join(BASE_DIR, "cs2_feat_8_ft1_sb_masked", cdir, fname)
            p_hud = os.path.join(BASE_DIR, "cs2_feat_8_ft1_hud_masked", cdir, fname)
            list_rows["sb_masked"][cls].append(f"{p_sb}\n")
            list_rows["hud_masked"][cls].append(f"{p_hud}\n")
            need = not (
                os.path.exists(p_sb)
                and os.path.exists(p_hud)
                and cname in direct_probs["sb_masked"]
                and cname in direct_probs["hud_masked"]
            )
            if need:
                all_jobs.append((cls, cname, npy_to_mp4(p), p_sb, p_hud))

    for m in modes:
        for cls in ["Normal", "Bot"]:
            with open(os.path.join(LIST_DIR, f"cs2_feat_8_ft1_{m}_{cls}.list"), "w") as f:
                f.writelines(list_rows[m][cls])

    print(f"  Remaining clips to decode/extract: {len(all_jobs)} / 3580", flush=True)
    if not all_jobs:
        del ext_sb, ext_hud, head_sb, head_hud
        torch.cuda.empty_cache()
        return direct_probs

    q = queue.Queue(maxsize=20)
    SENTINEL = None

    def decode_worker(job):
        cls, cname, mp4_p, p_sb, p_hud = job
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
        return (cls, cname, p_sb, p_hud, np.stack(frames).astype(np.uint8))

    def producer():
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                for i in range(0, len(all_jobs), 16):
                    for res in pool.map(decode_worker, all_jobs[i:i + 16]):
                        if res is not None:
                            q.put(res)
        finally:
            q.put(SENTINEL)

    prod_t = threading.Thread(target=producer, daemon=True)
    prod_t.start()

    t0 = time.time()
    done_cnt = 0
    with torch.inference_mode():
        while True:
            item = q.get()
            if item is SENTINEL:
                break
            cls, cname, p_sb, p_hud, clean_u8 = item
            n = len(clean_u8)
            mean_rgb_u8 = clean_u8.mean(axis=(0, 1, 2), keepdims=True).astype(np.uint8)
            mean_t = torch.from_numpy(mean_rgb_u8).to(device=device, dtype=torch.float32) / 255.0
            mean_t = mean_t.permute(3, 0, 1, 2).squeeze(1)  # (3, 1, 1)

            vid_base = torch.from_numpy(clean_u8).to(device=device, dtype=torch.float32) / 255.0
            vid_base = vid_base.permute(3, 0, 1, 2)  # (3, N, 224, 224)

            def extract_one(extractor, head, rects):
                v = vid_base.clone()
                for ry1, ry2, rx1, rx2 in rects:
                    v[:, :, ry1:ry2, rx1:rx2] = mean_t.unsqueeze(1)
                win_starts = list(range(0, max(0, n - 16 + 1), 8))
                ws = [v[:, i:i + 16] for i in win_starts]
                last_c = win_starts[-1] + 8 if win_starts else 0
                if not ws or last_c < n:
                    last_w = v[:, -16:] if n >= 16 else torch.cat([v, torch.zeros((3, 16 - n, 224, 224), device=device)], dim=1)
                    ws.append(last_w)
                wstack = torch.stack(ws, dim=0)
                f_list, p_list = [], []
                for b0 in range(0, wstack.size(0), 16):
                    bb = extractor.backbone(wstack[b0:b0 + 16])
                    f_list.append(extractor.fc(extractor.pool(bb).flatten(1)))
                    p_list.append(torch.softmax(head(bb), dim=-1)[:, 1])
                feats = torch.cat(f_list, dim=0).cpu().numpy()
                prob_max = float(torch.cat(p_list, dim=0).max().item())
                return feats, prob_max

            feats_sb, prob_sb = extract_one(ext_sb, head_sb, [(sb_ry1, sb_ry2, sb_rx1, sb_rx2)])
            feats_hud, prob_hud = extract_one(ext_hud, head_hud, hud_rects)

            np.save(p_sb, feats_sb)
            np.save(p_hud, feats_hud)
            direct_probs["sb_masked"][cname] = prob_sb
            direct_probs["hud_masked"][cname] = prob_hud

            done_cnt += 1
            if done_cnt == 32 or done_cnt % 200 == 0 or done_cnt == len(all_jobs):
                el_min = (time.time() - t0) / 60.0
                rate = done_cnt / max(1e-3, time.time() - t0)
                eta = (len(all_jobs) - done_cnt) / max(1e-3, rate) / 60.0
                print(f"  Extracted {done_cnt}/{len(all_jobs)} clips ({el_min:.1f}m elapsed, {rate:.2f} clips/s, ETA ~{eta:.1f}m)", flush=True)
                if done_cnt >= 200 or done_cnt == len(all_jobs):
                    with open(logits_ckpt_p, "wb") as f:
                        pickle.dump(direct_probs, f)

    prod_t.join()
    del ext_sb, ext_hud, head_sb, head_hud
    torch.cuda.empty_cache()
    return direct_probs


# ==============================================================================
# Stage 3: Strict 5-Fold MIL + Disjoint + Cross-Mask + Shortcut Leak Audit
# ==============================================================================
def cache_eval_tensors(loader):
    items = []
    for feat, lbl, name in loader:
        items.append((feat.to(device), int(lbl), name[0]))
    return items


def eval_cached(net, cached_items):
    net.eval()
    net.flag = "Test"
    labels, scores, names = [], [], []
    with torch.inference_mode():
        for feat_g, lbl, name in cached_items:
            sc = float(net(feat_g)["frame"].mean(0).max().item())
            labels.append(lbl)
            scores.append(sc)
            names.append(name)
    return np.array(labels), np.array(scores), names


def train_5fold_mil(list_path, norm_splits_tv, bot_splits_tv, model_fn, crit_fn, train_seg=1, save_prefix=None, norm_groups_arr=None, bot_groups_arr=None):
    """Unified Strict Train/Val/Test 5-Fold trainer with GPU-cached Val/Test eval for speed."""
    args = init_args()
    lr_list = eval(args["lr"])
    num_iters = len(lr_list)
    norm_m_ids = norm_groups_arr if norm_groups_arr is not None else get_match_ids(list_path, is_normal=True)
    bot_m_ids = bot_groups_arr if bot_groups_arr is not None else get_match_ids(list_path, is_normal=False)

    fold_05 = []
    pooled_labels, pooled_scores, pooled_names = [], [], []
    ckpts = []

    for fold_idx in range(5):
        n_tv, n_te = norm_splits_tv[fold_idx]
        b_tv, b_te = bot_splits_tv[fold_idx]

        test_cached = cache_eval_tensors(data.DataLoader(data.ConcatDataset([
            CS2_dataloader("Test", 16, 1024, list_path, n_te, is_normal=True),
            CS2_dataloader("Test", 16, 1024, list_path, b_te, is_normal=False),
        ]), batch_size=1, shuffle=False, num_workers=0))

        ckpt_p = os.path.join(DEB_DIR, f"{save_prefix}_fold{fold_idx}.pkl") if save_prefix else None
        if ckpt_p and os.path.exists(ckpt_p):
            net = model_fn().to(device)
            net.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True))
            best_val_acc = -1.0
            ckpts.append(ckpt_p)
            print(f"  [Resume] Loaded existing checkpoint {os.path.basename(ckpt_p)}", flush=True)
        else:
            gss_n = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args["seed"] + fold_idx)
            ntr, nval = next(gss_n.split(n_tv, groups=norm_m_ids[n_tv]))
            n_tr_idx, n_val_idx = n_tv[ntr], n_tv[nval]

            gss_b = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args["seed"] + fold_idx)
            btr, bval = next(gss_b.split(b_tv, groups=bot_m_ids[b_tv]))
            b_tr_idx, b_val_idx = b_tv[btr], b_tv[bval]

            utils.set_seed(args["seed"] + fold_idx)
            worker_init_fn = np.random.seed(args["seed"] + fold_idx)
            net = model_fn().to(device)
            criterion = crit_fn()
            optimizer = torch.optim.Adam(net.parameters(), lr=lr_list[0], betas=(0.9, 0.999), weight_decay=0.00005)

            n_tr_l = data.DataLoader(CS2_dataloader("Train", train_seg, 1024, list_path, n_tr_idx, is_normal=True), batch_size=64, shuffle=True, num_workers=0, worker_init_fn=worker_init_fn, drop_last=True)
            b_tr_l = data.DataLoader(CS2_dataloader("Train", train_seg, 1024, list_path, b_tr_idx, is_normal=False), batch_size=64, shuffle=True, num_workers=0, worker_init_fn=worker_init_fn, drop_last=True)
            val_cached = cache_eval_tensors(data.DataLoader(data.ConcatDataset([
                CS2_dataloader("Test", 16, 1024, list_path, n_val_idx, is_normal=True),
                CS2_dataloader("Test", 16, 1024, list_path, b_val_idx, is_normal=False),
            ]), batch_size=1, shuffle=False, num_workers=0))

            best_val_acc, best_val_f1, best_state = -1.0, -1.0, None
            n_it, b_it = iter(n_tr_l), iter(b_tr_l)
            for step in range(1, num_iters + 1):
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_list[step - 1]
                if (step - 1) % len(n_tr_l) == 0:
                    n_it = iter(n_tr_l)
                if (step - 1) % len(b_tr_l) == 0:
                    b_it = iter(b_tr_l)
                train(net, n_it, b_it, optimizer, criterion, step)
                if step % 50 == 0 and step > 5:
                    vy, vs, _ = eval_cached(net, val_cached)
                    vm = compute_metrics(vy, vs, threshold=0.5)
                    if (vm["acc"] > best_val_acc) or (vm["acc"] == best_val_acc and vm["f1"] > best_val_f1):
                        best_val_acc = vm["acc"]
                        best_val_f1 = vm["f1"]
                        best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}

            net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            if ckpt_p:
                torch.save(best_state, ckpt_p)
                ckpts.append(ckpt_p)
            del val_cached, criterion, optimizer

        ty, ts, tn = eval_cached(net, test_cached)
        m05 = compute_metrics(ty, ts, threshold=0.5)
        m05["best_val_acc"] = float(best_val_acc)
        fold_05.append(m05)
        pooled_labels.extend(ty.tolist())
        pooled_scores.extend(ts.tolist())
        pooled_names.extend(tn)
        del test_cached, net
        torch.cuda.empty_cache()

    py, ps = np.array(pooled_labels), np.array(pooled_scores)
    print(f"  Done [{list_path} | {save_prefix or 'disjoint'} | seg={train_seg}]: Acc={np.mean([m['acc']*100 for m in fold_05]):.2f}±{np.std([m['acc']*100 for m in fold_05]):.2f}%, FPR={np.mean([m['fpr']*100 for m in fold_05]):.2f}%, ROC={np.mean([m['roc_auc']*100 for m in fold_05]):.2f}%", flush=True)
    return {
        "fold_05": fold_05,
        "ci_05": bootstrap_ci(py, ps, threshold=0.5),
        "pooled_labels": py,
        "pooled_scores": ps,
        "pooled_names": pooled_names,
        "ckpts": ckpts,
    }


def run_stage3_train_and_audit(direct_probs):
    print("\n========== [Stage 3/3] Training Debiased 5-Fold Models & Shortcut Leak Audit ==========", flush=True)
    with open(os.path.join(BASE_DIR, "gkf_splits", "gkf_5fold_idx.pickle"), "rb") as f:
        gkf = pickle.load(f)
    norm_splits_cv = [(gkf["Normal"][i]["train_idx"], gkf["Normal"][i]["test_idx"]) for i in range(5)]
    bot_splits_cv = [(gkf["Bot"][i]["train_idx"], gkf["Bot"][i]["test_idx"]) for i in range(5)]

    # Disjoint cluster definitions matching rev_step1 and rev_step3
    with open(os.path.join(REV_DIR, "metadata_audit", "match_player_metadata_list.csv"), "r", encoding="utf-8-sig") as f:
        match_to_cluster = {r["match_id"]: r["player_cluster_id"] for r in csv.DictReader(f)}
    ft_overlap_matches = {"Bot_013", "Bot_014", "Bot_015", "Bot_055", "Bot_056", "Bot_061"}
    fold_map_sets = [
        {"Mirage"},
        {"Dust2"},
        {"Inferno", "Train", "Italy"},
        {"Ancient", "Overpass"},
        {"Nuke", "Anubis", "Vertigo", "Office"},
    ]

    all_res = {"models": {}, "cross_eval_sb_to_hud": {}, "disjoint": {}, "leak_audit": {}}

    for mode in ["sb_masked", "hud_masked"]:
        CS2_dataloader.feature_cache.clear()
        list_path = f"cs2_feat_8_ft1_{mode}"

        # Direct FT-I3D
        with open(os.path.join(LIST_DIR, f"{list_path}_Normal.list"), "r") as f:
            n_names = [os.path.basename(l.strip()).replace(".npy", "") for l in f if l.strip()]
        with open(os.path.join(LIST_DIR, f"{list_path}_Bot.list"), "r") as f:
            b_names = [os.path.basename(l.strip()).replace(".npy", "") for l in f if l.strip()]
        d_f05, d_pl, d_ps = [], [], []
        for fidx in range(5):
            fy = [0] * len(norm_splits_cv[fidx][1]) + [1] * len(bot_splits_cv[fidx][1])
            fs = [direct_probs[mode][n_names[i]] for i in norm_splits_cv[fidx][1]] + [direct_probs[mode][b_names[i]] for i in bot_splits_cv[fidx][1]]
            d_f05.append(compute_metrics(np.array(fy), np.array(fs), threshold=0.5))
            d_pl.extend(fy)
            d_ps.extend(fs)
        all_res["models"][f"{mode}__Direct_I3D"] = {
            "fold_05": d_f05,
            "ci_05": bootstrap_ci(np.array(d_pl), np.array(d_ps), threshold=0.5),
            "pooled_labels": np.array(d_pl),
            "pooled_scores": np.array(d_ps),
        }

        # UR-DMU, Transformer, RTFM, MGFN
        all_res["models"][f"{mode}__UR_DMU"] = train_5fold_mil(
            list_path, norm_splits_cv, bot_splits_cv,
            lambda: WSAD(1024, "Train", 60, 60, 16), lambda: AD_Loss(16),
            train_seg=1, save_prefix=f"ur_dmu_{mode}",
        )
        all_res["models"][f"{mode}__Transformer"] = train_5fold_mil(
            list_path, norm_splits_cv, bot_splits_cv,
            lambda: BaselineTransformerNoDMU(1024), lambda: StandardMILLoss(16),
            train_seg=1, save_prefix=f"trans_{mode}",
        )
        all_res["models"][f"{mode}__RTFM"] = train_5fold_mil(
            list_path, norm_splits_cv, bot_splits_cv,
            lambda: RTFMNet(1024), lambda: RTFMLoss(),
            train_seg=16, save_prefix=f"rtfm_{mode}",
        )
        all_res["models"][f"{mode}__MGFN"] = train_5fold_mil(
            list_path, norm_splits_cv, bot_splits_cv,
            lambda: MGFNNet(1024), lambda: MGFNLoss(),
            train_seg=16, save_prefix=f"mgfn_{mode}",
        )

        # Disjoint evaluations for UR-DMU
        nm_ids = get_match_ids(list_path, is_normal=True)
        bm_ids = get_match_ids(list_path, is_normal=False)
        n_cl_full = np.array([match_to_cluster.get(m, m) for m in nm_ids])
        b_cl_full = np.array([match_to_cluster.get(m, m) for m in bm_ids])
        nv_idx = np.arange(len(nm_ids))
        bv_idx = np.array([i for i, m in enumerate(bm_ids) if m not in ft_overlap_matches])
        ns_pd = [(nv_idx[tr], nv_idx[te]) for tr, te in GroupKFold(5).split(nv_idx, groups=n_cl_full[nv_idx])]
        bs_pd = [(bv_idx[tr], bv_idx[te]) for tr, te in GroupKFold(5).split(bv_idx, groups=b_cl_full[bv_idx])]
        all_res["disjoint"][f"{mode}__purged_player_disjoint"] = train_5fold_mil(
            list_path, ns_pd, bs_pd,
            lambda: WSAD(1024, "Train", 60, 60, 16), lambda: AD_Loss(16),
            train_seg=1, save_prefix=f"disjoint_pd_{mode}", norm_groups_arr=n_cl_full, bot_groups_arr=b_cl_full,
        )

        n_maps = np.array([VERIFIED_CS2_MAPS[m] for m in nm_ids])
        b_maps = np.array([VERIFIED_CS2_MAPS[m] for m in bm_ids])
        ns_mp = [(np.where(~np.isin(n_maps, list(ms)))[0], np.where(np.isin(n_maps, list(ms)))[0]) for ms in fold_map_sets]
        bs_mp = [(np.where(~np.isin(b_maps, list(ms)))[0], np.where(np.isin(b_maps, list(ms)))[0]) for ms in fold_map_sets]
        all_res["disjoint"][f"{mode}__official_map_disjoint"] = train_5fold_mil(
            list_path, ns_mp, bs_mp,
            lambda: WSAD(1024, "Train", 60, 60, 16), lambda: AD_Loss(16),
            train_seg=1, save_prefix=f"disjoint_map_{mode}",
        )

    all_res.update(run_cross_and_leak_audit(direct_probs, gkf=gkf, norm_splits_cv=norm_splits_cv, bot_splits_cv=bot_splits_cv))

    out_p = os.path.join(REV_DIR, "exp10_debiased_results.pickle")
    with open(out_p, "wb") as f:
        pickle.dump(all_res, f)

    print("\n================ [EXP 10 SUMMARY: DEBIASED COL 2 & COL 3] ================", flush=True)
    for k, d_obj in list(all_res["models"].items()) + list(all_res["cross_eval_sb_to_hud"].items()) + list(all_res["disjoint"].items()):
        f05 = d_obj["fold_05"]
        print(f"  {k:34s} | Acc={np.mean([m['acc']*100 for m in f05]):6.2f}±{np.std([m['acc']*100 for m in f05]):4.2f}% | FPR={np.mean([m['fpr']*100 for m in f05]):5.2f}% | ROC={np.mean([m['roc_auc']*100 for m in f05]):6.2f}%", flush=True)
    print("\n--- Shortcut Leak Audit (200 Fold 4 clips) ---")
    for mtag, d_m in all_res["leak_audit"].items():
        for am, met in d_m.items():
            print(f"  {mtag:18s} | {am:22s} | Acc={met['acc']*100:6.2f}% | FPR={met['fpr']*100:6.2f}% | ROC={met['roc_auc']*100:6.2f}%", flush=True)
    print("\nSaved", out_p, flush=True)


def run_cross_and_leak_audit(direct_probs, gkf=None, norm_splits_cv=None, bot_splits_cv=None):
    """Evaluates Direct_I3D, Col 2->Col 3 cross-eval, and 200-clip Fold 4 HUD leak checks on saved models."""
    if gkf is None:
        with open(os.path.join(BASE_DIR, "gkf_splits", "gkf_5fold_idx.pickle"), "rb") as f:
            gkf = pickle.load(f)
        norm_splits_cv = [(gkf["Normal"][i]["train_idx"], gkf["Normal"][i]["test_idx"]) for i in range(5)]
        bot_splits_cv = [(gkf["Bot"][i]["train_idx"], gkf["Bot"][i]["test_idx"]) for i in range(5)]

    out = {"direct_i3d": {}, "cross_eval_sb_to_hud": {}, "leak_audit": {}}

    for mode in ["sb_masked", "hud_masked"]:
        list_path = f"cs2_feat_8_ft1_{mode}"
        with open(os.path.join(LIST_DIR, f"{list_path}_Normal.list"), "r") as f:
            n_names = [os.path.basename(l.strip()).replace(".npy", "") for l in f if l.strip()]
        with open(os.path.join(LIST_DIR, f"{list_path}_Bot.list"), "r") as f:
            b_names = [os.path.basename(l.strip()).replace(".npy", "") for l in f if l.strip()]
        d_f05, d_pl, d_ps = [], [], []
        for fidx in range(5):
            fy = [0] * len(norm_splits_cv[fidx][1]) + [1] * len(bot_splits_cv[fidx][1])
            fs = [direct_probs[mode][n_names[i]] for i in norm_splits_cv[fidx][1]] + [direct_probs[mode][b_names[i]] for i in bot_splits_cv[fidx][1]]
            d_f05.append(compute_metrics(np.array(fy), np.array(fs), threshold=0.5))
            d_pl.extend(fy)
            d_ps.extend(fs)
        out["direct_i3d"][mode] = {"fold_05": d_f05, "ci_05": bootstrap_ci(np.array(d_pl), np.array(d_ps), threshold=0.5)}
        print(f"  [Direct_I3D {mode:10s}] Acc={np.mean([m['acc']*100 for m in d_f05]):6.2f}±{np.std([m['acc']*100 for m in d_f05]):4.2f}% | FPR={np.mean([m['fpr']*100 for m in d_f05]):5.2f}% | ROC={np.mean([m['roc_auc']*100 for m in d_f05]):6.2f}%", flush=True)

    # Cross-evaluation: Col 2 (sb_masked)-trained UR_DMU & Transformer tested on Col 3 (hud_masked) features!
    CS2_dataloader.feature_cache.clear()
    for tag, cls_fn, pfx in [
        ("sb_URDMU_on_hud_test", lambda: WSAD(1024, "Test", 60, 60, 16), "ur_dmu_sb_masked"),
        ("sb_Transformer_on_hud_test", lambda: BaselineTransformerNoDMU(1024), "trans_sb_masked"),
    ]:
        c_f05, c_pl, c_ps = [], [], []
        for fidx in range(5):
            net = cls_fn().to(device)
            net.load_state_dict(torch.load(os.path.join(DEB_DIR, f"{pfx}_fold{fidx}.pkl"), map_location=device, weights_only=True))
            test_l = data.DataLoader(data.ConcatDataset([
                CS2_dataloader("Test", 16, 1024, "cs2_feat_8_ft1_hud_masked", norm_splits_cv[fidx][1], is_normal=True),
                CS2_dataloader("Test", 16, 1024, "cs2_feat_8_ft1_hud_masked", bot_splits_cv[fidx][1], is_normal=False),
            ]), batch_size=1, shuffle=False, num_workers=0)
            ty, ts, _ = evaluate_loader(net, test_l)
            c_f05.append(compute_metrics(ty, ts, threshold=0.5))
            c_pl.extend(ty.tolist())
            c_ps.extend(ts.tolist())
        out["cross_eval_sb_to_hud"][tag] = {"fold_05": c_f05, "ci_05": bootstrap_ci(np.array(c_pl), np.array(c_ps), threshold=0.5)}
        print(f"  [Cross {tag:26s}] Acc={np.mean([m['acc']*100 for m in c_f05]):6.2f}±{np.std([m['acc']*100 for m in c_f05]):4.2f}% | FPR={np.mean([m['fpr']*100 for m in c_f05]):5.2f}% | ROC={np.mean([m['roc_auc']*100 for m in c_f05]):6.2f}%", flush=True)

    CS2_dataloader.feature_cache.clear()
    torch.cuda.empty_cache()

    # Fold 4 200-clip shortcut leak verification on new Fold 4 UR-DMU models
    ext_sb, _, _ = load_i3d_pair(os.path.join(DEB_DIR, "best_i3d_sb_masked.pth"))
    ext_hud, _, _ = load_i3d_pair(os.path.join(DEB_DIR, "best_i3d_hud_masked.pth"))
    net_sb = WSAD(1024, "Test", 60, 60, 16).to(device)
    net_sb.load_state_dict(torch.load(os.path.join(DEB_DIR, "ur_dmu_sb_masked_fold4.pkl"), map_location=device, weights_only=True))
    net_sb.eval()
    net_hud = WSAD(1024, "Test", 60, 60, 16).to(device)
    net_hud.load_state_dict(torch.load(os.path.join(DEB_DIR, "ur_dmu_hud_masked_fold4.pkl"), map_location=device, weights_only=True))
    net_hud.eval()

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

    audit_modes = ["only_scoreboard", "hud_only", "mask_one_mean_bottom", "mask_one_mean_scoreboard", "hud_masked_mean"]
    sc_audit = {"sb_masked_model": {m: [] for m in audit_modes}, "hud_masked_model": {m: [] for m in audit_modes}}
    y_audit = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for c0 in range(0, len(sub_items), 32):
            for _, y, _, clean_u8 in pool.map(prepare_fold_clip, sub_items[c0:c0 + 32]):
                if clean_u8 is None:
                    continue
                y_audit.append(y)
                for m in audit_modes:
                    arr = apply_mask_mode(clean_u8, m)
                    fsb = extract_features_gpu_fast(arr, ext_sb, batch_size=8)
                    fhud = extract_features_gpu_fast(arr, ext_hud, batch_size=8)
                    with torch.inference_mode():
                        sc_audit["sb_masked_model"][m].append(float(net_sb(fsb.unsqueeze(0))["frame"].mean(0).max().item()))
                        sc_audit["hud_masked_model"][m].append(float(net_hud(fhud.unsqueeze(0))["frame"].mean(0).max().item()))
    ya = np.array(y_audit)
    for mtag, d_m in sc_audit.items():
        out["leak_audit"][mtag] = {am: compute_metrics(ya, np.array(d_m[am]), threshold=0.5) for am in audit_modes}
        for am in audit_modes:
            met = out["leak_audit"][mtag][am]
            print(f"  [Leak {mtag:16s}] {am:24s} | Acc={met['acc']*100:6.2f}% | FPR={met['fpr']*100:6.2f}% | ROC={met['roc_auc']*100:6.2f}%", flush=True)

    with open(os.path.join(REV_DIR, "exp10_quick_audit.pickle"), "wb") as f:
        pickle.dump(out, f)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=str, default="all", choices=["all", "1", "2", "3", "audit"])
    args = ap.parse_args()
    if args.stage in ("all", "1"):
        run_stage1_debiased_i3d_ft()
    if args.stage in ("all", "2"):
        dp = run_stage2_shared_extraction()
    else:
        dp = pickle.load(open(os.path.join(REV_DIR, "exp10_direct_i3d_probs.pickle"), "rb"))
    if args.stage in ("all", "3"):
        run_stage3_train_and_audit(dp)
    elif args.stage == "audit":
        run_cross_and_leak_audit(dp)
