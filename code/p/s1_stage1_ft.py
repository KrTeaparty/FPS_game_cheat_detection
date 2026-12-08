"""S1: v3 Stage-1 I3D fine-tuning.

Identical to rev_step11.run_phase_b_i3d_ft (same FT data, lobby-group GroupShuffleSplit(0.2, rs=42), dense
stride-2 cache, random 16-frame window step 1|2, brightness/contrast jitter, AdamW 1e-4, wd 1e-3, cosine T_max=60,
label smoothing 0.05, bs 8 x accum 2, AMP, 3 passes/epoch, early stop no_imp>=12 & ep>=20, Val-Acc selection)
EXCEPT (pre-registered, PLAN_v3 section 2):
  * NO horizontal flip
  * HUD masked with constant fill + Kinetics normalization (masked pixels = 0 after normalization)
--mask v3 (default, unchanged v3 run) | v4 (2026-11-27: protocol/MASK_V4_FINAL.json = candidate E; outputs
best_i3d_v4.pth / stage1_v4_log.json; everything else identical)
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, os.path.dirname(__file__))
from v3_common import HUD_RECTS_224, KIN_MEAN, KIN_STD, V3_DIR  # noqa: E402
from rev_step10_debiased_hud_pipeline import set_repro_seed  # noqa: E402
from rev_step11_improve_hud_masked import LOCAL_HUB, load_ft_dense_cache  # noqa: E402

device = torch.device("cuda")
OUT_DIR = os.path.join(V3_DIR, "models", "stage1")
CKPT = os.path.join(OUT_DIR, "best_i3d_v3.pth")
LOG = os.path.join(OUT_DIR, "stage1_v3_log.json")
RECTS = HUD_RECTS_224


def v3_cpu_tensor(clip_u8):
    t = (torch.from_numpy(clip_u8.astype(np.float32)) / 255.0 - KIN_MEAN) / KIN_STD  # (T,H,W,C)
    t = t.permute(3, 0, 1, 2).contiguous()
    for ry1, ry2, rx1, rx2 in RECTS:
        t[:, :, ry1:ry2, rx1:rx2] = 0.0
    return t


class V3FTDataset(data.Dataset):
    def __init__(self, samples, is_train):
        self.samples = samples
        self.is_train = is_train

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        _, _, _, lbl, arr = self.samples[idx]
        n = len(arr)
        if self.is_train:
            step = random.choice([1, 2])
            span = 16 * step
            if n >= span:
                s0 = random.randint(0, n - span)
                clip = arr[s0:s0 + span:step].copy()
            elif n >= 16:
                s0 = random.randint(0, n - 16)
                clip = arr[s0:s0 + 16].copy()
            else:
                clip = np.concatenate([arr, np.repeat(arr[-1:], 16 - n, axis=0)], axis=0).copy()
            # (no horizontal flip in v3)
            if random.random() < 0.7:
                alpha = random.uniform(0.85, 1.15)
                beta = random.uniform(-15.0, 15.0)
                clip = np.clip(clip.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        else:
            step = max(1, n // 16)
            sel = list(range(0, n, step))[:16]
            clip = arr[sel]
            if len(clip) < 16:
                clip = np.concatenate([clip, np.repeat(clip[-1:], 16 - len(clip), axis=0)], axis=0)
        return v3_cpu_tensor(clip), lbl


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    log = {"epochs": [], "mask": RECTS}
    t0 = time.time()
    samples = load_ft_dense_cache(temporal_step=2)
    groups = np.array([s[2] for s in samples])
    labels = np.array([s[3] for s in samples])
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, val_idx = next(gss.split(np.zeros(len(samples)), groups=groups))
    assert len(set(groups[tr_idx]) & set(groups[val_idx])) == 0
    log["split"] = {
        "n_total": len(samples), "n_train": int(len(tr_idx)), "n_val": int(len(val_idx)),
        "train_groups": sorted(set(groups[tr_idx].tolist())), "val_groups": sorted(set(groups[val_idx].tolist())),
        "val_label_counts": {int(k): int(v) for k, v in zip(*np.unique(labels[val_idx], return_counts=True))},
        "cache_sec": round(time.time() - t0, 1),
    }
    print("split", log["split"], flush=True)

    set_repro_seed(42)
    tr_loader = data.DataLoader(V3FTDataset([samples[i] for i in tr_idx], True), batch_size=8, shuffle=True, pin_memory=True)
    val_loader = data.DataLoader(V3FTDataset([samples[i] for i in val_idx], False), batch_size=8, shuffle=False, pin_memory=True)

    model = torch.hub.load(LOCAL_HUB, "i3d_r50", source="local", pretrained=True)
    model.blocks[-1].proj = nn.Linear(model.blocks[-1].proj.in_features, 2)
    model = model.to(device)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    opt = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-3)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")
    accum = 2
    best_acc, best_loss, best_ep, no_imp = 0.0, float("inf"), 0, 0
    for ep in range(1, 61):
        e0 = time.time()
        model.train()
        tl, nb = 0.0, 0
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            for b, (x, y) in enumerate(tr_loader):
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = crit(model(x), y)
                scaler.scale(loss / accum).backward()
                if (b + 1) % accum == 0 or (b + 1) == len(tr_loader):
                    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                tl += float(loss.item()); nb += 1
        sched.step()
        model.eval()
        vl, cor, tot = 0.0, 0, 0
        with torch.inference_mode():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                o = model(x)
                vl += float(crit(o, y).item()); cor += int((o.argmax(1) == y).sum()); tot += int(y.numel())
        vl /= max(1, len(val_loader)); va = cor / max(1, tot)
        if va > best_acc or (va == best_acc and vl < best_loss):
            best_acc, best_loss, best_ep, no_imp = va, vl, ep, 0
            torch.save(model.state_dict(), CKPT)
        else:
            no_imp += 1
        rec = {"ep": ep, "train_loss": round(tl / max(1, nb), 4), "val_loss": round(vl, 4), "val_acc": round(va * 100, 2), "sec": round(time.time() - e0, 1)}
        log["epochs"].append(rec)
        print(rec, "best@", best_ep, flush=True)
        if no_imp >= 12 and ep >= 20:
            break
    log["best"] = {"epoch": best_ep, "val_acc": round(best_acc * 100, 2), "val_loss": round(best_loss, 4)}
    log["total_min"] = round((time.time() - t0) / 60, 1)
    json.dump(log, open(LOG, "w"), indent=2)
    print("DONE", log["best"], log["total_min"], "min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mask", choices=["v3", "v4", "p"], default="v3"); a = ap.parse_args()
    if a.mask != "v3":
        from v3_common import mask_rects
        RECTS = mask_rects(a.mask)
        CKPT = os.path.join(OUT_DIR, f"best_i3d_{a.mask}.pth"); LOG = os.path.join(OUT_DIR, f"stage1_{a.mask}_log.json")
        assert not os.path.exists(CKPT), f"{a.mask} checkpoint exists; refusing to overwrite"
    print("mask", a.mask, RECTS, "->", CKPT, flush=True)
    main()
