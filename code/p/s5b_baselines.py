"""S5b: official WS-VAD baselines (RTFM, MGFN, Sultani MIL) on the v3 protocol.

Identical to s5_heads.run (same splits, same inner-Val GroupShuffleSplit(0.2, rs=2025+k), same seeds, 3000 steps,
Val Acc@0.50 (then F1) checked every 50 steps, same test scoring: full sequence, max pooling) EXCEPT the per-method
settings taken from the official code (see baselines_official.py):
  RTFM    : 32 segments, batch 32+32, Adam lr 1e-3 wd 5e-3
  MGFN    : 32 segments, batch 16+16, Adam lr 1e-3 wd 5e-4
  Sultani : 32 segments, batch 30+30, Adagrad lr 1e-2 eps 1e-8 (+ L2 0.001 on kernels inside the loss)
Training length/selection follow OUR protocol (official repos select checkpoints on test AUC, which R2 rejects).
Writes models/heads/runs/<tag>.json (S5 layout, float32 probs) and models/heads/runs_rescored/<tag>.json (S10 layout:
float64 prob + saturation-free rank score from logits, and post-hoc train-consistent pooling on 32 segments:
RTFM/MGFN = model's own inference score = mean of the top-3-magnitude segment scores, Sultani = max).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.utils.data as data
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, os.path.dirname(__file__))
import s5_heads as s5  # noqa: E402  (sets rx.BASE_DIR = V3_DIR, installs cached Train getitem)
from s5_heads import SPLIT_SEED, STEPS, build_splits, cache, ensure_feature_set, rx, r15, score, train, utils  # noqa: E402
from s10_rescore import rank_score, seg16 as segavg  # noqa: E402
import baselines_official as bo  # noqa: E402
from v3_common import V3_DIR, vtag  # noqa: E402

device = torch.device("cuda")
NSEG = 32
BASELINES = {
    # name: (batch per class, model_fn, crit_fn(net), optimizer_fn(params), train-consistent mode)
    "RTFM_official": (32, lambda: bo.RTFMOfficial(1024, 32, NSEG), lambda net: bo.RTFMOfficialLoss(32, NSEG),
                      lambda p: torch.optim.Adam(p, lr=1e-3, weight_decay=5e-3), "top3mag"),
    "MGFN_official": (16, lambda: bo.MGFNOfficial(1024, 16), lambda net: bo.MGFNOfficialLoss(16),
                      lambda p: torch.optim.Adam(p, lr=1e-3, weight_decay=5e-4), "top3mag"),
    "Sultani_MIL": (30, lambda: bo.SultaniMIL(1024), lambda net: bo.SultaniLoss(net),
                    lambda p: torch.optim.Adagrad(p, lr=1e-2, eps=1e-8), "max"),
}


@torch.inference_mode()
def scores_all(net, items, mode):
    """For each clip: S5-style prob (full seq max), rank score (full seq), train-consistent prob + rank (32 segments)."""
    net.eval(); net.flag = "Test"
    out = {"f32": [], "prob": [], "rank": [], "tc": [], "tc_rank": [], "zmax": []}
    for x, y, n in items:
        r = net(x)
        p = r["frame"].mean(0); z = r["logit"].mean(0).double().cpu().numpy()
        assert np.allclose(1 / (1 + np.exp(-z)), p.double().cpu().numpy(), atol=1e-6)
        rk = rank_score(z, "max")
        out["f32"].append(float(p.max())); out["rank"].append(rk); out["prob"].append(float(-np.expm1(-rk)))
        xs = torch.from_numpy(segavg(x[0].cpu().numpy(), NSEG)).to(device).unsqueeze(0)
        r2 = net(xs); z2 = r2["logit"][0].double().cpu().numpy()
        if mode == "top3mag":
            sel = torch.topk(r2["mag"][0], min(3, NSEG))[1].cpu().numpy()
            rk2 = rank_score(z2[sel], "mean")
            own = float(r2["official"][0].reshape(-1)[0])  # model's own inference score (score_abnormal)
            assert abs(own - float(-np.expm1(-rk2))) < 1e-5, (own, rk2)
        else:
            rk2 = rank_score(z2, "max")
        out["tc_rank"].append(rk2); out["tc"].append(float(-np.expm1(-rk2))); out["zmax"].append(float(z.max()))
    return out


def run(feat_tag, split, head, init_seed, probe_dir=None):
    """probe_dir: smoke test (fold 0 only, 100 steps, outputs written under probe_dir instead of models/heads)."""
    tag = f"{feat_tag}__{split}__{head}__seed{init_seed}"
    root = probe_dir or os.path.join(V3_DIR, "models", "heads")
    steps = 100 if probe_dir else STEPS
    out_json = os.path.join(root, "runs", tag + ".json"); out_rs = os.path.join(root, "runs_rescored", tag + ".json")
    if os.path.exists(out_json) and os.path.exists(out_rs):
        print("[skip]", tag, flush=True); return
    list_name = ensure_feature_set(feat_tag)
    rx.CS2_dataloader.feature_cache.clear(); r15._SEG_CACHE.clear()
    ns, bs, ngrp, bgrp = build_splits(list_name, split)
    B, mfn, cfn, ofn, tc_mode = BASELINES[head]
    ckdir = os.path.join(root, "ckpt", tag); os.makedirs(ckdir, exist_ok=True)
    rec = {"tag": tag, "feat": feat_tag, "split": split, "head": head, "init_seed": init_seed, "split_seed": SPLIT_SEED,
           "n_segments": NSEG, "batch_per_class": B, "folds": []}
    rs = json.loads(json.dumps({k: v for k, v in rec.items()})); rs["folds"] = []
    t0 = time.time(); zmax = -1e9
    for k in (range(1) if probe_dir else range(5)):
        (n_tv, n_te), (b_tv, b_te) = ns[k], bs[k]
        a, v = next(GroupShuffleSplit(1, test_size=0.2, random_state=SPLIT_SEED + k).split(n_tv, groups=ngrp[n_tv])); n_tr, n_val = n_tv[a], n_tv[v]
        a, v = next(GroupShuffleSplit(1, test_size=0.2, random_state=SPLIT_SEED + k).split(b_tv, groups=bgrp[b_tv])); b_tr, b_val = b_tv[a], b_tv[v]
        for g, (tr, va, te) in ((ngrp, (n_tr, n_val, n_te)), (bgrp, (b_tr, b_val, b_te))):
            S = [set(g[tr]), set(g[va]), set(g[te])]
            assert not (S[0] & S[1]) and not (S[0] & S[2]) and not (S[1] & S[2]), "group leakage"
        utils.set_seed(init_seed + k)
        torch.backends.cudnn.deterministic = False; torch.backends.cudnn.benchmark = False  # same as s5 (change log 11-25)
        net = mfn().to(device); crit = cfn(net); opt = ofn(net.parameters())
        ntl = data.DataLoader(rx.CS2_dataloader("Train", NSEG, 1024, list_name, n_tr, is_normal=True), batch_size=B, shuffle=True, drop_last=True)
        btl = data.DataLoader(rx.CS2_dataloader("Train", NSEG, 1024, list_name, b_tr, is_normal=False), batch_size=B, shuffle=True, drop_last=True)
        mk = lambda ni, bi: cache(data.DataLoader(data.ConcatDataset([
            rx.CS2_dataloader("Test", 16, 1024, list_name, ni, is_normal=True),
            rx.CS2_dataloader("Test", 16, 1024, list_name, bi, is_normal=False)]), batch_size=1, shuffle=False))
        val_c, te_c = mk(n_val, b_val), mk(n_te, b_te)
        best = (-1.0, -1.0); best_state = None; best_step = 0
        for step in range(1, steps + 1):
            if (step - 1) % len(ntl) == 0: ni = iter(ntl)
            if (step - 1) % len(btl) == 0: bi = iter(btl)
            train(net, ni, bi, opt, crit, step)
            if step % 50 == 0:
                vy, vs, _ = score(net, val_c, "max")
                m = rx.compute_metrics(vy, vs, threshold=0.5)
                if (m["acc"], m["f1"]) > best:
                    best = (m["acc"], m["f1"]); best_state = {kk: vv.detach().cpu().clone() for kk, vv in net.state_dict().items()}; best_step = step
        net.load_state_dict({kk: vv.to(device) for kk, vv in best_state.items()})
        torch.save(best_state, os.path.join(ckdir, f"fold{k}.pkl"))
        vy, vs, vn = score(net, val_c, "max"); ty, ts, tn = score(net, te_c, "max")
        vm = rx.compute_metrics(vy, vs, threshold=0.5)
        base = {"fold": k, "best_step": best_step, "n_train": [len(n_tr), len(b_tr)], "n_val": [len(n_val), len(b_val)], "n_test": [len(n_te), len(b_te)],
                "val": {"acc": vm["acc"], "fpr": vm["fpr"], "f1": vm["f1"], "roc_auc": float(roc_auc_score(vy, vs))},
                "val_labels": vy.tolist(), "val_names": vn, "test_labels": ty.tolist(), "test_names": tn}
        rec["folds"].append({**base, "val_scores": vs.tolist(), "test_scores": ts.tolist()})
        fr = dict(base)
        for part, items, s32 in (("val", val_c, vs), ("test", te_c, ts)):
            o = scores_all(net, items, tc_mode)
            assert np.allclose(np.array(o["f32"], dtype=np.float32), s32.astype(np.float32), atol=2e-6), f"{tag} fold{k} {part}: rescored != S5-style"
            fr.update({f"{part}_scores_f32": s32.tolist(), f"{part}_scores": o["prob"], f"{part}_scores_rank": o["rank"],
                       f"{part}_scores_seg16": o["tc"], f"{part}_scores_seg16_rank": o["tc_rank"]})
            zmax = max(zmax, max(o["zmax"]))
        rs["folds"].append(fr)
        del val_c, te_c, net; torch.cuda.empty_cache()
        print(f"  {tag} fold{k} best_step={best_step} valAcc={vm['acc']*100:.2f} ({(time.time()-t0)/60:.1f}m)", flush=True)
    rec["minutes"] = rs["minutes"] = round((time.time() - t0) / 60, 1)
    rs["rescore"] = {"decision_changes_at_0.5": 0, "max_logit": zmax,
                     "note": "computed in s5b; 'seg16' fields = post-hoc train-consistent pooling on 32 segments (official method rule)"}
    os.makedirs(os.path.dirname(out_json), exist_ok=True); os.makedirs(os.path.dirname(out_rs), exist_ok=True)
    json.dump(rec, open(out_json, "w")); json.dump(rs, open(out_rs, "w"))
    print("[done]", tag, rec["minutes"], "min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", default="Sultani_MIL,RTFM_official,MGFN_official")
    ap.add_argument("--seeds", default="2025,2026,2027")
    ap.add_argument("--probe_dir", default=None, help="smoke test: fold 0, 100 steps, outputs under this directory only")
    a = ap.parse_args()
    for s in [int(x) for x in a.seeds.split(",")]:
        for h in a.heads.split(","):
            run(vtag("ft1_s8"), "pd", h, s, probe_dir=a.probe_dir)
