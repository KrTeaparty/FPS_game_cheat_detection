"""S21: checkpoint-selection sensitivity (UR-DMU, ft1_s8, pd, seeds 2025-2027).

The pre-registered rule (s5) keeps the step with the best inner-val Acc@0.5 (tie -> F1), evaluated every 50 steps.
Acc at a fixed threshold is a coarse, step-to-step noisy criterion: 18 of 130 primary folds picked step <= 100 of 3000.
This script trains each fold ONCE with the s5 recipe (same splits, seeds, data, optimiser, steps) and keeps three
checkpoints from the same trajectory:
  selAcc  : best val Acc@0.5 (tie -> F1)        = the s5 rule (reproduction check; cudnn is not bitwise deterministic)
  selROC  : best val ROC-AUC, computed on the saturation-free rank score (s10 rank_score, eval pooling = max)
  selLast : the final step (3000), no selection
Test data is never used for selection. Outputs follow the s5 layout (runs/, ckpt/) under head names
UR_DMU_selAcc / UR_DMU_selROC / UR_DMU_selLast, then each run is re-scored exactly like s10.
"""
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from torch.utils import data

sys.path.insert(0, os.path.dirname(__file__))
import s5_heads as s5  # noqa: E402
from v3_common import vtag  # noqa: E402
import s10_rescore  # noqa: E402
from s10_rescore import last_sigmoid, rank_score  # noqa: E402

CRITS = ("selAcc", "selROC", "selLast")
for c in CRITS:
    s5.HEADS[f"UR_DMU_{c}"] = s5.HEADS["UR_DMU_seg16"]


@torch.inference_mode()
def val_rank(net, items):
    """Rank score (max pooling over all windows, float64 from logits) for every cached val clip."""
    net.eval(); net.flag = "Test"
    store = []
    h = last_sigmoid(net).register_forward_hook(lambda m, i, o: store.append(i[0].detach()))
    ys, rs = [], []
    try:
        for x, y, n in items:
            store.clear(); net(x)
            rs.append(rank_score(store[-1].reshape(-1).double().cpu().numpy(), "max")); ys.append(y)
    finally:
        h.remove()
    return np.array(ys), np.array(rs)


def run(seed, out_root):
    feat_tag, split = vtag("ft1_s8"), "pd"
    tags = {c: f"{feat_tag}__{split}__UR_DMU_{c}__seed{seed}" for c in CRITS}
    if all(os.path.exists(os.path.join(out_root, "runs", t + ".json")) for t in tags.values()):
        print("[skip] seed", seed, flush=True); return list(tags.values())
    list_name = s5.ensure_feature_set(feat_tag)
    s5.rx.CS2_dataloader.feature_cache.clear(); s5.r15._SEG_CACHE.clear()
    ns, bs, ngrp, bgrp = s5.build_splits(list_name, split)
    tseg, mfn, cfn, pool = s5.HEADS["UR_DMU_seg16"]
    recs = {c: {"tag": tags[c], "feat": feat_tag, "split": split, "head": f"UR_DMU_{c}", "init_seed": seed,
                "split_seed": s5.SPLIT_SEED, "folds": []} for c in CRITS}
    for c in CRITS:
        os.makedirs(os.path.join(out_root, "ckpt", tags[c]), exist_ok=True)
    t0 = time.time()
    for k in range(5):
        (n_tv, n_te), (b_tv, b_te) = ns[k], bs[k]
        a, v = next(GroupShuffleSplit(1, test_size=0.2, random_state=s5.SPLIT_SEED + k).split(n_tv, groups=ngrp[n_tv])); n_tr, n_val = n_tv[a], n_tv[v]
        a, v = next(GroupShuffleSplit(1, test_size=0.2, random_state=s5.SPLIT_SEED + k).split(b_tv, groups=bgrp[b_tv])); b_tr, b_val = b_tv[a], b_tv[v]
        for g, (tr, va, te) in ((ngrp, (n_tr, n_val, n_te)), (bgrp, (b_tr, b_val, b_te))):
            S = [set(g[tr]), set(g[va]), set(g[te])]
            assert not (S[0] & S[1]) and not (S[0] & S[2]) and not (S[1] & S[2]), "group leakage"
        s5.utils.set_seed(seed + k)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = False
        net = mfn().to(s5.device); crit = cfn()
        opt = torch.optim.Adam(net.parameters(), lr=1e-4, betas=(0.9, 0.999), weight_decay=5e-5)
        ntl = data.DataLoader(s5.rx.CS2_dataloader("Train", tseg, 1024, list_name, n_tr, is_normal=True), batch_size=64, shuffle=True, drop_last=True)
        btl = data.DataLoader(s5.rx.CS2_dataloader("Train", tseg, 1024, list_name, b_tr, is_normal=False), batch_size=64, shuffle=True, drop_last=True)
        mk = lambda ni, bi: s5.cache(data.DataLoader(data.ConcatDataset([
            s5.rx.CS2_dataloader("Test", 16, 1024, list_name, ni, is_normal=True),
            s5.rx.CS2_dataloader("Test", 16, 1024, list_name, bi, is_normal=False)]), batch_size=1, shuffle=False))
        val_c, te_c = mk(n_val, b_val), mk(n_te, b_te)
        best = {"selAcc": ((-1.0, -1.0), None, 0), "selROC": (-1.0, None, 0)}
        snap = lambda: {kk: vv.detach().cpu().clone() for kk, vv in net.state_dict().items()}
        for step in range(1, s5.STEPS + 1):
            if (step - 1) % len(ntl) == 0: ni = iter(ntl)
            if (step - 1) % len(btl) == 0: bi = iter(btl)
            s5.train(net, ni, bi, opt, crit, step)
            if step % 50 == 0:
                vy, vs, _ = s5.score(net, val_c, pool)
                m = s5.rx.compute_metrics(vy, vs, threshold=0.5)
                if (m["acc"], m["f1"]) > best["selAcc"][0]:
                    best["selAcc"] = ((m["acc"], m["f1"]), snap(), step)
                ry, rr = val_rank(net, val_c)
                auc = float(roc_auc_score(ry, rr))
                if auc > best["selROC"][0]:
                    best["selROC"] = (auc, snap(), step)
                net.train(); net.flag = "Train"
        best["selLast"] = (None, snap(), s5.STEPS)
        for c in CRITS:
            _, state, bstep = best[c]
            net.load_state_dict({kk: vv.to(s5.device) for kk, vv in state.items()})
            torch.save(state, os.path.join(out_root, "ckpt", tags[c], f"fold{k}.pkl"))
            vy, vs, vn = s5.score(net, val_c, pool)
            ty, ts, tn = s5.score(net, te_c, pool)
            vm = s5.rx.compute_metrics(vy, vs, threshold=0.5)
            recs[c]["folds"].append({
                "fold": k, "best_step": bstep, "n_train": [len(n_tr), len(b_tr)], "n_val": [len(n_val), len(b_val)], "n_test": [len(n_te), len(b_te)],
                "val": {"acc": vm["acc"], "fpr": vm["fpr"], "f1": vm["f1"], "roc_auc": float(roc_auc_score(vy, vs))},
                "val_scores": vs.tolist(), "val_labels": vy.tolist(), "val_names": vn,
                "test_scores": ts.tolist(), "test_labels": ty.tolist(), "test_names": tn})
        print(f"  seed{seed} fold{k} steps: " + ", ".join(f"{c}={best[c][2]}" for c in CRITS) + f" ({(time.time()-t0)/60:.1f}m)", flush=True)
        del val_c, te_c, net
        torch.cuda.empty_cache()
    for c in CRITS:
        recs[c]["minutes"] = round((time.time() - t0) / 60, 1)
        json.dump(recs[c], open(os.path.join(out_root, "runs", tags[c] + ".json"), "w"))
    print("[done] seed", seed, round((time.time() - t0) / 60, 1), "min", flush=True)
    return list(tags.values())


if __name__ == "__main__":
    root = os.path.join(s5.V3_DIR, "models", "heads")
    for sd in (2025, 2026, 2027):
        for t in run(sd, root):
            s10_rescore.rescore(t)
