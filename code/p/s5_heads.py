"""S5: v3 head training (5-fold, Val-only checkpoint selection) with fixed val split and variable init seed.

Pre-registered (PLAN_v3 sections 2-3):
  split 'pd'  : PRIMARY. player-cluster GroupKFold(5); abnormal matches whose players appear in Stage-1 FT data
                (Bot_013/014/015/055/056/061) excluded -> 3,513 clips. Inner Val = GroupShuffleSplit(0.2) by cluster.
  split 'gkf' : SECONDARY. original match-level gkf_5fold_idx (3,580 clips) for continuity with v2.
  split 'map' : DIAGNOSTIC. official map-disjoint folds (UR-DMU only).
Checkpoint: every 50 steps, best inner-Val Acc@0.5 (tie -> F1), 3,000 steps, Adam lr 1e-4, wd 5e-5, bs 64+64.
Val split seed fixed at 2025+fold for every init seed; init seed in {2025, 2026, 2027}.
Clip score: MIL heads = max over windows of frame scores; Direct MLP = mean (matches its MeanPool training).
"""
import argparse
import csv
import json
import os
import pickle
import sys
import time

import numpy as np
import torch
import torch.utils.data as data
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

sys.path.insert(0, os.path.dirname(__file__))
from v3_common import BASE_DIR, V3_DIR, read_list, vtag, check_feature_dir  # noqa: E402
import rev_exp1_strict_protocol as rx  # noqa: E402
import rev_step15_fix_claude_audit as r15  # noqa: E402  (also installs fast cached Train __getitem__)
from model import WSAD  # noqa: E402
from train import AD_Loss, train  # noqa: E402
from rev_exp2_baselines import BaselineTransformerNoDMU, StandardMILLoss  # noqa: E402
from rev_step6_rtfm_mgfn_i3d_baselines import MGFNLoss, MGFNNet, RTFMLoss, RTFMNet  # noqa: E402
from rev_step3_true_map_disjoint import VERIFIED_CS2_MAPS  # noqa: E402
import utils  # noqa: E402

device = torch.device("cuda")
rx.BASE_DIR = V3_DIR  # CS2_dataloader / get_match_ids read lists from V3_DIR/list
LIST_V3 = os.path.join(V3_DIR, "list")
FT_OVERLAP = {"Bot_013", "Bot_014", "Bot_015", "Bot_055", "Bot_056", "Bot_061"}
SPLIT_SEED = 2025
STEPS = 3000  # options.init_args lr "[0.0001]*3000"
HEADS = {
    "UR_DMU_seg16": (16, lambda: WSAD(1024, "Train", 60, 60, 16), lambda: AD_Loss(16), "max"),
    "MGFN_seg16": (16, lambda: MGFNNet(1024), lambda: MGFNLoss(), "max"),
    "TransMIL_seg16": (16, lambda: BaselineTransformerNoDMU(1024), lambda: StandardMILLoss(16), "max"),
    "RTFM_seg16": (16, lambda: RTFMNet(1024), lambda: RTFMLoss(16), "max"),
    "DirectMLP_mean": (16, lambda: r15.DenseSupervisedNet(1024), lambda: r15.DenseSupervisedLoss(), "mean"),
}


def ensure_feature_set(feat_tag):
    """feat_tag like 'ft1_s8'. Materialize from stride-1 features when needed (stride k = feat1[::k])."""
    bb, s = feat_tag.split("_s")
    s = int(s)
    src_dir = os.path.join(V3_DIR, "features", f"{bb}_s{s}", "internal")
    if not os.path.isdir(src_dir) or len([f for f in os.listdir(src_dir) if f.endswith(".npy")]) < 3580:
        s1 = os.path.join(V3_DIR, "features", f"{bb}_s1", "internal")
        assert os.path.isdir(s1), f"need {src_dir} or {s1}"
        check_feature_dir(s1)
        os.makedirs(src_dir, exist_ok=True)
        import shutil
        if os.path.exists(os.path.join(s1, "_extract_summary.json")):
            shutil.copy(os.path.join(s1, "_extract_summary.json"), os.path.join(src_dir, "_extract_summary.json"))
        for fn in os.listdir(s1):
            if fn.endswith(".npy") and not fn.endswith(".tmp.npy"):
                dst = os.path.join(src_dir, fn)
                if not os.path.exists(dst):
                    np.save(dst, np.load(os.path.join(s1, fn))[::s])
    if not feat_tag.startswith(("ft1v4", "ft0v4")):
        check_feature_dir(src_dir)
    os.makedirs(LIST_V3, exist_ok=True)
    for cls in ("Normal", "Bot"):
        names = [os.path.basename(p) for p in read_list("cs2_feat_8_ft1_hud_masked_v2", cls)]  # same order as v2/gkf
        paths = [os.path.join(src_dir, n) for n in names]
        missing = [p for p in paths if not os.path.exists(p)]
        assert not missing, f"{len(missing)} missing features in {src_dir}"
        with open(os.path.join(LIST_V3, f"v3_{feat_tag}_{cls}.list"), "w") as f:
            f.writelines(p + "\n" for p in paths)
    return f"v3_{feat_tag}"


def build_splits(list_name, split):
    nm = rx.get_match_ids(list_name, is_normal=True)
    bm = rx.get_match_ids(list_name, is_normal=False)
    if split == "gkf":
        g = pickle.load(open(os.path.join(BASE_DIR, "gkf_splits", "gkf_5fold_idx.pickle"), "rb"))
        ns = [(np.asarray(g["Normal"][i]["train_idx"]), np.asarray(g["Normal"][i]["test_idx"])) for i in range(5)]
        bs = [(np.asarray(g["Bot"][i]["train_idx"]), np.asarray(g["Bot"][i]["test_idx"])) for i in range(5)]
        return ns, bs, nm, bm
    with open(os.path.join(BASE_DIR, "revision_results", "metadata_audit", "match_player_metadata_list.csv"), encoding="utf-8-sig") as f:
        m2c = {r["match_id"]: r["player_cluster_id"] for r in csv.DictReader(f)}
    ncl = np.array([m2c.get(m, m) for m in nm])
    bcl = np.array([m2c.get(m, m) for m in bm])
    if split == "pd":
        nv = np.arange(len(nm))
        bv = np.array([i for i, m in enumerate(bm) if m not in FT_OVERLAP])
        ns = [(nv[tr], nv[te]) for tr, te in GroupKFold(5).split(nv, groups=ncl[nv])]
        bs = [(bv[tr], bv[te]) for tr, te in GroupKFold(5).split(bv, groups=bcl[bv])]
        return ns, bs, ncl, bcl
    if split == "map":
        sets = [{"Mirage"}, {"Dust2"}, {"Inferno", "Train", "Italy"}, {"Ancient", "Overpass"}, {"Nuke", "Anubis", "Vertigo", "Office"}]
        nmap = np.array([VERIFIED_CS2_MAPS[m] for m in nm])
        bmap = np.array([VERIFIED_CS2_MAPS[m] for m in bm])
        ns = [(np.where(~np.isin(nmap, list(s)))[0], np.where(np.isin(nmap, list(s)))[0]) for s in sets]
        bs = [(np.where(~np.isin(bmap, list(s)))[0], np.where(np.isin(bmap, list(s)))[0]) for s in sets]
        return ns, bs, nm, bm
    raise ValueError(split)


def cache(loader):
    return [(x.to(device), int(y), n[0]) for x, y, n in loader]


@torch.inference_mode()
def score(net, items, pool):
    net.eval(); net.flag = "Test"
    ys, ss, ns = [], [], []
    for x, y, n in items:
        fr = net(x)["frame"].mean(0)
        ss.append(float(fr.max() if pool == "max" else fr.mean())); ys.append(y); ns.append(n)
    return np.array(ys), np.array(ss), ns


def run(feat_tag, split, head, init_seed, out_root):
    tag = f"{feat_tag}__{split}__{head}__seed{init_seed}"
    out_json = os.path.join(out_root, "runs", tag + ".json")
    if os.path.exists(out_json):
        print("[skip]", tag, flush=True); return
    list_name = ensure_feature_set(feat_tag)
    rx.CS2_dataloader.feature_cache.clear(); r15._SEG_CACHE.clear()
    ns, bs, ngrp, bgrp = build_splits(list_name, split)
    tseg, mfn, cfn, pool = HEADS[head]
    steps = STEPS
    ckdir = os.path.join(out_root, "ckpt", tag); os.makedirs(ckdir, exist_ok=True)
    rec = {"tag": tag, "feat": feat_tag, "split": split, "head": head, "init_seed": init_seed, "split_seed": SPLIT_SEED, "folds": []}
    t0 = time.time()
    for k in range(5):
        (n_tv, n_te), (b_tv, b_te) = ns[k], bs[k]
        gn = GroupShuffleSplit(1, test_size=0.2, random_state=SPLIT_SEED + k)
        a, v = next(gn.split(n_tv, groups=ngrp[n_tv])); n_tr, n_val = n_tv[a], n_tv[v]
        gb = GroupShuffleSplit(1, test_size=0.2, random_state=SPLIT_SEED + k)
        a, v = next(gb.split(b_tv, groups=bgrp[b_tv])); b_tr, b_val = b_tv[a], b_tv[v]
        # integrity: no group shared between train / val / test
        for g, (tr, va, te) in ((ngrp, (n_tr, n_val, n_te)), (bgrp, (b_tr, b_val, b_te))):
            S = [set(g[tr]), set(g[va]), set(g[te])]
            assert not (S[0] & S[1]) and not (S[0] & S[2]) and not (S[1] & S[2]), "group leakage"
        utils.set_seed(init_seed + k)
        # utils.set_seed turns on cudnn.deterministic, which makes RTFM's dilated Conv1d ~70x slower.
        # Applied uniformly to ALL heads (PLAN_v3 change log 2026-11-25): seeds fixed, bitwise determinism not guaranteed.
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = False
        net = mfn().to(device); crit = cfn()
        opt = torch.optim.Adam(net.parameters(), lr=1e-4, betas=(0.9, 0.999), weight_decay=5e-5)
        ntl = data.DataLoader(rx.CS2_dataloader("Train", tseg, 1024, list_name, n_tr, is_normal=True), batch_size=64, shuffle=True, drop_last=True)
        btl = data.DataLoader(rx.CS2_dataloader("Train", tseg, 1024, list_name, b_tr, is_normal=False), batch_size=64, shuffle=True, drop_last=True)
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
                vy, vs, _ = score(net, val_c, pool)
                m = rx.compute_metrics(vy, vs, threshold=0.5)
                if (m["acc"], m["f1"]) > best:
                    best = (m["acc"], m["f1"]); best_state = {kk: vv.detach().cpu().clone() for kk, vv in net.state_dict().items()}; best_step = step
        net.load_state_dict({kk: vv.to(device) for kk, vv in best_state.items()})
        torch.save(best_state, os.path.join(ckdir, f"fold{k}.pkl"))
        vy, vs, vn = score(net, val_c, pool)
        ty, ts, tn = score(net, te_c, pool)
        vm = rx.compute_metrics(vy, vs, threshold=0.5)
        rec["folds"].append({
            "fold": k, "best_step": best_step, "n_train": [len(n_tr), len(b_tr)], "n_val": [len(n_val), len(b_val)], "n_test": [len(n_te), len(b_te)],
            "val": {"acc": vm["acc"], "fpr": vm["fpr"], "f1": vm["f1"], "roc_auc": float(roc_auc_score(vy, vs))},
            "val_scores": vs.tolist(), "val_labels": vy.tolist(), "val_names": vn,
            "test_scores": ts.tolist(), "test_labels": ty.tolist(), "test_names": tn,
        })
        del val_c, te_c, net
        torch.cuda.empty_cache()
        print(f"  {tag} fold{k} best_step={best_step} valAcc={vm['acc']*100:.2f} ({(time.time()-t0)/60:.1f}m)", flush=True)
    rec["minutes"] = round((time.time() - t0) / 60, 1)
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    json.dump(rec, open(out_json, "w"))
    print("[done]", tag, rec["minutes"], "min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="primary", choices=["probe", "primary", "primary_s2025", "primary_extra_seeds", "secondary", "strides", "ft0", "ft0_extra_seeds", "map", "v4_probe", "v4_probe_ft0", "p_probe", "p_probe_ft0"])
    a = ap.parse_args()
    out_root = os.path.join(V3_DIR, "models", "heads")
    seeds = [2025, 2026, 2027]
    jobs = []
    if a.plan == "probe":
        jobs = [(vtag("ft1_s8"), "pd", "UR_DMU_seg16", 2025)]
    if a.plan == "primary":
        jobs = [(vtag("ft1_s8"), "pd", h, s) for s in seeds for h in HEADS]
    if a.plan == "primary_s2025":
        jobs = [(vtag("ft1_s8"), "pd", h, 2025) for h in HEADS]
    if a.plan == "primary_extra_seeds":
        jobs = [(vtag("ft1_s8"), "pd", h, s) for s in (2026, 2027) for h in HEADS]
    if a.plan == "ft0_extra_seeds":
        jobs = [(vtag("ft0_s8"), "pd", "UR_DMU_seg16", s) for s in (2026, 2027)]
    if a.plan == "secondary":
        jobs = [(vtag("ft1_s8"), "gkf", h, 2025) for h in HEADS]
    if a.plan == "strides":
        jobs = [(vtag(f"ft1_s{k}"), "pd", "UR_DMU_seg16", 2025) for k in (16, 4, 2, 1)]
    if a.plan == "ft0":
        jobs = [(vtag("ft0_s8"), "pd", "UR_DMU_seg16", 2025), (vtag("ft0_s8"), "gkf", "UR_DMU_seg16", 2025)]
    if a.plan == "map":
        jobs = [(vtag("ft1_s8"), "map", "UR_DMU_seg16", 2025)]
    if a.plan == "v4_probe":   # 2026-11-27: first v4 number (mask E backbone), same head/split/seed as the v3 probe
        jobs = [("ft1v4_s8", "pd", "UR_DMU_seg16", 2025)]
    if a.plan == "p_probe":   # precise mask P backbone, same head/split/seed
        jobs = [("ft1p_s8", "pd", "UR_DMU_seg16", 2025)]
    if a.plan == "p_probe_ft0":   # frozen Kinetics I3D + mask P: same order minus Stage-1 (FT effect under P)
        jobs = [("ft0p_s8", "pd", "UR_DMU_seg16", 2025)]
    if a.plan == "v4_probe_ft0":   # frozen Kinetics I3D with mask E (comparison for the v4 Stage-1)
        jobs = [("ft0v4_s8", "pd", "UR_DMU_seg16", 2025)]
    for j in jobs:
        run(*j, out_root)


if __name__ == "__main__":
    main()
