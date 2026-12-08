"""S7: external evaluation (pro 15R, cheat 24R, same-match control) for v2 and v3 heads.

Pre-registered (PLAN_v3 section 4, protocol/PREREGISTRATION.md):
  * per-head pooling matches training pooling: MIL heads -> max, Direct MLP -> mean
    (for both 4-s clip scores and whole-round sequence scores)
  * 4-s clip = 15 consecutive stride-8 windows (as rev_step16.infer_4s_clips)
  * round score = mean of its 4-s clip scores
  * report 5-fold ensemble (mean of fold outputs) AND mean of single-fold metrics
  * threshold 0.50 fixed, no smoothing
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from v3_common import BASE_DIR, V3_DIR, VARIANT, RESULTS_DIR, FT1, check_feature_dir  # noqa: E402
from s5_heads import HEADS as _HEADS5  # noqa: E402
from s5b_baselines import BASELINES  # noqa: E402  (official RTFM/MGFN/Sultani; MIL -> max pooling)

HEADS = dict(_HEADS5)
for _h, (_b, _mfn, _cfn, _ofn, _tc) in BASELINES.items():
    HEADS[_h] = (32, _mfn, None, "max")

device = torch.device("cuda")
CONT_RES = os.path.join(BASE_DIR, "continuous_eval_data", "results")


def load_nets(ck_dir, head):
    nets = []
    for k in range(5):
        net = HEADS[head][1]().to(device)
        net.load_state_dict(torch.load(os.path.join(ck_dir, f"fold{k}.pkl"), map_location=device, weights_only=True))
        net.eval(); net.flag = "Test"
        nets.append(net)
    return nets


@torch.inference_mode()
def per_window(net, feat):
    out = net(torch.from_numpy(feat).to(device, dtype=torch.float32).unsqueeze(0))["frame"]
    return out.reshape(-1).float().cpu().numpy() if out.ndim != 2 else out.squeeze(0).float().cpu().numpy()


@torch.inference_mode()
def clip_scores(net, feat, pool, L=15):
    starts = list(range(0, max(1, len(feat) - L + 1), L))
    sc = []
    for i, s0 in enumerate(starts):
        sub = feat[s0:s0 + L]
        if len(sub) < 8 and i > 0:
            continue
        a = net(torch.from_numpy(sub).to(device, dtype=torch.float32).unsqueeze(0))["frame"].mean(0)
        sc.append(float(a.max() if pool == "max" else a.mean()))
    return np.array(sc)


def evaluate(nets, pool, rounds):
    """rounds: list of dict(id, group in {'pro','cheat','ctrl'}, dur_sec, feat). Returns per-model-variant metrics."""
    variants = {"ens": None, **{f"fold{k}": k for k in range(len(nets))}}
    res = {}
    for vname, k in variants.items():
        use = nets if k is None else [nets[k]]
        rows = []
        for r in rounds:
            seq = np.mean([per_window(n, r["feat"]) for n in use], axis=0)
            clips = np.mean([clip_scores(n, r["feat"], pool) for n in use], axis=0)
            rows.append({"id": r["id"], "group": r["group"], "dur_sec": r["dur_sec"], "clips": clips.tolist(),
                         "round_score": float(np.mean(clips)), "seq_max": float(seq.max()), "seq_mean": float(seq.mean()),
                         "seq_agg": float(seq.max() if pool == "max" else seq.mean())})
        res[vname] = rows
    return res


def summarize(rows, neg_group, pos_group="cheat"):
    neg = [r for r in rows if r["group"] == neg_group]; pos = [r for r in rows if r["group"] == pos_group]
    nc = np.concatenate([r["clips"] for r in neg]); pc = np.concatenate([r["clips"] for r in pos])
    hrs = sum(r["dur_sec"] for r in neg) / 3600.0
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    rs = np.r_[[r["round_score"] for r in neg], [r["round_score"] for r in pos]]
    sa = np.r_[[r["seq_agg"] for r in neg], [r["seq_agg"] for r in pos]]
    rng = np.random.RandomState(0); boots = []
    for _ in range(2000):  # round-level bootstrap (stratified)
        i0 = rng.randint(0, len(neg), len(neg)); i1 = rng.randint(0, len(pos), len(pos))
        boots.append(roc_auc_score(np.r_[np.zeros(len(i0)), np.ones(len(i1))], np.r_[rs[:len(neg)][i0], rs[len(neg):][i1]]))
    return {
        "n_neg_rounds": len(neg), "n_pos_rounds": len(pos),
        "neg_4s_fpr": float((nc > 0.5).mean()), "neg_4s_fp_per_hr": float((nc > 0.5).sum() / hrs),
        "pos_4s_hit": float((pc > 0.5).mean()),
        "round_roc": float(roc_auc_score(y, rs)), "round_roc_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "seq_roc": float(roc_auc_score(y, sa)),
        "neg_seq_alarm_rounds": int(sum(r["seq_agg"] > 0.5 for r in neg)), "pos_seq_alarm_rounds": int(sum(r["seq_agg"] > 0.5 for r in pos)),
        "neg_any_clip_rounds": int(sum((np.array(r["clips"]) > 0.5).any() for r in neg)),
        "pos_any_clip_rounds": int(sum((np.array(r["clips"]) > 0.5).any() for r in pos)),
    }


def load_rounds(feat_root, groups):
    rounds = []
    meta = {}
    for fn, g in (("pro_metadata.json", "pro"), ("cheat_metadata_all24.json", "cheat")):
        for r in json.load(open(os.path.join(CONT_RES, fn), encoding="utf-8")):
            meta[r["id"]] = (g, r["dur_sec"])
    ctrl_meta = os.path.join(V3_DIR, "protocol", "ctrl_metadata_clean.json")
    if os.path.exists(ctrl_meta):
        for r in json.load(open(ctrl_meta, encoding="utf-8")):
            meta[r["id"]] = ("ctrl", r["dur_sec"])
    for rid, (g, dur) in sorted(meta.items()):
        if g not in groups:
            continue
        p = feat_root(rid, g)
        if os.path.exists(p):
            rounds.append({"id": rid, "group": g, "dur_sec": dur, "feat": np.load(p)})
    return rounds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=["v2", "v3", "p"], required=True)
    ap.add_argument("--groups", default="pro,cheat")
    a = ap.parse_args()
    groups = a.groups.split(",")
    assert (a.version == "p") == (VARIANT == "p"), "--version p <=> MASK_VARIANT=p"
    out = {"version": a.version, "groups": groups, "heads": {}}
    if a.version == "p":   # as v3: stride-1 features [::8] (the same extraction serves the stride analysis s14)
        for sub in ("external", "ctrl"):
            if os.path.isdir(os.path.join(V3_DIR, "features", f"{FT1}_s1", sub)):
                check_feature_dir(os.path.join(V3_DIR, "features", f"{FT1}_s1", sub))
        feat_root = lambda rid, g: os.path.join(V3_DIR, "features", f"{FT1}_s1", "ctrl" if g == "ctrl" else "external", rid + ".npy")
        rounds = load_rounds(feat_root, groups)
        for r in rounds:
            r["feat"] = r["feat"][::8]
        ck = lambda h: os.path.join(V3_DIR, "models", "heads", "ckpt", f"{FT1}_s8__pd__{h}__seed2025")
        heads = [h for h in HEADS if os.path.isdir(ck(h))]
    elif a.version == "v3":
        feat_root = lambda rid, g: os.path.join(V3_DIR, "features", "ft1_s1", "ctrl" if g == "ctrl" else "external", rid + ".npy")
        rounds = load_rounds(feat_root, groups)
        for r in rounds:
            r["feat"] = r["feat"][::8]
        ck = lambda h: os.path.join(V3_DIR, "models", "heads", "ckpt", f"ft1_s8__pd__{h}__seed2025")
        heads = [h for h in HEADS if os.path.isdir(ck(h))]  # baselines only once trained
    else:
        sub = {"pro": "pro_feats_v2", "cheat": "cheat_feats_v2", "ctrl": "ctrl_feats_v2"}
        feat_root = lambda rid, g: os.path.join(CONT_RES, sub[g], rid + ".npy") if g != "ctrl" else os.path.join(V3_DIR, "features", "v2_ctrl", rid + ".npy")
        rounds = load_rounds(feat_root, groups)
        dd = os.path.join(BASE_DIR, "revision_results", "debiased_models")
        v2ck = {"UR_DMU_seg16": "v2_ur_dmu_s16", "MGFN_seg16": "v2_mgfn_s16", "TransMIL_seg16": "v2_trans_s16",
                "RTFM_seg16": "v2_rtfm_s16", "DirectMLP_mean": "v2_direct_5fold"}
        ck = lambda h: ("V2", dd, v2ck[h])
        heads = list(v2ck)
    print("rounds:", {g: sum(r["group"] == g for r in rounds) for g in groups}, flush=True)
    for h in heads:
        c = ck(h)
        if isinstance(c, tuple):
            nets = []
            for k in range(5):
                net = HEADS[h][1]().to(device)
                net.load_state_dict(torch.load(os.path.join(c[1], f"{c[2]}_fold{k}.pkl"), map_location=device, weights_only=True))
                net.eval(); net.flag = "Test"; nets.append(net)
        else:
            nets = load_nets(c, h)
        pool = HEADS[h][3]
        res = evaluate(nets, pool, rounds)
        summ = {}
        for neg in [g for g in groups if g != "cheat"]:
            summ[neg] = {"ens": summarize(res["ens"], neg),
                         "single_fold_mean": {kk: float(np.mean([summarize(res[f"fold{k}"], neg)[kk] for k in range(5)]))
                                              for kk in ("neg_4s_fpr", "neg_4s_fp_per_hr", "round_roc", "seq_roc")}}
        out["heads"][h] = {"pool": pool, "summary": summ, "rows_ens": res["ens"]}
        print(h, "done", flush=True)
    od = RESULTS_DIR; os.makedirs(od, exist_ok=True)
    fn = os.path.join(od, f"external_{a.version}_{'_'.join(groups)}.json")
    json.dump(out, open(fn, "w"), indent=1)
    print("saved", fn)


if __name__ == "__main__":
    main()
