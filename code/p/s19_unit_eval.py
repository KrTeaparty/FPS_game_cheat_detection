"""S19: external + same-match-control evaluation in the TRAINING unit (replaces the inherited 4-s clip unit).

Unit: an internal training clip has a median of 26 stride-8 windows (pd set). Every external / control round is cut
into consecutive non-overlapping 26-window chunks (a last chunk shorter than 13 windows is merged into the previous
one; a round shorter than 26 windows is one chunk). Each chunk is scored exactly like a training clip is pooled by the
training loss: 16 averaged segments (rev_exp1 Train rule) -> MIL heads: mean of the top-2 segment scores; Direct MLP:
mean. Scores are computed in float64 from the pre-sigmoid logits (no saturation).
Round score = mean of its chunk scores (the same aggregation that is most stable at match level).
Ensemble = mean of the 5 fold models' chunk probabilities.
Alarm thresholds: 0.50, and per fold model the score at which ITS OWN internal-validation normal clips (same unit,
`val_scores_seg16`) have FPR 5% / 1%; alarm rates are computed per fold model and averaged (no fold sees data it was
trained on). v2 heads have no stored validation scores in this unit -> threshold 0.50 only.
Outputs: results/unit_eval_{v3,v2}.json, results/exp19_unit_{v3,v2}.json (pre-registered secondary analyses, s11)
Variant p (2026-11-28): --version p with MASK_VARIANT=p -> features/ft1p_s1/{external,ctrl} [::8] (as v3),
checkpoints ft1p_s8__pd__*, outputs in results_p/.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from v3_common import BASE_DIR, V3_DIR, VARIANT, RESULTS_DIR, FT1, check_feature_dir  # noqa: E402
import s7_external as s7  # noqa: E402  (HEADS incl. official baselines, load_rounds, summarize)
from s10_rescore import last_sigmoid, rank_score, seg16  # noqa: E402
import s11_exp19 as s11  # noqa: E402

device = torch.device("cuda")
CHUNK = 26
HEADS5 = ["UR_DMU_seg16", "MGFN_seg16", "TransMIL_seg16", "RTFM_seg16", "DirectMLP_mean"]


def chunks(n):
    if n <= CHUNK:
        return [(0, n)]
    b = list(range(0, n, CHUNK)); out = [(s, min(n, s + CHUNK)) for s in b]
    if out[-1][1] - out[-1][0] < CHUNK // 2:
        out[-2] = (out[-2][0], out[-1][1]); out.pop()
    return out


class Scorer:
    def __init__(self, net):
        self.net = net; self.store = []
        self.hooked = False
        try:
            last_sigmoid(net).register_forward_hook(lambda m, i, o: self.store.append(i[0].detach())); self.hooked = True
        except RuntimeError:
            pass

    @torch.inference_mode()
    def logits(self, x):
        self.store.clear()
        r = self.net(torch.from_numpy(x.astype(np.float32)).to(device).unsqueeze(0))
        z = r["logit"] if "logit" in r else self.store[-1]
        return z.reshape(-1).double().cpu().numpy()


def chunk_scores(scorer, feat, pool):
    out = []
    for a, b in chunks(len(feat)):
        z = scorer.logits(seg16(feat[a:b]))
        r = rank_score(z, "top2" if pool == "max" else "mean")
        out.append(float(-np.expm1(-r)))
    return np.array(out)


def tag8(version):
    return "ft1_s8" if version == "v3" else f"{FT1}_s8"


def load_nets(version, head):
    nets = []
    for k in range(5):
        n = s7.HEADS[head][1]().to(device)
        if version in ("v3", "p"):
            p = os.path.join(V3_DIR, "models", "heads", "ckpt", f"{tag8(version)}__pd__{head}__seed2025", f"fold{k}.pkl")
        else:
            v2ck = {"UR_DMU_seg16": "v2_ur_dmu_s16", "MGFN_seg16": "v2_mgfn_s16", "TransMIL_seg16": "v2_trans_s16",
                    "RTFM_seg16": "v2_rtfm_s16", "DirectMLP_mean": "v2_direct_5fold"}
            p = os.path.join(BASE_DIR, "revision_results", "debiased_models", f"{v2ck[head]}_fold{k}.pkl")
        n.load_state_dict(torch.load(p, map_location=device, weights_only=True)); n.eval(); n.flag = "Test"
        nets.append(Scorer(n))
    return nets


def val_thresholds(head, version="v3"):
    r = json.load(open(os.path.join(V3_DIR, "models", "heads", "runs_rescored", f"{tag8(version)}__pd__{head}__seed2025.json")))
    th = []
    for f in r["folds"]:
        neg = np.array([s for s, y in zip(f["val_scores_seg16"], f["val_labels"]) if y == 0])
        th.append({"fpr5": float(np.quantile(neg, 0.95)), "fpr1": float(np.quantile(neg, 0.99))})
    return th


def run(version):
    assert (version == "p") == (VARIANT == "p"), "--version p <=> MASK_VARIANT=p"
    if version == "p":
        for sub in ("external", "ctrl"):
            check_feature_dir(os.path.join(V3_DIR, "features", f"{FT1}_s1", sub))
        feat_root = lambda rid, g: os.path.join(V3_DIR, "features", f"{FT1}_s1", "ctrl" if g == "ctrl" else "external", rid + ".npy")
    elif version == "v3":
        feat_root = lambda rid, g: os.path.join(V3_DIR, "features", "ft1_s1", "ctrl" if g == "ctrl" else "external", rid + ".npy")
    else:
        sub = {"pro": "pro_feats_v2", "cheat": "cheat_feats_v2"}
        feat_root = lambda rid, g: os.path.join(s7.CONT_RES, sub[g], rid + ".npy") if g != "ctrl" else os.path.join(V3_DIR, "features", "v2_ctrl", rid + ".npy")
    rounds = s7.load_rounds(feat_root, ["pro", "cheat", "ctrl"])
    if version in ("v3", "p"):
        for r in rounds:
            r["feat"] = r["feat"][::8]
    print({g: sum(r["group"] == g for r in rounds) for g in ("pro", "cheat", "ctrl")}, flush=True)
    heads = HEADS5 + ([h for h in ("Sultani_MIL", "RTFM_official", "MGFN_official")
                       if os.path.isdir(os.path.join(V3_DIR, "models", "heads", "ckpt", f"{tag8(version)}__pd__{h}__seed2025"))] if version in ("v3", "p") else [])
    missing = []
    if version == "p":   # skip untrained heads (e.g. the single-head probe) but record them in the output
        missing = [h for h in heads if not os.path.isdir(os.path.join(V3_DIR, "models", "heads", "ckpt", f"{tag8(version)}__pd__{h}__seed2025"))]
        heads = [h for h in heads if h not in missing]
        if missing:
            print("WARNING heads without checkpoints, skipped:", missing, flush=True)
    ctrl_meta = json.load(open(s11.CTRL_META, encoding="utf-8")); cheat_meta = json.load(open(s11.CHEAT_META, encoding="utf-8"))
    out = {"version": version, "unit": f"{CHUNK} stride-8 windows (median internal clip), training-loss pooling", "heads": {}, "heads_missing": missing}
    x19 = {"version": version, "unit": out["unit"], "heads": {}, "heads_missing": missing}
    for h in heads:
        nets = load_nets(version, h); pool = s7.HEADS[h][3]
        per_fold = [[chunk_scores(sc, r["feat"], pool) for r in rounds] for sc in nets]
        rows = []
        for i, r in enumerate(rounds):
            c = np.mean([per_fold[k][i] for k in range(5)], axis=0)
            rows.append({"id": r["id"], "group": r["group"], "dur_sec": r["dur_sec"], "clips": c.tolist(), "n_chunks": len(c),
                         "round_score": float(c.mean()), "seq_max": float(c.max()), "seq_mean": float(c.mean()), "seq_agg": float(c.mean())})
        summ = {neg: s7.summarize(rows, neg) for neg in ("pro", "ctrl")}
        alarms = None
        if version in ("v3", "p"):
            th = val_thresholds(h, version); alarms = {}
            for key in ("fpr5", "fpr1", "p05"):
                rate = {g: [] for g in ("pro", "ctrl", "cheat")}; fph = {g: [] for g in ("pro", "ctrl")}
                for k in range(5):
                    t = 0.5 if key == "p05" else th[k][key]
                    for g in rate:
                        sel = [i for i, r in enumerate(rounds) if r["group"] == g]
                        cs = np.concatenate([per_fold[k][i] for i in sel]); rate[g].append(float((cs > t).mean()))
                        if g in fph:
                            fph[g].append(float((cs > t).sum() / (sum(rounds[i]["dur_sec"] for i in sel) / 3600.0)))
                alarms[key] = {f"{g}_chunk_alarm_rate": float(np.mean(v)) for g, v in rate.items()} | {f"{g}_fp_per_hr": float(np.mean(v)) for g, v in fph.items()}
                if key != "p05":
                    alarms[key]["thresholds"] = [float(x[key]) for x in th]   # full precision (rounding showed 0.99999999 as 1.0)
        from sklearn.metrics import roc_auc_score
        sf = {}
        for neg in ("pro", "ctrl"):
            idx = [i for i, r in enumerate(rounds) if r["group"] in (neg, "cheat")]
            y = [int(rounds[i]["group"] == "cheat") for i in idx]
            sf[neg] = float(np.mean([roc_auc_score(y, [per_fold[k][i].mean() for i in idx]) for k in range(5)]))
        out_sf = {"single_fold_mean_round_roc_vs_pro": sf["pro"], "single_fold_mean_round_roc_vs_ctrl": sf["ctrl"]}
        out["heads"][h] = {"pool": pool, "summary_vs_pro": summ["pro"], "summary_vs_ctrl": summ["ctrl"], "alarms_single_fold_mean": alarms, **out_sf,
                           "rows": [{k: v for k, v in r.items()} for r in rows]}
        x19["heads"][h] = s11.analyse_head(rows, ctrl_meta, cheat_meta, {"ens": summ["ctrl"], "single_fold_mean": {"round_roc": sf["ctrl"]}})
        print(f"{version} {h}: roundROC vs pro {summ['pro']['round_roc']*100:.2f} | vs ctrl {summ['ctrl']['round_roc']*100:.2f} "
              f"{[round(x*100, 2) for x in summ['ctrl']['round_roc_ci95']]} | ctrl chunk FPR@0.5 {summ['ctrl']['neg_4s_fpr']*100:.2f}"
              + (f" | @valFPR5: ctrl {alarms['fpr5']['ctrl_chunk_alarm_rate']*100:.2f} pro {alarms['fpr5']['pro_chunk_alarm_rate']*100:.2f} cheat {alarms['fpr5']['cheat_chunk_alarm_rate']*100:.2f}" if alarms else ""), flush=True)
    json.dump(out, open(os.path.join(RESULTS_DIR, f"unit_eval_{version}.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    json.dump(x19, open(os.path.join(RESULTS_DIR, f"exp19_unit_{version}.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    assert chunks(25) == [(0, 25)] and chunks(26) == [(0, 26)] and chunks(57) == [(0, 26), (26, 57)]
    assert chunks(60) == [(0, 26), (26, 60)] and chunks(70) == [(0, 26), (26, 52), (52, 70)]  # tail < 13 merged, >= 13 kept
    for v in sys.argv[1:] or ["v3", "v2"]:
        run(v)
