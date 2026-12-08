"""S11: Exp 19 same-match control analysis exactly as protocol/PREREGISTRATION.md.

Input : results/external_{ver}_pro_cheat_ctrl.json   (s7_external.py --version {ver} --groups pro,cheat,ctrl)
        protocol/ctrl_metadata_clean.json             (s8_ctrl_prepare.py; id, match, role, player_name, round)
        continuous_eval_data/results/cheat_metadata_all24.json (id, match, round)
Primary   : round ROC-AUC, cheat rounds vs same-match control rounds (round score = mean of 4-s clip scores),
            stratified round bootstrap 95% CI  -> taken from s7 summary (ensemble + single-fold mean)
Secondary : (1) same-round pairs: share cheat > control, two-sided exact sign test (ties dropped)
            (2) control 4-s FPR@0.50 and FP/hr vs pro 15R
            (3) SeqMax>0.5 / SeqMean>0.5 round counts, cheat vs control
            (4) per-match player rank of the sanctioned player (player score = mean of its round scores; 1 = highest)
            (5) per control role (C1 / C2 / C3): round ROC vs cheat, 4-s FPR, pairs
All heads reported, threshold 0.50, no smoothing. Ensemble rows are used for secondary analyses.
Added 2026-11-28 (independent audit M5; added fields only, existing fields unchanged): rounds are dependent units
(each cheat round is paired with 3 controls of the same round; 2 sanctioned players), so also
  (6) pairs_round_mean: cheat - mean(3 controls) per round -> 24 pairs, exact sign test, and per match;
  (7) round_roc_cluster_boot_ci95: ROC with a round-cluster bootstrap (a round carries its cheat and control rounds
      together, resampled within each match, B = 2000);
  (8) within_round_perm: mean within-round AUC (share of same-round controls scored below the cheat round), null =
      the sanctioned player is any of the players of that round (Monte Carlo B = 10000, Phipson-Smyth p).
  n = 2 sanctioned players bounds any generalisation beyond these two matches.
Usage : python s11_exp19.py --version v3|p   |   python s11_exp19.py --selftest
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from v3_common import BASE_DIR, V3_DIR, VARIANT, RESULTS_DIR  # noqa: E402

CHEAT_META = os.path.join(BASE_DIR, "continuous_eval_data", "results", "cheat_metadata_all24.json")
CTRL_META = os.path.join(V3_DIR, "protocol", "ctrl_metadata_clean.json")


def analyse_head(rows, ctrl_meta, cheat_meta, summ):
    by = {r["id"]: r for r in rows}
    cheat = [by[c["id"]] | {"match": c["match"], "round": int(c["round"]), "player": "__sanctioned__"} for c in cheat_meta if c["id"] in by]
    ctrl = [by[c["id"]] | {"match": c["match"], "round": int(c["round"]), "player": c["player_name"], "role": c["role"]}
            for c in ctrl_meta if c["id"] in by]
    assert ctrl, "no control rounds found in the s7 output"
    assert all(r["group"] == "ctrl" for r in ctrl) and all(r["group"] == "cheat" for r in cheat)
    out = {"n_cheat_rounds": len(cheat), "n_ctrl_rounds": len(ctrl),
           "primary": {"ens_round_roc": summ["ens"]["round_roc"], "ens_round_roc_ci95": summ["ens"]["round_roc_ci95"],
                       "single_fold_mean_round_roc": summ["single_fold_mean"]["round_roc"]}}

    def pairs(sub):
        cs = {(c["match"], c["round"]): c["round_score"] for c in cheat}
        d = [cs[(r["match"], r["round"])] - r["round_score"] for r in sub if (r["match"], r["round"]) in cs]
        w = sum(x > 0 for x in d); l = sum(x < 0 for x in d)
        p = binomtest(w, w + l, 0.5).pvalue if w + l else None
        return {"n_pairs": len(d), "cheat_higher": int(w), "ctrl_higher": int(l), "ties": int(len(d) - w - l),
                "share_cheat_higher": (w / len(d)) if d else None, "sign_test_p": p}

    def roc(sub):
        y = [1] * len(cheat) + [0] * len(sub)
        return float(roc_auc_score(y, [c["round_score"] for c in cheat] + [r["round_score"] for r in sub])) if sub else None

    def fpr(sub):
        c = np.concatenate([r["clips"] for r in sub]); hrs = sum(r["dur_sec"] for r in sub) / 3600.0
        return {"clip_fpr": float((c > 0.5).mean()), "fp_per_hr": float((c > 0.5).sum() / hrs), "n_clips": int(len(c))}

    out["pairs_all"] = pairs(ctrl)
    out["ctrl_fpr"] = fpr(ctrl)
    out["seq_alarm_rounds"] = {g: {"seqmax_gt05": int(sum(r["seq_max"] > 0.5 for r in L)), "seqmean_gt05": int(sum(r["seq_mean"] > 0.5 for r in L)), "n": len(L)}
                               for g, L in (("cheat", cheat), ("ctrl", ctrl))}
    rank = {}
    for m in sorted({c["match"] for c in cheat}):
        ps = defaultdict(list)
        for r in [c for c in cheat if c["match"] == m] + [r for r in ctrl if r["match"] == m]:
            ps[r["player"]].append(r["round_score"])
        if "__sanctioned__" not in ps or len(ps) < 2:
            continue
        order = sorted(ps, key=lambda k: -np.mean(ps[k]))
        rank[m] = {"sanctioned_rank": order.index("__sanctioned__") + 1, "n_players": len(order),
                   "player_mean_scores": {k: float(np.mean(v)) for k, v in ps.items()}}
    out["player_rank"] = rank
    # (6)-(8): dependence-aware analyses (round = cluster of 1 cheat + its same-round controls)
    cs = {(c["match"], c["round"]): c["round_score"] for c in cheat}
    ks = defaultdict(list)
    for r in ctrl:
        if (r["match"], r["round"]) in cs:
            ks[(r["match"], r["round"])].append(r["round_score"])
    units = sorted(k for k in cs if ks.get(k))
    d = np.array([cs[u] - np.mean(ks[u]) for u in units])
    def sign(dd):
        w = int((dd > 0).sum()); l = int((dd < 0).sum())
        return {"n_pairs": int(len(dd)), "cheat_higher": w, "ctrl_mean_higher": l, "ties": int(len(dd) - w - l),
                "sign_test_p": binomtest(w, w + l, 0.5).pvalue if w + l else None}
    out["pairs_round_mean"] = sign(d) | {"by_match": {m: sign(d[[u[0] == m for u in units]]) for m in sorted({u[0] for u in units})}}
    rng = np.random.RandomState(42); bs = []
    by_m = defaultdict(list)
    for u in units:
        by_m[u[0]].append(u)
    for _ in range(2000):
        pick = [u for m in by_m for u in (by_m[m][i] for i in rng.randint(len(by_m[m]), size=len(by_m[m])))]
        yv = [1] * len(pick) + [0] * sum(len(ks[u]) for u in pick)
        sv = [cs[u] for u in pick] + [x for u in pick for x in ks[u]]
        bs.append(roc_auc_score(yv, sv))
    out["round_roc_cluster_boot_ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    wr = lambda c, k: float(np.mean([(c > x) + 0.5 * (c == x) for x in k]))
    obs = float(np.mean([wr(cs[u], ks[u]) for u in units])); cnt = 0; B = 10000
    for _ in range(B):
        vals = []
        for u in units:
            allv = [cs[u]] + ks[u]; j = rng.randint(len(allv))
            vals.append(wr(allv[j], allv[:j] + allv[j + 1:]))
        cnt += np.mean(vals) >= obs
    out["within_round_perm"] = {"mean_within_round_auc": obs, "n_rounds": len(units), "B": B, "p_one_sided": (cnt + 1) / (B + 1)}
    out["by_role"] = {}
    for role in sorted({r["role"] for r in ctrl}):
        sub = [r for r in ctrl if r["role"] == role]
        out["by_role"][role] = {"n_rounds": len(sub), "round_roc_vs_cheat": roc(sub), "fpr": fpr(sub), "pairs": pairs(sub)}
    return out


def run(ver):
    assert (ver == "p") == (VARIANT == "p"), "--version p <=> MASK_VARIANT=p"
    E = json.load(open(os.path.join(RESULTS_DIR, f"external_{ver}_pro_cheat_ctrl.json")))
    ctrl_meta = json.load(open(CTRL_META, encoding="utf-8"))
    cheat_meta = json.load(open(CHEAT_META, encoding="utf-8"))
    res = {"version": ver, "heads": {}}
    for h, d in E["heads"].items():
        res["heads"][h] = analyse_head(d["rows_ens"], ctrl_meta, cheat_meta, d["summary"]["ctrl"])
        res["heads"][h]["pro_reference"] = {"ens_clip_fpr": d["summary"]["pro"]["ens"]["neg_4s_fpr"],
                                            "single_fold_mean_clip_fpr": d["summary"]["pro"]["single_fold_mean"]["neg_4s_fpr"]}
    fn = os.path.join(RESULTS_DIR, f"exp19_{ver}.json")
    json.dump(res, open(fn, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("saved", fn)
    return res


def selftest():
    """Exercise every code path on synthetic rows (no real control data is read)."""
    rng = np.random.RandomState(0)
    cheat_meta = [{"id": f"c{m}{r}", "match": m, "round": r} for m, n in (("M1", 6), ("M2", 18)) for r in range(1, n + 1)]
    ctrl_meta = [{"id": f"k{m}{r}{role}", "match": m, "round": r, "role": role, "player_name": f"{m}_{role}"}
                 for m, n in (("M1", 6), ("M2", 18)) for r in range(1, n + 1) for role in ("C1", "C2", "C3")]
    mk = lambda i, g, mu: {"id": i, "group": g, "dur_sec": 60.0, "clips": list(rng.beta(2, 2, 15) * 0 + mu + rng.randn(15) * 0.1),
                           "round_score": 0.0, "seq_max": mu + 0.2, "seq_mean": mu}
    rows = [mk(c["id"], "cheat", 0.6) for c in cheat_meta] + [mk(c["id"], "ctrl", 0.3) for c in ctrl_meta]
    for r in rows:
        r["round_score"] = float(np.mean(r["clips"]))
    summ = {"ens": {"round_roc": 1.0, "round_roc_ci95": [1.0, 1.0]}, "single_fold_mean": {"round_roc": 1.0}}
    o = analyse_head(rows, ctrl_meta, cheat_meta, summ)
    assert o["n_cheat_rounds"] == 24 and o["n_ctrl_rounds"] == 72
    assert o["pairs_all"]["n_pairs"] == 72 and o["pairs_all"]["cheat_higher"] == 72 and o["pairs_all"]["sign_test_p"] < 1e-6
    assert o["player_rank"]["M1"]["sanctioned_rank"] == 1 and o["player_rank"]["M2"]["n_players"] == 4
    assert set(o["by_role"]) == {"C1", "C2", "C3"} and o["by_role"]["C1"]["round_roc_vs_cheat"] == 1.0
    assert o["seq_alarm_rounds"]["cheat"]["seqmean_gt05"] == 24 and o["seq_alarm_rounds"]["ctrl"]["seqmean_gt05"] == 0
    assert o["pairs_round_mean"]["n_pairs"] == 24 and o["pairs_round_mean"]["cheat_higher"] == 24
    assert set(o["pairs_round_mean"]["by_match"]) == {"M1", "M2"} and o["pairs_round_mean"]["by_match"]["M1"]["n_pairs"] == 6
    lo, hi = o["round_roc_cluster_boot_ci95"]; assert lo <= 1.0 <= hi + 1e-12
    assert o["within_round_perm"]["mean_within_round_auc"] == 1.0 and o["within_round_perm"]["p_one_sided"] < 1e-3
    print("selftest PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=["v2", "v3", "p"])
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        run(a.version)
