# -*- coding: utf-8 -*-
"""S51: checks requested in the professor's final review (2026-12-07). No new model training.

1. Cancelled-only same-match result (M1-M7) for every head: k rank-1, one-sided exact binomial p (null 1/4),
   player-level AUC (S vs C1-C3), from the stored player scores in results_p/new_matches_eval_p.json.
2. Fixed-threshold alarm rate of same-match control segments recomputed on all matches (M1-M8) for the main head
   (UR-DMU seg16), with the s43 definition: per-fold internal-validation FPR-5% threshold, chunk alarm rate per fold,
   averaged over the 5 fold models. Reported for M1-M5 (parity with s43), M6-M8, M1-M8, M1-M7, and cheater segments.
3. Kill-count check: per match, final kills of S, C1-C3 (metadata), number of recorded rounds per player, kill rank
   and model-score rank (UR-DMU). Kills for S in M1/M2 are not recorded on disk -> null.
Player names are never written. Output: results_p/revision_checks_p.json
"""
import csv, json, os, sys
from math import comb
import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from v3_common import V3_DIR, VARIANT  # noqa: E402
import s19_unit_eval as s19  # noqa: E402
import s7_external as s7  # noqa: E402
import s49_new_matches_eval as s49  # noqa: E402

assert VARIANT == "p"
P = os.path.join(V3_DIR, "protocol")
MAIN = "UR_DMU_seg16"
ROLES = ("S", "C1", "C2", "C3")


def ptail(k, n):
    return float(sum(comb(n, i) * 0.25 ** i * 0.75 ** (n - i) for i in range(k, n + 1)))


def cancelled_only(nm):
    out = {}
    ms = [f"M{i}" for i in range(1, 8)]
    for h, d in nm["heads"].items():
        ps = d["player_scores"]
        ranks = {m: sorted([r for r in ROLES if f"{m}_{r}" in ps], key=lambda r: -ps[f"{m}_{r}"]).index("S") + 1 for m in ms}
        k = sum(v == 1 for v in ranks.values())
        pos = [ps[f"{m}_S"] for m in ms]; neg = [ps[f"{m}_{r}"] for m in ms for r in ROLES[1:]]
        out[h] = {"matches": ms, "S_ranks": ranks, "k_rank1": k, "n": len(ms), "p_one_sided": ptail(k, len(ms)),
                  "player_auc": float(roc_auc_score([1] * len(pos) + [0] * len(neg), pos + neg))}
    return out


def kills():
    K = {}
    for r in json.load(open(os.path.join(P, "ctrl_metadata_clean.json"), encoding="utf-8")):
        K[(r["match"].split("_")[0], r["role"])] = int(r["final_kills_in_match"])
    for i in range(3, 9):
        for r in csv.DictReader(open(os.path.join(P, f"m{i}_recording_metadata.csv"), encoding="utf-8-sig")):
            K[(r["match"], r["role"])] = int(r["final_kills_in_match"])
    return K


def main():
    nm = json.load(open(os.path.join(V3_DIR, "results_p", "new_matches_eval_p.json"), encoding="utf-8"))
    res = {"design": __doc__.strip(), "cancelled_only_M1_M7": cancelled_only(nm)}

    # 2. alarm rates (UR-DMU)
    T = s49.table()
    feats = {i: np.load(t[5])[::8] for i, t in enumerate(T) if t[1].startswith("M")}
    nets = s19.load_nets("p", MAIN); pool = s7.HEADS[MAIN][3]
    th = [x["fpr5"] for x in s19.val_thresholds(MAIN, "p")]
    per_fold = {i: [s19.chunk_scores(sc, f, pool) for sc in nets] for i, f in feats.items()}

    def alarm(ms, roles):
        ids = [i for i in per_fold if T[i][1] in ms and T[i][2] in roles]
        rates = [float((np.concatenate([per_fold[i][k] for i in ids]) > th[k]).mean()) for k in range(5)]
        return {"rate": float(np.mean(rates)), "n_rounds": len(ids),
                "n_chunks": int(sum(len(per_fold[i][0]) for i in ids))}
    M = lambda a, b: [f"M{i}" for i in range(a, b + 1)]
    res["alarm_UR_DMU_fpr5_fold_mean"] = {
        "ctrl_M1_M5": alarm(M(1, 5), ROLES[1:]), "ctrl_M6_M8": alarm(M(6, 8), ROLES[1:]),
        "ctrl_M1_M8": alarm(M(1, 8), ROLES[1:]), "ctrl_M1_M7": alarm(M(1, 7), ROLES[1:]),
        "S_M1_M8": alarm(M(1, 8), ("S",)), "S_M1_M7": alarm(M(1, 7), ("S",)),
        "per_match_ctrl": {m: alarm([m], ROLES[1:])["rate"] for m in M(1, 8)}}

    # 2b. ensemble (fold-mean chunk scores, mean threshold), leave-one-match-out threshold and review table, M1-M8
    ens = {i: np.mean(per_fold[i], axis=0) for i in per_fold}
    sel = lambda ms, roles: [i for i in per_fold if T[i][1] in ms and T[i][2] in roles]
    iS, iC = sel(M(1, 8), ("S",)), sel(M(1, 8), ROLES[1:])
    cat = lambda ids: np.concatenate([ens[i] for i in ids])
    th_ens = float(np.mean(th))
    res["alarm_ensemble_M1_M8"] = {"ctrl": float((cat(iC) > th_ens).mean()), "S": float((cat(iS) > th_ens).mean())}
    lomo = {}
    for m in M(1, 8):
        t95 = float(np.quantile(cat([i for i in iC if T[i][1] != m]), 0.95))
        lomo[m] = {"ctrl_fpr": float((cat([i for i in iC if T[i][1] == m]) > t95).mean()),
                   "S_recall": float((cat([i for i in iS if T[i][1] == m]) > t95).mean())}
    res["lomo_M1_M8"] = {"per_match": lomo, "mean_ctrl_fpr": float(np.mean([v["ctrl_fpr"] for v in lomo.values()])),
                         "mean_S_recall": float(np.mean([v["S_recall"] for v in lomo.values()]))}

    def review(ms, b, per_match):
        groups = [[m] for m in ms] if per_match else [ms]
        top_S = top_C = nS = nC = 0; hit = set(); nSr = 0
        for g in groups:
            ch = [(s, T[i][2] == "S", i) for i in sel(g, ROLES) for s in ens[i]]
            ch.sort(key=lambda x: -x[0]); top = ch[:int(np.ceil(b * len(ch)))]
            top_S += sum(x[1] for x in top); top_C += sum(not x[1] for x in top)
            nS += sum(x[1] for x in ch); nC += sum(not x[1] for x in ch)
            hit |= {x[2] for x in top if x[1]}; nSr += len(sel(g, ("S",)))
        return {"budget": b, "S_chunk_recall": top_S / nS, "S_rounds_hit": len(hit), "S_rounds": nSr, "ctrl_share_reviewed": top_C / nC}
    res["review_table_M1_M8"] = {"pooled": [review(M(1, 8), b, False) for b in (0.1, 0.2, 0.3, 0.5)],
                                 "per_match": [review(M(1, 8), b, True) for b in (0.1, 0.2, 0.3, 0.5)],
                                 "pooled_M1_M5_parity": review(M(1, 5), 0.3, False)}

    # 3. kills vs model rank (UR-DMU player scores from s49)
    ps = nm["heads"][MAIN]["player_scores"]; K = kills()
    rounds = {}
    for t in T:
        if t[1].startswith("M"):
            rounds[(t[1], t[2])] = rounds.get((t[1], t[2]), 0) + 1
    tab = {}
    for m in M(1, 8):
        rows = {}
        score_order = sorted(ROLES, key=lambda r: -ps[f"{m}_{r}"])
        known = [r for r in ROLES if (m, r) in K]
        kill_order = sorted(known, key=lambda r: -K[(m, r)]) if len(known) == 4 else None
        for r in ROLES:
            rows[r] = {"kills": K.get((m, r)), "rounds_recorded": rounds.get((m, r)), "score": ps[f"{m}_{r}"],
                       "score_rank": score_order.index(r) + 1,
                       "kill_rank": (kill_order.index(r) + 1) if kill_order else None}
        rows["S_top_killer"] = (kill_order[0] == "S") if kill_order else None
        tab[m] = rows
    res["kills_vs_score_UR_DMU"] = tab
    json.dump(res, open(os.path.join(V3_DIR, "results_p", "revision_checks_p.json"), "w", encoding="utf-8"), indent=1)
    for h, d in res["cancelled_only_M1_M7"].items():
        print(h, d["k_rank1"], "/", d["n"], round(d["p_one_sided"], 4), "AUC", round(d["player_auc"], 4))
    print(json.dumps(res["alarm_UR_DMU_fpr5_fold_mean"], indent=1))
    for m, rows in tab.items():
        print(m, {r: (rows[r]["kills"], rows[r]["score_rank"], rows[r]["rounds_recorded"]) for r in ROLES}, "S_top_killer", rows["S_top_killer"])


if __name__ == "__main__":
    main()
