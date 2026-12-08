# -*- coding: utf-8 -*-
"""S43: pre-registered expanded same-match analysis (M1-M5) + normal-matchmaking control (N1, N2). 2026-12-01.

Run once, after the inclusion cutoff recorded in protocol/PREREGISTRATION.md (2026-12-01 02:26 KST, before any score
of the new matches was computed). Scoring is identical to s19 (variant p): stride-1 features [::8], 26-window chunks,
training-loss pooling, 5-fold ensemble = mean of the 5 fold models' chunk probabilities; round score = mean chunk score;
player score = mean of the player's round scores. Alarm thresholds: per-fold internal-validation FPR 5% (s19 definition,
alarm rate averaged over the 5 fold models = the 37.03 % definition) and, for the ensemble scores, the mean of the 5 thresholds
(alarm_extra, added 2026-12-01 after the Gate 5 audit: these pre-registered items were missing in the first run).

Pre-registered analyses (PREREGISTRATION.md, sections added 2026-11-30 / 12-01):
  primary   : matches where S ranks 1st among {S, C1, C2, C3} (player score), one-sided exact binomial, null 1/4, M1-M5
  co-report : the same on the new matches only (M3-M5)
  secondary : round ROC S vs C; same-round pairs (S - mean C); pooled player-level AUC (S only / S+S2 / repeated players
              counted once); S rank-1 rate; S2 rank among {S2, C1, C2, C3}; author-as-control sensitivity (S vs the other
              controls, null 1/3); per-match control alarm rate; C1 vs C3 per match (sign test); leave-one-match-out
              threshold (95th pct of the other matches' control chunks); spinbot rounds vs other rounds (same-round control
              scores; M5 pre-registered, M1/M2 post hoc reported separately); operating table (review budgets).
  normal    : A_clean = normal-match K1-K3 chunk alarm rate vs A_ctrl = M1-M5 C1-C3 rate; verdict
              A_clean <= 10 % -> cheat-match context; A_clean >= 0.75 * A_ctrl -> matchmaking environment / new recording;
              otherwise (or if N1 and N2 fall in different verdict bands) -> indeterminate. Main head UR-DMU, single-fold mean.
Player names are used only to detect repeated players / the author and are never written to the output.
Output: results_p/expanded_eval_p.json
"""
import csv, json, os, sys
from math import comb
import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from v3_common import BASE_DIR, V3_DIR, VARIANT, FT1  # noqa: E402
import s19_unit_eval as s19  # noqa: E402
import s7_external as s7  # noqa: E402

assert VARIANT == "p", "run with MASK_VARIANT=p"
P = os.path.join(V3_DIR, "protocol")
FEAT = os.path.join(V3_DIR, "features", f"{FT1}_s1")
MATCHES = ["M1", "M2", "M3", "M4", "M5"]; NEW = ["M3", "M4", "M5"]; NORM = ["N1", "N2"]
AUTHOR_KEY = os.environ["AUTHOR_KEY"].strip().lower()   # author handle supplied at run time (not stored in code)
HEADS = s19.HEADS5 + ["Sultani_MIL", "RTFM_official", "MGFN_official"]
MAIN = "UR_DMU_seg16"


def binom_tail(k, n, p):
    return float(sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))) if n else None


def rounds_table():
    """[(id, match, role, round, group, feat_path, dur_sec, player_key, spin_flag)]"""
    T = []
    for r in json.load(open(os.path.join(BASE_DIR, "continuous_eval_data", "results", "cheat_metadata_all24.json"), encoding="utf-8")):
        T.append((r["id"], r["match"].split("_")[0], "S", int(r["round"]), "cheat", os.path.join(FEAT, "external", r["id"] + ".npy"),
                  float(r["dur_sec"]), "S_" + r["match"].split("_")[0], "spin" in r["style"].lower()))
    for r in json.load(open(os.path.join(P, "ctrl_metadata_clean.json"), encoding="utf-8")):
        T.append((r["id"], r["match"].split("_")[0], r["role"], int(r["round"]), "ctrl", os.path.join(FEAT, "ctrl", r["id"] + ".npy"),
                  float(r["dur_sec"]), r["player_name"].strip().lower(), False))
    for m in ("m3", "m4", "m5"):
        for r in csv.DictReader(open(os.path.join(P, f"{m}_recording_metadata.csv"), encoding="utf-8-sig")):
            g = "cheat" if r["role"] in ("S", "S2") else "ctrl"
            T.append((r["id"], r["match"], r["role"], int(r["round"]), g, os.path.join(FEAT, "external" if g == "cheat" else "ctrl", r["id"] + ".npy"),
                      float(r["death_or_end_sec"]) if r["death_or_end_sec"] else None, r["player_name"].strip().lower(),
                      r["role"] == "S" and "spinbot" in r["notes"].lower()))
    for r in csv.DictReader(open(os.path.join(P, "norm_recording_metadata.csv"), encoding="utf-8-sig")):
        T.append((r["id"], r["match"], r["role"], int(r["round"]), "norm", os.path.join(FEAT, "norm", r["id"] + ".npy"),
                  float(r["death_or_end_sec"]) if r["death_or_end_sec"] else None, r["player_name"].strip().lower(), False))
    for r in json.load(open(os.path.join(BASE_DIR, "continuous_eval_data", "results", "pro_metadata.json"), encoding="utf-8")):
        T.append((r["id"], "PRO", "PRO", 0, "pro", os.path.join(FEAT, "external", r["id"] + ".npy"), float(r["dur_sec"]), "pro", False))
    return T


def boot_rate(chunks_by_match, B=5000, seed=42):
    rng = np.random.RandomState(seed); ms = list(chunks_by_match); out = []
    for _ in range(B):
        pick = rng.choice(len(ms), len(ms))
        c = np.concatenate([chunks_by_match[ms[i]] for i in pick]); out.append(c.mean())
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def analyse(T, rows, per_fold, th):
    """rows: list of dicts aligned with T (ensemble chunk scores); per_fold[k][i]: fold-k chunk probabilities."""
    idx = {t[0]: i for i, t in enumerate(T)}
    R = lambda i: rows[i]["round_score"]
    res = {}
    # player scores
    players = {}
    for i, t in enumerate(T):
        if t[1] in MATCHES + NORM:
            players.setdefault((t[1], t[2]), []).append(i)
    pscore = {k: float(np.mean([R(i) for i in v])) for k, v in players.items()}
    pkey = {k: T[v[0]][7] for k, v in players.items()}
    # primary + co-report
    ranks = {}
    for m in MATCHES:
        cand = [r for r in ("S", "C1", "C2", "C3") if (m, r) in pscore]
        order = sorted(cand, key=lambda r: -pscore[(m, r)])
        ranks[m] = {"order": order, "S_rank": order.index("S") + 1, "player_scores": {r: pscore[(m, r)] for r in cand}}
    k_all = sum(ranks[m]["S_rank"] == 1 for m in MATCHES); k_new = sum(ranks[m]["S_rank"] == 1 for m in NEW)
    res["primary"] = {"matches": MATCHES, "k_rank1": k_all, "n": len(MATCHES), "p_one_sided": binom_tail(k_all, len(MATCHES), 0.25)}
    res["prospective_only"] = {"matches": NEW, "k_rank1": k_new, "n": len(NEW), "p_one_sided": binom_tail(k_new, len(NEW), 0.25)}
    res["ranks"] = ranks
    # S2
    s2 = {}
    for m in MATCHES:
        if (m, "S2") in pscore:
            cand = ["S2", "C1", "C2", "C3"]; order = sorted(cand, key=lambda r: -pscore[(m, r)])
            s2[m] = {"S2_rank": order.index("S2") + 1, "order": order}
    res["S2"] = {"per_match": s2, "k_rank1": sum(v["S2_rank"] == 1 for v in s2.values()), "n": len(s2),
                 "p_one_sided": binom_tail(sum(v["S2_rank"] == 1 for v in s2.values()), len(s2), 0.25)}
    # author sensitivity
    au = {}
    for m in MATCHES:
        crs = [r for r in ("C1", "C2", "C3") if AUTHOR_KEY in pkey[(m, r)]]
        if crs:
            cand = ["S"] + [r for r in ("C1", "C2", "C3") if r not in crs]; order = sorted(cand, key=lambda r: -pscore[(m, r)])
            au[m] = {"author_role": crs[0], "S_rank_without_author": order.index("S") + 1}
    ka = sum(v["S_rank_without_author"] == 1 for v in au.values())
    res["author_sensitivity"] = {"per_match": au, "k_rank1": ka, "n": len(au), "p_one_sided_null_1_3": binom_tail(ka, len(au), 1 / 3)}
    # pooled player-level AUC
    S_ = [pscore[(m, "S")] for m in MATCHES]; S2_ = [pscore[(m, "S2")] for m in MATCHES if (m, "S2") in pscore]
    C_ = [(pkey[(m, r)], pscore[(m, r)]) for m in MATCHES for r in ("C1", "C2", "C3")]
    auc = lambda pos, neg: float(roc_auc_score([1] * len(pos) + [0] * len(neg), pos + neg))
    dedup = {}
    for k, v in C_:
        dedup.setdefault(k, []).append(v)
    res["player_auc"] = {"S_vs_C": auc(S_, [v for _, v in C_]), "S_S2_vs_C": auc(S_ + S2_, [v for _, v in C_]),
                         "S_vs_C_repeated_players_once": auc(S_, [float(np.mean(v)) for v in dedup.values()]),
                         "n_S": len(S_), "n_S2": len(S2_), "n_C": len(C_), "n_C_unique": len(dedup),
                         "repeated_control_players": int(sum(len(v) > 1 for v in dedup.values()))}
    # round-level descriptive
    sel = lambda g, ms, roles: [i for i, t in enumerate(T) if t[4] == g and t[1] in ms and t[2] in roles]
    iS = sel("cheat", MATCHES, ("S",)); iC = sel("ctrl", MATCHES, ("C1", "C2", "C3"))
    res["round_roc_S_vs_C"] = {"all": auc([R(i) for i in iS], [R(i) for i in iC]),
                              "new_only": auc([R(i) for i in sel("cheat", NEW, ("S",))], [R(i) for i in sel("ctrl", NEW, ("C1", "C2", "C3"))])}
    pr = []
    for i in iS:
        cs = [R(j) for j in iC if T[j][1] == T[i][1] and T[j][3] == T[i][3]]
        if cs:
            pr.append(R(i) - np.mean(cs))
    res["round_pairs_S_minus_meanC"] = {"n": len(pr), "S_higher": int(sum(d > 0 for d in pr)), "note": "rounds are not independent; descriptive"}
    ens = lambda ids: np.concatenate([np.array(rows[i]["clips"]) for i in ids])
    # alarms
    def alarm(ids, k=None):
        if k is None:
            return float(np.mean([alarm(ids, k) for k in range(5)]))
        c = np.concatenate([per_fold[k][i] for i in ids]) if ids else np.array([]); return float((c > th[k]).mean()) if len(c) else None
    def by_match(ids):
        d = {}
        for i in ids:
            d.setdefault(T[i][1], []).append(np.mean([per_fold[k][i] > th[k] for k in range(5)], axis=0))
        return {m: np.concatenate(v) for m, v in d.items()}
    th_ens = float(np.mean(th))
    def alarm_ens(ids):
        return float((ens(ids) > th_ens).mean())
    def per_fold_rates(ids):
        return [float((np.concatenate([per_fold[k][i] for i in ids]) > th[k]).mean()) for k in range(5)]
    res["alarm_single_fold_mean_fpr5"] = {"ctrl_M1_M5": alarm(iC), "cheat_S_M1_M5": alarm(iS), "pro": alarm(sel("pro", ["PRO"], ("PRO",))),
                                          "ctrl_M1_M2": alarm(sel("ctrl", ["M1", "M2"], ("C1", "C2", "C3"))),
                                          "per_match_ctrl": {m: alarm(sel("ctrl", [m], ("C1", "C2", "C3"))) for m in MATCHES},
                                          "per_match_S": {m: alarm(sel("cheat", [m], ("S",))) for m in MATCHES}}
    # C1 vs C3
    c13 = {m: pscore[(m, "C1")] - pscore[(m, "C3")] for m in MATCHES}
    kc = sum(v > 0 for v in c13.values())
    res["C1_vs_C3"] = {"diff_per_match": c13, "k_C1_higher": kc, "n": len(c13), "sign_test_p_one_sided": binom_tail(kc, len(c13), 0.5)}
    # LOMO threshold (ensemble chunk scores)
    lomo = {}
    for m in MATCHES:
        others = [i for i in iC if T[i][1] != m]; t95 = float(np.quantile(ens(others), 0.95))
        lomo[m] = {"threshold": t95, "heldout_ctrl_fpr": float((ens([i for i in iC if T[i][1] == m]) > t95).mean()),
                   "heldout_S_chunk_recall": float((ens([i for i in iS if T[i][1] == m]) > t95).mean())}
    res["lomo_threshold"] = {"per_match": lomo, "mean_heldout_ctrl_fpr": float(np.mean([v["heldout_ctrl_fpr"] for v in lomo.values()])),
                             "mean_heldout_S_recall": float(np.mean([v["heldout_S_chunk_recall"] for v in lomo.values()]))}
    # spinbot
    sp = {}
    for m in MATCHES:
        srounds = {T[i][3]: T[i][8] for i in iS if T[i][1] == m}
        if not any(srounds.values()) or all(srounds.values()):
            continue
        cs = lambda flag: [R(j) for j in iC if T[j][1] == m and srounds.get(T[j][3]) == flag]
        sp[m] = {"n_spin_rounds": int(sum(srounds.values())), "ctrl_mean_spin": float(np.mean(cs(True))), "ctrl_mean_other": float(np.mean(cs(False))),
                 "diff": float(np.mean(cs(True)) - np.mean(cs(False))), "status": "pre-registered" if m in NEW else "post hoc (seen before)"}
    res["spinbot"] = sp
    # operating table (ensemble chunks pooled over M1-M5 and ranked, as in s40)
    ch = []
    for i in iS + iC:
        for s in rows[i]["clips"]:
            ch.append((s, T[i][2] == "S", T[i][0]))
    ch.sort(key=lambda x: -x[0]); n = len(ch); nS = sum(x[1] for x in ch)
    tab = []
    for b in (0.05, 0.10, 0.20, 0.30, 0.50):
        top = ch[:int(np.ceil(b * n))]; tS = sum(x[1] for x in top)
        tab.append({"budget": b, "S_chunk_recall": tS / nS, "S_rounds_hit": len({x[2] for x in top if x[1]}), "S_rounds": len(iS),
                    "ctrl_chunk_share_reviewed": (len(top) - tS) / (n - nS), "precision": tS / len(top)})
    res["operating_table"] = tab
    # normal matches
    iK = sel("norm", NORM, ("K1", "K2", "K3"))
    A_clean = alarm(iK); A_ctrl = alarm(iC)
    per = {m: alarm(sel("norm", [m], ("K1", "K2", "K3"))) for m in NORM}
    band = lambda a: "context" if a <= 0.10 else ("environment" if a >= 0.75 * A_ctrl else "middle")
    verdict = band(A_clean) if len({band(v) for v in per.values()}) == 1 and band(A_clean) != "middle" else "indeterminate"
    res["alarm_extra"] = {
        "A_clean_ci95_match_boot": boot_rate(by_match(iK)), "A_ctrl_ci95_match_boot": boot_rate(by_match(iC)),
        "ensemble_threshold": th_ens, "A_clean_ensemble_threshold": alarm_ens(iK), "A_ctrl_ensemble_threshold": alarm_ens(iC),
        "per_fold_thresholds": [float(x) for x in th], "per_fold_A_clean": per_fold_rates(iK), "per_fold_A_ctrl": per_fold_rates(iC),
        "C1_alarm_per_match": {m: alarm(sel("ctrl", [m], ("C1",))) for m in MATCHES}, "C3_alarm_per_match": {m: alarm(sel("ctrl", [m], ("C3",))) for m in MATCHES},
        "note": "boot: match-cluster bootstrap (B=5000) of fold-averaged chunk alarm flags; 2 normal / 5 cheat matches"}
    # post hoc (labelled): S rank on non-spin rounds only (M1, M2 contain spinbot rounds)
    ph = {}
    for m in ("M1", "M2", "M5"):
        nonspin = {T[i][3] for i in iS if T[i][1] == m and not T[i][8]}
        sc = {r: float(np.mean([R(i) for i in players[(m, r)] if T[i][3] in nonspin])) for r in ("S", "C1", "C2", "C3")} if nonspin else {}
        ph[m] = {"n_nonspin_rounds": len(nonspin), "scores": sc, "S_rank": (sorted(sc, key=lambda r: -sc[r]).index("S") + 1) if sc else None}
    res["posthoc_nonspin_S_rank"] = ph
    for m, v in res["spinbot"].items():
        v["n_other_rounds"] = int(sum(1 for i in iS if T[i][1] == m and not T[i][8]))
    res["normal_match"] = {"A_clean": A_clean, "A_ctrl": A_ctrl, "per_match": per, "bands": {m: band(v) for m, v in per.items()},
                           "rule": "<=0.10 context; >=0.75*A_ctrl environment; else / disagreeing matches indeterminate", "verdict": verdict,
                           "K_player_scores": {m: {r: pscore[(m, r)] for r in ("K1", "K2", "K3")} for m in NORM}}
    return res


def main():
    T = rounds_table()
    miss = [t[0] for t in T if not os.path.exists(t[5])]
    assert not miss, f"missing features: {miss[:5]} ... ({len(miss)})"
    feats = [np.load(t[5])[::8] for t in T]
    print({g: sum(t[4] == g for t in T) for g in ("pro", "cheat", "ctrl", "norm")}, flush=True)
    out = {"design": __doc__.strip(), "heads": {}}
    prev = json.load(open(os.path.join(V3_DIR, "results_p", "unit_eval_p.json"), encoding="utf-8"))["heads"]
    for h in HEADS:
        nets = s19.load_nets("p", h); pool = s7.HEADS[h][3]
        per_fold = [[s19.chunk_scores(sc, f, pool) for f in feats] for sc in nets]
        rows = []
        for i, t in enumerate(T):
            c = np.mean([per_fold[k][i] for k in range(5)], axis=0)
            rows.append({"id": t[0], "clips": c.tolist(), "round_score": float(c.mean())})
        # parity with the frozen s19 run for the rounds it already scored
        old = {r["id"]: r["round_score"] for r in prev[h]["rows"]}
        par = max(abs(old[r["id"]] - r["round_score"]) for r in rows if r["id"] in old)
        th = [x["fpr5"] for x in s19.val_thresholds(h, "p")]
        res = analyse(T, rows, per_fold, th)
        res["parity_max_abs_diff_vs_unit_eval_p"] = float(par)
        out["heads"][h] = res | {"rows": rows}
        print(h, "parity", f"{par:.2e}", "| primary", res["primary"]["k_rank1"], "/", res["primary"]["n"], f"p={res['primary']['p_one_sided']:.4f}",
              "| new", res["prospective_only"]["k_rank1"], "/", res["prospective_only"]["n"],
              "| A_clean", round(res["normal_match"]["A_clean"], 4), "A_ctrl", round(res["normal_match"]["A_ctrl"], 4), res["normal_match"]["verdict"], flush=True)
    json.dump(out, open(os.path.join(V3_DIR, "results_p", "expanded_eval_p.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
