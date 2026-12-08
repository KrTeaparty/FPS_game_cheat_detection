"""S15 (CPU): calibration, PPV under assumed prevalence, and per-cheat-style external results (R1 class priors /
calibration / FP per hour, R2+R6 per-category). No model is re-run.

Internal (pd split, ft1_s8, all heads x 3 seeds, S10 re-scored OOF probabilities, threshold 0.50):
  * reliability curve (10 equal-width bins), ECE, Brier score
  * PPV(pi) = TPR*pi / (TPR*pi + FPR*(1-pi)) for assumed clip-level prevalence pi in {0.5, 1, 5, 10}%,
    95% CI from the stratified match bootstrap of (TPR, FPR) (B=2000). Prevalence is an ASSUMPTION (the dataset's
    balance is not the deployment prevalence); reported as intervals only (PLAN section 4).
External (results/external_v3_pro_cheat.json, 5-fold ensemble): per cheat style (cheat_metadata_all24.json 'style')
  4-s clip hit rate @0.50 and mean round score; descriptive only (n per style is small).
Output: results/calibration_ppv_types_v3.json
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from v3_common import BASE_DIR, V3_DIR, VARIANT, RESULTS_DIR, FT1  # noqa: E402
from s6_metrics import load_runs, mid  # noqa: E402

PREV = [0.005, 0.01, 0.05, 0.10]


def reliability(y, p, nb=10):
    edges = np.linspace(0, 1, nb + 1); rows = []; ece = 0.0
    for i in range(nb):
        m = (p >= edges[i]) & ((p < edges[i + 1]) if i < nb - 1 else (p <= edges[i + 1]))
        if m.sum():
            rows.append({"bin": [float(edges[i]), float(edges[i + 1])], "n": int(m.sum()), "mean_pred": float(p[m].mean()), "frac_pos": float(y[m].mean())})
            ece += m.sum() / len(y) * abs(p[m].mean() - y[m].mean())
    return rows, float(ece)


def ppv(tpr, fpr, pi):
    d = tpr * pi + fpr * (1 - pi)
    return float(tpr * pi / d) if d > 0 else float("nan")


def boot_rates(y, s, names, B=2000, seed=0):
    rng = np.random.RandomState(seed)
    m = np.array([mid(n) for n in names]); u = np.unique(m); idx = {k: np.where(m == k)[0] for k in u}
    un = [k for k in u if k.startswith("Normal")]; ub = [k for k in u if not k.startswith("Normal")]
    out = []
    for _ in range(B):
        sel = np.concatenate([idx[k] for k in rng.choice(un, len(un))] + [idx[k] for k in rng.choice(ub, len(ub))])
        yy, pp = y[sel], s[sel] > 0.5
        out.append((pp[yy == 1].mean(), pp[yy == 0].mean()))
    return np.array(out)


def main():
    runs = load_runs("rescored")
    res = {"internal": {}, "external_by_style": {}}
    for tag, r in sorted(runs.items()):
        if not (tag.startswith(f"{FT1}_s8__pd__")):
            continue
        y = np.concatenate([f["test_labels"] for f in r["folds"]]).astype(int)
        p = np.concatenate([f["test_scores"] for f in r["folds"]]).astype(float)
        n = sum([f["test_names"] for f in r["folds"]], [])
        rows, ece = reliability(y, p)
        tpr = float((p[y == 1] > 0.5).mean()); fpr = float((p[y == 0] > 0.5).mean())
        bt = boot_rates(y, p, n)
        pp = {}
        for pi in PREV:
            vals = np.array([ppv(a, b, pi) for a, b in bt])
            pp[str(pi)] = {"point": ppv(tpr, fpr, pi), "ci95": [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]}
            assert pp[str(pi)]["ci95"][0] <= pp[str(pi)]["point"] + 1e-12  # Gate 2 sanity (point inside or at CI)
        res["internal"][tag] = {"brier": float(np.mean((p - y) ** 2)), "ece_10bin": ece, "reliability": rows,
                                "tpr_at_05": tpr, "fpr_at_05": fpr, "ppv": pp, "n": int(len(y))}
    # external by style
    meta = {r["id"]: r for r in json.load(open(os.path.join(BASE_DIR, "continuous_eval_data", "results", "cheat_metadata_all24.json"), encoding="utf-8"))}
    E = json.load(open(os.path.join(RESULTS_DIR, f"external_{VARIANT}_pro_cheat.json")))
    for h, d in E["heads"].items():
        by = defaultdict(list)
        for r in d["rows_ens"]:
            if r["group"] == "cheat":
                by[meta[r["id"]]["style"]].append(r)
        res["external_by_style"][h] = {st: {"n_rounds": len(L), "rounds": [r["id"] for r in L],
                                            "clip_hit_at_05": float((np.concatenate([r["clips"] for r in L]) > 0.5).mean()),
                                            "n_clips": int(sum(len(r["clips"]) for r in L)),
                                            "mean_round_score": float(np.mean([r["round_score"] for r in L]))} for st, L in sorted(by.items())}
    fn = os.path.join(RESULTS_DIR, f"calibration_ppv_types_{VARIANT}.json")
    json.dump(res, open(fn, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    for tag in [t for t in res["internal"] if "seed2025" in t]:
        r = res["internal"][tag]
        print(f"{tag:42s} Brier={r['brier']:.4f} ECE={r['ece_10bin']:.4f} PPV@1%={r['ppv']['0.01']['point']*100:.2f} {[round(x*100,2) for x in r['ppv']['0.01']['ci95']]}")
    for st, v in res["external_by_style"]["UR_DMU_seg16"].items():
        print("style", st, v["n_rounds"], round(v["clip_hit_at_05"] * 100, 2))
    print("saved", fn)


if __name__ == "__main__":
    main()
