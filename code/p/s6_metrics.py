"""S6: metrics/statistics from S5 run JSONs (pre-registered, PLAN_v3 section 4).

Library functions are pure (numpy/sklearn) so they can be parity-tested on v2 pooled scores first
(see `--selftest_v2`): the v2 headline numbers (89.08 +/- 2.68, Pooled CI [87.55, 90.55], FPR 14.35 ...) must reproduce.
"""
import argparse
import glob
import json
import os
import pickle
import sys
from collections import defaultdict

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, os.path.dirname(__file__))
from v3_common import BASE_DIR, V3_DIR, VARIANT, RESULTS_DIR, FT1, FT0  # noqa: E402


def mid(n):
    return os.path.basename(n).split("-")[0]


def clip_metrics(y, s, thr=0.5, rank=None):
    """Threshold metrics on probability `s`; ROC-AUC on `rank` (saturation-free monotone score) when given."""
    y = np.asarray(y).astype(int); p = (np.asarray(s) > thr).astype(int)
    tp = int(((p == 1) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    fp = int(((p == 1) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum())
    pre = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
    return {"acc": (tp + tn) / len(y), "pre": pre, "rec": rec, "f1": 2 * pre * rec / max(1e-12, pre + rec),
            "fpr": fp / max(1, fp + tn), "roc_auc": float(roc_auc_score(y, s if rank is None else rank)), "tp": tp, "tn": tn, "fp": fp, "fn": fn}


_M2C = None


def player_cluster(match_id):
    """match id -> player cluster id (revision_results/metadata_audit/match_player_metadata_list.csv)."""
    global _M2C
    if _M2C is None:
        import csv
        with open(os.path.join(BASE_DIR, "revision_results", "metadata_audit", "match_player_metadata_list.csv"), encoding="utf-8-sig") as f:
            _M2C = {r["match_id"]: r["player_cluster_id"] for r in csv.DictReader(f)}
    return _M2C.get(match_id, match_id)


def rec_at_fpr(y, s, t):
    fpr, tpr, _ = roc_curve(y, s); i = np.where(fpr <= t + 1e-12)[0]
    return float(tpr[i[-1]]) if len(i) else 0.0


def cluster_boot(y, s, names, fn, B=5000, seed=42, unit=None):
    """Stratified cluster bootstrap of a scalar statistic fn(y, s). unit: match id -> resampling unit (default: match)."""
    rng = np.random.RandomState(seed)
    mm = [mid(n) for n in names]
    m = np.array([mm_ if unit is None else unit(mm_) for mm_ in mm]); y = np.asarray(y); s = np.asarray(s)
    cls = {}
    for a_, b_ in zip(m, mm):
        cls.setdefault(a_, set()).add(b_.startswith("Normal"))
    assert all(len(v) == 1 for v in cls.values()), "resampling unit spans both classes"
    u = np.unique(m); idx = {k: np.where(m == k)[0] for k in u}
    un = [k for k in u if True in cls[k]]; ub = [k for k in u if False in cls[k]]
    out = []
    for _ in range(B):
        sel = np.concatenate([idx[k] for k in rng.choice(un, len(un))] + [idx[k] for k in rng.choice(ub, len(ub))])
        out.append(fn(y[sel], s[sel]))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def paired_perm_acc(y, sa, sb, names, B=5000, seed=42, thr=0.5, unit=None):
    rng = np.random.RandomState(seed)
    m = np.array([mid(n) if unit is None else unit(mid(n)) for n in names]); u = np.unique(m)
    ca = ((np.asarray(sa) > thr).astype(int) == y).astype(float); cb = ((np.asarray(sb) > thr).astype(int) == y).astype(float)
    dm = np.array([(ca[m == k] - cb[m == k]).sum() for k in u])
    obs = dm.sum() / len(y)
    perm = (rng.choice([-1.0, 1.0], size=(B, len(u))) @ dm) / len(y)
    c = int((np.abs(perm) >= abs(obs) - 1e-12).sum())
    return {"d_acc_pp": float(obs * 100), "count": c, "B": B, "p_ps": (c + 1) / (B + 1)}


def cp_ci(k, n, a=0.05):
    lo = 0.0 if k == 0 else stats.beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - a / 2, k + 1, n - k)
    return [float(lo), float(hi)]


def match_table(names, y, s):
    by = defaultdict(list); lab = {}
    for n, yy, ss in zip(names, y, s):
        by[mid(n)].append(ss); lab[mid(n)] = int(yy)
    ks = sorted(by)
    return ks, np.array([lab[k] for k in ks]), np.array([np.mean(by[k]) for k in ks])


def summarize_run(rec):
    """rec: S5 run json. Returns fold-mean / pooled / CI / match metrics."""
    F = rec["folds"]
    R = lambda f: f.get("test_rank", f["test_scores"])  # rank score (saturation-free) if present
    fm = [clip_metrics(f["test_labels"], f["test_scores"], rank=R(f)) for f in F]
    y = np.concatenate([f["test_labels"] for f in F]); s = np.concatenate([f["test_scores"] for f in F])
    sr = np.concatenate([R(f) for f in F])
    n = sum([f["test_names"] for f in F], [])
    pooled = clip_metrics(y, s, rank=sr)
    out = {
        "n_clips": int(len(y)), "n_pos": int(y.sum()), "trivial_all_pos_acc": float(y.mean()),
        "fold_mean": {k: float(np.mean([m[k] for m in fm])) for k in ("acc", "fpr", "f1", "roc_auc", "rec")},
        "fold_sd": {k: float(np.std([m[k] for m in fm], ddof=1)) for k in ("acc", "fpr", "roc_auc")},
        "pooled": {k: pooled[k] for k in ("acc", "fpr", "rec", "f1", "roc_auc")},
        "pooled_acc_ci": cluster_boot(y, s, n, lambda a, b: ((b > 0.5) == a).mean()),
        "pooled_roc_ci": cluster_boot(y, sr, n, lambda a, b: roc_auc_score(a, b)),
        "fm_rec_at_5fpr": [rec_at_fpr(f["test_labels"], R(f), 0.05) for f in F],
        "fm_rec_at_10fpr": [rec_at_fpr(f["test_labels"], R(f), 0.10) for f in F],
        "val": {"acc_mean": float(np.mean([f["val"]["acc"] for f in F])), "roc_mean": float(np.mean([f["val"]["roc_auc"] for f in F])),
                "fpr_mean": float(np.mean([f["val"]["fpr"] for f in F]))},
    }
    if rec.get("split") == "pd":  # sensitivity: resample player clusters (the pd grouping unit) instead of matches
        out["pooled_acc_ci_player"] = cluster_boot(y, s, n, lambda a, b: ((b > 0.5) == a).mean(), unit=player_cluster)
        out["pooled_roc_ci_player"] = cluster_boot(y, sr, n, lambda a, b: roc_auc_score(a, b), unit=player_cluster)
    # match level (match score = mean clip probability): fixed 0.50, threshold-free AUC, recall at match FPR 5% / 10%
    ks, my, ms = match_table(n, y, s)
    p05 = (ms > 0.5).astype(int)
    fp = int(((p05 == 1) & (my == 0)).sum()); fnn = int(((p05 == 0) & (my == 1)).sum())
    out["match_fixed05"] = {"n": len(ks), "acc": float((p05 == my).mean()), "fp": fp, "fn": fnn, "n_neg": int((my == 0).sum()), "n_pos": int(my.sum()),
                            "fpr_cp": cp_ci(fp, int((my == 0).sum())), "roc_auc": float(roc_auc_score(my, ms))}
    # threshold-free match AUC with stratified match bootstrap CI (added 11-26, before test viewing)
    # Recall at a fixed match FPR, read from the pooled test ROC (threshold-free operating point, same convention as the
    # clip-level FM Rec@FPR). Replaces the earlier per-fold "max(val normal match) + 0.002" rule: with 22 normal matches per
    # inner-val fold, a max (or 5%-tail) estimate is decided by a single match and swung recall from 74/128 to 125/128 across
    # seeds of the same model (changed 11-27).
    rng = np.random.RandomState(42); ineg = np.where(my == 0)[0]; ipos = np.where(my == 1)[0]; bs = []; b5 = []; b10 = []
    for _ in range(5000):
        sel = np.concatenate([rng.choice(ineg, len(ineg)), rng.choice(ipos, len(ipos))])
        bs.append(roc_auc_score(my[sel], ms[sel])); b5.append(rec_at_fpr(my[sel], ms[sel], 0.05)); b10.append(rec_at_fpr(my[sel], ms[sel], 0.10))
    pct = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    out["match_fixed05"]["roc_auc_ci"] = pct(bs)
    out["match_rec_at_fpr"] = {"rec5": rec_at_fpr(my, ms, 0.05), "rec5_ci": pct(b5), "rec10": rec_at_fpr(my, ms, 0.10), "rec10_ci": pct(b10)}
    return out


def selftest_v2():
    """Parity: feed v2 pooled scores of v2_UR_DMU_seg16 through clip_metrics/cluster_boot."""
    d = pickle.load(open(os.path.join(BASE_DIR, "revision_results", "exp11_phaseB_results.pickle"), "rb"))
    r = d["models"]["v2_UR_DMU_seg16"]
    y = np.asarray(r["pooled_labels"]).astype(int); s = np.asarray(r["pooled_scores"]); n = r["pooled_names"]
    pooled = clip_metrics(y, s)
    ci = cluster_boot(y, s, n, lambda a, b: ((b > 0.5) == a).mean())
    fold_acc = [m["acc"] * 100 for m in r["fold_05"]]
    res = {"pooled_acc": pooled["acc"] * 100, "pooled_fpr": pooled["fpr"] * 100, "pooled_roc": pooled["roc_auc"] * 100,
           "acc_ci": [c * 100 for c in ci], "fold_mean_acc": float(np.mean(fold_acc)), "fold_sd_acc": float(np.std(fold_acc, ddof=1))}
    exp = {"pooled_acc": 89.08, "pooled_fpr": 14.35, "pooled_roc": 93.80, "acc_ci": [87.55, 90.55], "fold_mean_acc": 89.08, "fold_sd_acc": 2.68}
    ok = all(abs(res[k] - exp[k]) < 0.006 for k in ("pooled_acc", "pooled_fpr", "pooled_roc", "fold_mean_acc", "fold_sd_acc")) and \
        all(abs(a - b) < 0.006 for a, b in zip(res["acc_ci"], exp["acc_ci"]))
    print(json.dumps(res, indent=1), "PASS" if ok else "FAIL")
    return ok




# ---------------------------------------------------------------------------------------------
# Aggregation over S5 runs
# ---------------------------------------------------------------------------------------------
def tag_in_variant(tag):
    pre = tag.split("__")[0].split("_s")[0]
    other = ("ft1p", "ft0p", "ft1v4", "ft0v4")
    if VARIANT == "v3":
        return pre.startswith(("ft1", "ft0")) and not pre.startswith(other)
    return pre.startswith((FT1, FT0))


def load_runs(variant="s5"):
    """variant: 's5' = original S5 float32 scores; 'rescored' = S10 float64 prob + rank score (same pooling);
    'seg16' = S10 post-hoc train-consistent pooling (16 averaged segments, MIL top-2 mean / MLP mean)."""
    sub = "runs" if variant == "s5" else "runs_rescored"
    runs = {}
    for p in sorted(glob.glob(os.path.join(V3_DIR, "models", "heads", sub, "*.json"))):
        r = json.load(open(p))
        if not tag_in_variant(r["tag"]):   # only this variant's runs (incl. its perturbation runs, e.g. ft1hudonly / ft1phudonly)
            continue
        if variant != "s5":
            sfx = "" if variant == "rescored" else "_seg16"
            for f in r["folds"]:
                for part in ("val", "test"):
                    f[f"{part}_scores"] = f[f"{part}_scores{sfx}"]
                    f[f"{part}_rank"] = f[f"{part}_scores{sfx}_rank"]
        runs[r["tag"]] = r
    return runs


def val_table(runs):
    """Validation-only table (safe to show before the adoption decision)."""
    rows = []
    for tag, r in runs.items():
        F = r["folds"]
        rows.append({"tag": tag, "val_acc": float(np.mean([f["val"]["acc"] for f in F])) * 100,
                     "val_roc": float(np.mean([f["val"]["roc_auc"] for f in F])) * 100,
                     "val_fpr": float(np.mean([f["val"]["fpr"] for f in F])) * 100,
                     "best_steps": [f["best_step"] for f in F], "minutes": r.get("minutes")})
    return rows


def pooled_arrays(r, rank=False):
    key = lambda f: f.get("test_rank", f["test_scores"]) if rank else f["test_scores"]
    y = np.concatenate([f["test_labels"] for f in r["folds"]]); s = np.concatenate([key(f) for f in r["folds"]])
    n = sum([f["test_names"] for f in r["folds"]], [])
    order = np.argsort(n, kind="stable")
    return y[order], s[order], [n[i] for i in order], np.concatenate([[k] * len(f["test_names"]) for k, f in enumerate(r["folds"])])[order]


def paired_vs(ra, rb):
    ya, sa, na, fa = pooled_arrays(ra); yb, sb, nb, fb = pooled_arrays(rb)
    assert na == nb and (ya == yb).all() and (fa == fb).all(), "runs not aligned"
    out = {"acc": paired_perm_acc(ya, sa, sb, na)}
    if ra.get("split") == "pd":
        out["acc_player"] = paired_perm_acc(ya, sa, sb, na, unit=player_cluster)
    _, sa, _, _ = pooled_arrays(ra, rank=True); _, sb, _, _ = pooled_arrays(rb, rank=True)  # rank scores for Rec@FPR
    for t in (0.05, 0.10):
        fm = lambda y, s, f: np.mean([rec_at_fpr(y[f == k], s[f == k], t) for k in range(5)])
        diff = fm(ya, sa, fa) - fm(ya, sb, fa)
        rng = np.random.RandomState(0); m = np.array([mid(x) for x in na]); boots = []
        groups = {(k, c): sorted(set(m[(fa == k) & (np.char.startswith(m.astype(str), "Normal") == (c == 0))])) for k in range(5) for c in (0, 1)}
        idx = {u: np.where(m == u)[0] for u in np.unique(m)}
        for _ in range(1000):
            sel = np.concatenate([idx[u] for g in groups.values() for u in rng.choice(g, len(g))])
            boots.append(fm(ya[sel], sa[sel], fa[sel]) - fm(ya[sel], sb[sel], fa[sel]))
        out[f"fm_rec_at_{int(t*100)}fpr_diff"] = {"diff_pp": float(diff * 100), "ci95_pp": [float(np.percentile(boots, 2.5) * 100), float(np.percentile(boots, 97.5) * 100)]}
    return out


def aggregate(variant="s5"):
    runs = load_runs(variant)
    res = {"val_table": val_table(runs), "runs": {}, "paired_vs_URDMU": {}}
    for tag, r in runs.items():
        res["runs"][tag] = summarize_run(r)
    for tag, r in runs.items():
        if "__pd__" in tag and "UR_DMU" not in tag and tag.startswith(f"{FT1}_s8"):
            ref = tag.split("__")
            ref_tag = f"{ref[0]}__pd__UR_DMU_seg16__{ref[3]}"
            if ref_tag in runs:
                res["paired_vs_URDMU"][tag] = paired_vs(runs[ref_tag], r)
    for tag in runs:  # FT0 and stride variants vs the variant's ft1 stride-8 UR-DMU (same split & seed)
        p = tag.split("__")
        if p[2] == "UR_DMU_seg16" and p[0] != f"{FT1}_s8" and p[1] == "pd":
            ref_tag = f"{FT1}_s8__pd__UR_DMU_seg16__{p[3]}"
            if ref_tag in runs:
                res["paired_vs_URDMU"][tag] = paired_vs(runs[ref_tag], runs[tag])
    res["variant"] = variant
    fn = os.path.join(RESULTS_DIR, {"s5": f"internal_{VARIANT}_summary.json", "rescored": f"internal_{VARIANT}_summary_rescored.json",
                                          "seg16": f"internal_{VARIANT}_summary_seg16_posthoc.json"}[variant])
    json.dump(res, open(fn, "w"), indent=1)
    print("saved", fn, "runs:", len(runs))
    for row in res["val_table"]:
        print(f"  VAL {row['tag']:45s} acc={row['val_acc']:.2f} roc={row['val_roc']:.2f} fpr={row['val_fpr']:.2f} min={row['minutes']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest_v2", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--variant", default="s5", choices=["s5", "rescored", "seg16"])
    a = ap.parse_args()
    if a.selftest_v2:
        sys.exit(0 if selftest_v2() else 1)
    if a.aggregate:
        aggregate(a.variant)
