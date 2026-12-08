"""Audit helpers (read-only). Replicates s5_heads.build_splits('pd') WITHOUT calling ensure_feature_set (which writes)."""
import csv, json, os
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

BASE = os.path.expandvars(r"$EXP_ROOT")
V3 = os.path.join(BASE, "rev3_clean_rerun_and_control")
RAW = os.path.expandvars(r"$REPO_ROOT\raw_data\Preprocessed_match_data")
OUT = os.path.join(V3, "reviews", "audit_out")
FT_OVERLAP = {"Bot_013", "Bot_014", "Bot_015", "Bot_055", "Bot_056", "Bot_061"}

def names(cls):
    with open(os.path.join(BASE, "list", f"cs2_feat_8_ft1_hud_masked_v2_{cls}.list")) as f:
        return [os.path.basename(l.strip().split()[0]).replace(".npy", "") for l in f if l.strip()]

def mp4(nm):
    mid = nm.split("-")[0]
    return os.path.join(RAW, "Normal_match" if mid.startswith("Normal") else "Bot_match", mid, nm + ".mp4")

def m2c():
    with open(os.path.join(BASE, "revision_results", "metadata_audit", "match_player_metadata_list.csv"), encoding="utf-8-sig") as f:
        return {r["match_id"]: r["player_cluster_id"] for r in csv.DictReader(f)}

def pd_index():
    """returns keys [(cls, idx, name)] in s26 row order, y, folds [(tr_pos, te_pos)], groups(cluster per key), match per key"""
    nn, bn = names("Normal"), names("Bot")
    nm = np.array([n.split("-")[0] for n in nn]); bm = np.array([n.split("-")[0] for n in bn])
    M = m2c()
    ncl = np.array([M.get(m, m) for m in nm]); bcl = np.array([M.get(m, m) for m in bm])
    nv = np.arange(len(nm)); bv = np.array([i for i, m in enumerate(bm) if m not in FT_OVERLAP])
    ns = [(nv[tr], nv[te]) for tr, te in GroupKFold(5).split(nv, groups=ncl[nv])]
    bs = [(bv[tr], bv[te]) for tr, te in GroupKFold(5).split(bv, groups=bcl[bv])]
    keys = [("Normal", i, nn[i]) for i in sorted({i for _, te in ns for i in te})] + [("Bot", i, bn[i]) for i in sorted({i for _, te in bs for i in te})]
    pos = {(c, i): j for j, (c, i, _) in enumerate(keys)}
    y = np.array([int(c == "Bot") for c, _, _ in keys])
    folds = [([pos[("Normal", i)] for i in ns[f][0]] + [pos[("Bot", i)] for i in bs[f][0]],
              [pos[("Normal", i)] for i in ns[f][1]] + [pos[("Bot", i)] for i in bs[f][1]]) for f in range(5)]
    grp = np.array([(ncl if c == "Normal" else bcl)[i] for c, i, _ in keys])
    mat = np.array([n.split("-")[0] for _, _, n in keys])
    return keys, y, folds, grp, mat

def auc1(y, x):
    """single-feature AUC, oriented as given and as max(a,1-a); NaN-safe"""
    x = np.asarray(x, float); ok = np.isfinite(x)
    if ok.sum() < 10 or len(np.unique(x[ok])) < 2 or len(np.unique(y[ok])) < 2:
        return None
    a = float(roc_auc_score(y[ok], x[ok]))
    return {"auc": round(a, 4), "auc_sym": round(max(a, 1 - a), 4), "n": int(ok.sum())}

def oof_logit(X, y, folds, C=1.0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    o = np.full(len(y), np.nan)
    for tr, te in folds:
        m = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(C=C, max_iter=5000)).fit(X[tr], y[tr])
        o[te] = m.predict_proba(X[te])[:, 1]
    fold_aucs = [float(roc_auc_score(y[te], o[te])) for _, te in folds]
    return float(roc_auc_score(y, o)), fold_aucs, o

def cluster_boot_ci(y, s, grp, B=2000, seed=0):
    rng = np.random.default_rng(seed); ug = np.unique(grp); idx = {g: np.where(grp == g)[0] for g in ug}
    vals = []
    for _ in range(B):
        sel = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        if len(np.unique(y[sel])) == 2:
            vals.append(roc_auc_score(y[sel], s[sel]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
