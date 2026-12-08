# -*- coding: utf-8 -*-
"""S39: planted-cue validation of the leak-audit scan (s26 static/motion block scan) — 2026-11-30.

Question: does the scan procedure find a class-correlated cue whose location and strength we know, and does it stay
silent when the same cue is not class-correlated? (Validates the procedure independently of the post-hoc rule changes.)

Design (fixed before running; also in PLAN_v3_clean_rerun.md):
- Data, folds, classifier, features: exactly s26 grids() (cached per-clip temporal mean/std at 224, pd split 5 folds,
  StandardScaler + LogisticRegression per 8x8 block, out-of-fold ROC-AUC).
- Cue: a 6x6 px random binary RGB logo (values 0/255, seed 39), alpha-blended onto every frame of the selected clips.
  For a constant overlay the per-clip temporal statistics transform exactly: mean' = (1-a) mean + a logo,
  std' = (1-a) std (then rounded to uint8 like the cache).
- Positions: 4 locations drawn with seed 39 inside fully visible mask-P blocks whose baseline static AUC < 0.60, with a
  random 0-7 px offset so the logo may straddle block borders.
- Strength alpha in {1, 0.5, 0.2, 0.1, 0.05, 0.02}; prevalence (fraction of Bot clips carrying it) in {1, 0.5, 0.25, 0.1}.
- Negative control: same logo at the same prevalence in BOTH classes (not class-informative) -> should not be flagged.
- Detection (the scan's own thresholds): tier-1 fail = static AUC >= 0.70 or motion AUC > 0.72 in any block overlapped
  by the logo; watch list = static AUC >= 0.60. Also reported: whether the cue block exceeds every untouched visible
  block of the mask-P scan (rank 1).
Output: results_p/planted_cue_scan.json
"""
import json, os, sys, time
from itertools import product
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from v3_common import V3_DIR, mask_rects  # noqa: E402

BLK, P = 8, 6
ALPHAS = [1.0, 0.5, 0.2, 0.1, 0.05, 0.02]
PREVS = [1.0, 0.5, 0.25, 0.1]
STATIC_THR, STATIC_FAIL, MOTION_THR = 0.60, 0.70, 0.72
G = {}


def auc_oof(X, y, folds):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    o = np.zeros(len(y))
    for tr, te in folds:
        o[te] = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, o))


def init(y, folds):
    G["y"], G["folds"] = y, folds


def job(args):
    key, Xs, Xm = args
    return key, auc_oof(Xs, G["y"], G["folds"]), auc_oof(Xm, G["y"], G["folds"])


def main():
    import s26_mask_scan2 as s26
    y, folds, M, S = s26.setup()
    rng = np.random.RandomState(39)
    logo = (rng.rand(P, P, 3) > 0.5).astype(np.float32) * 255
    cov = np.zeros((224, 224), bool)
    for a, b, c, d in mask_rects("p"):
        cov[a:b, c:d] = True
    base = np.array(json.load(open(os.path.join(V3_DIR, "results", "mask_scan2_candP_precise.json")))["static_grid"])
    nb = 224 // BLK
    full_vis = np.array([[not cov[i * BLK:(i + 1) * BLK, j * BLK:(j + 1) * BLK].any() for j in range(nb)] for i in range(nb)])
    # a position needs its own block and the right/down neighbours fully visible and quiet (logo can straddle)
    ok = [(i, j) for i in range(nb - 1) for j in range(nb - 1)
          if full_vis[i:i + 2, j:j + 2].all() and (base[i:i + 2, j:j + 2] < STATIC_THR).all() and (base[i:i + 2, j:j + 2] >= 0).all()]
    sel = [ok[k] for k in rng.choice(len(ok), 4, replace=False)]
    pos = [(i * BLK + int(rng.randint(0, BLK)), j * BLK + int(rng.randint(0, BLK))) for i, j in sel]   # logo top-left (y, x)
    bot = np.where(y == 1)[0]; nrm = np.where(y == 0)[0]
    subsets = {p: (rng.permutation(bot)[:int(round(p * len(bot)))], rng.permutation(nrm)[:int(round(p * len(nrm)))]) for p in PREVS}
    vis_max = float(base[base >= 0].max())
    jobs, meta = [], {}
    for pi, (py, px) in enumerate(pos):
        blocks = sorted({(yy // BLK, xx // BLK) for yy in (py, py + P - 1) for xx in (px, px + P - 1)})
        y0, x0 = min(b[0] for b in blocks) * BLK, min(b[1] for b in blocks) * BLK
        y1, x1 = (max(b[0] for b in blocks) + 1) * BLK, (max(b[1] for b in blocks) + 1) * BLK
        Rm = np.asarray(M[:, y0:y1, x0:x1]).astype(np.float32); Rs = np.asarray(S[:, y0:y1, x0:x1]).astype(np.float32)
        ly, lx = py - y0, px - x0
        conds = [("none", 0.0, 0.0)] + [(kind, a, p) for kind, a, p in product(("bot_only", "both"), ALPHAS, PREVS)]
        for kind, a, p in conds:
            m, s = Rm.copy(), Rs.copy()
            if kind != "none":
                idx = subsets[p][0] if kind == "bot_only" else np.concatenate(subsets[p])
                sl = (idx, slice(ly, ly + P), slice(lx, lx + P))
                m[sl] = np.round((1 - a) * m[sl] + a * logo); s[sl] = np.round((1 - a) * s[sl])
            for (bi, bj) in blocks:
                ys, xs = slice(bi * BLK - y0, (bi + 1) * BLK - y0), slice(bj * BLK - x0, (bj + 1) * BLK - x0)
                key = f"{pi}|{kind}|{a}|{p}|{bi},{bj}"
                jobs.append((key, m[:, ys, xs].reshape(len(y), -1), s[:, ys, xs].reshape(len(y), -1)))
        meta[pi] = {"logo_top_left_yx": [py, px], "blocks": [list(b) for b in blocks],
                    "baseline_static_grid": [float(base[b]) for b in blocks]}
    t0 = time.time(); print(len(jobs), "block AUCs", flush=True)
    with Pool(8, initializer=init, initargs=(y, folds)) as pool:
        out = {}
        for n, (k, st, mo) in enumerate(pool.imap_unordered(job, jobs, chunksize=4), 1):
            out[k] = (st, mo)
            if n % 100 == 0:
                print(f"  {n}/{len(jobs)} ({(time.time() - t0) / 60:.1f}m)", flush=True)
    res = {"design": __doc__.split("Design")[1].split("Output")[0].strip(), "untouched_visible_static_max": vis_max,
           "positions": meta, "conditions": {}}
    for pi in meta:
        for kind, a, p in [("none", 0.0, 0.0)] + list(product(("bot_only", "both"), ALPHAS, PREVS)):
            bl = [tuple(b) for b in meta[pi]["blocks"]]
            st = max(out[f"{pi}|{kind}|{a}|{p}|{b[0]},{b[1]}"][0] for b in bl)
            mo = max(out[f"{pi}|{kind}|{a}|{p}|{b[0]},{b[1]}"][1] for b in bl)
            res["conditions"][f"{pi}|{kind}|{a}|{p}"] = {"static_max": st, "motion_max": mo,
                "tier1_fail": bool(st >= STATIC_FAIL or mo > MOTION_THR), "watch": bool(st >= STATIC_THR), "rank1": bool(st > vis_max)}
    json.dump(res, open(os.path.join(V3_DIR, "results_p", "planted_cue_scan.json"), "w"), indent=1)
    print("saved; positions", meta)


if __name__ == "__main__":
    main()
