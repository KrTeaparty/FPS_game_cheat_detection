"""S27: do the internal appearance / motion differences carry over to the same-match control? (2026-11-27, fixed before running)

Question: the internal Normal vs Bot clips differ in coarse appearance (28x28 block means of the temporal-mean frame,
AUC ~0.69-0.75 even with large masks) and in motion (temporal std). Is that cheating-related content, or a recording
difference between the two collections? Exp 19 rounds share match, round and recording conditions between the
sanctioned player and the controls, so a recording difference cannot separate them there.
Test: fit the classifier on ALL internal pd clips (standardised L2 logistic regression, C = 1.0), then score the 24
cheat rounds and 72 control rounds (temporal mean / std images of the whole round, same 224 resize) and report
ROC-AUC cheat vs control (stratified round bootstrap 95% CI, B = 2000), for each mask (v3, candidate B, centre-only)
and feature set (static = block means of the mean image; motion = block means of the std image).
Reading: internal-CV AUC well above 0.5 but transfer AUC ~0.5 -> the internal signal does not reflect who cheats in a
same-condition comparison (consistent with a recording difference). Caveat: internal clips are kill highlights,
Exp 19 rounds are continuous play, so part of a drop can be clip-type shift (Exp 20 removes this).
Output: results/transfer_check_exp19.json
"""
import json
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from v3_common import BASE_DIR, V3_DIR, HUD_RECTS_224  # noqa: E402


def round_stats(mp4):
    cap = cv2.VideoCapture(mp4); s = np.zeros((224, 224, 3)); s2 = np.zeros_like(s); n = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        f = cv2.resize(f, (224, 224)).astype(np.float64); s += f; s2 += f * f; n += 1
    cap.release()
    m = s / n; sd = np.sqrt(np.maximum(s2 / n - m * m, 0))
    return np.clip(m, 0, 255).astype(np.uint8), np.clip(sd * 2, 0, 255).astype(np.uint8)   # same encoding as s25 cache


def blockmeans(A, vb):
    n = len(A); out = np.zeros((n, 28, 28, 3), np.float32)
    for by in range(28):
        out[:, by] = np.asarray(A[:, by * 8:by * 8 + 8]).astype(np.float32).reshape(n, 8, 28, 8, 3).mean((1, 3)) / 255.0
    return out[:, vb].reshape(n, -1)


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import s5_heads as s5
    ns, bs, _, _ = s5.build_splits(s5.ensure_feature_set("ft1_s8"), "pd")
    keys = [("Normal", i) for i in sorted({i for _, te in ns for i in te})] + [("Bot", i) for i in sorted({i for _, te in bs for i in te})]
    pos = {k: j for j, k in enumerate(keys)}; y = np.array([int(c == "Bot") for c, _ in keys])
    folds = [([pos[("Normal", i)] for i in ns[f][0]] + [pos[("Bot", i)] for i in bs[f][0]],
              [pos[("Normal", i)] for i in ns[f][1]] + [pos[("Bot", i)] for i in bs[f][1]]) for f in range(5)]
    M = np.load(os.path.join(V3_DIR, "features", "clipstats224_mean.npy"), mmap_mode="r")
    S = np.load(os.path.join(V3_DIR, "features", "clipstats224_std.npy"), mmap_mode="r")
    ctrl = json.load(open(os.path.join(V3_DIR, "protocol", "ctrl_metadata_clean.json"), encoding="utf-8"))
    cheat = json.load(open(os.path.join(BASE_DIR, "continuous_eval_data", "results", "cheat_metadata_all24.json"), encoding="utf-8"))
    paths = [os.path.join(BASE_DIR, "continuous_eval_data", "raw_rounds", "cheat", c["id"] + ".mp4") for c in cheat] + \
            [os.path.join(V3_DIR, "ctrl_clean", c["id"] + ".mp4") for c in ctrl]
    with Pool(8) as pool:
        st = pool.map(round_stats, paths)
    RM = np.stack([a for a, _ in st]); RS = np.stack([b for _, b in st]); yr = np.array([1] * len(cheat) + [0] * len(ctrl))
    masks = {"v3": HUD_RECTS_224, "candB": json.load(open(os.path.join(V3_DIR, "protocol", "mask_candidates", "candB_gun.json"))),
             "centre_only": [[0, 72, 0, 224], [152, 224, 0, 224], [0, 224, 0, 40], [0, 224, 212, 224]]}
    rng = np.random.RandomState(42); ip = np.where(yr == 1)[0]; ineg = np.where(yr == 0)[0]
    res = {"n_cheat_rounds": len(cheat), "n_ctrl_rounds": len(ctrl), "results": {}}
    for mn, R in masks.items():
        cov = np.zeros((224, 224), bool)
        for a, b, c, d in R:
            cov[a:b, c:d] = True
        vb = ~(cov.reshape(28, 8, 28, 8).any((1, 3)))
        for fn, (Ai, Ar) in {"static": (M, RM), "motion": (S, RS), "static+motion": (None, None)}.items():
            if fn == "static+motion":
                Xi = np.c_[blockmeans(M, vb), blockmeans(S, vb)]; Xr = np.c_[blockmeans(RM, vb), blockmeans(RS, vb)]
            else:
                Xi = blockmeans(Ai, vb); Xr = blockmeans(Ar, vb)
            mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
            o = np.zeros(len(y))
            for tr, te in folds:
                o[te] = mk().fit(Xi[tr], y[tr]).predict_proba(Xi[te])[:, 1]
            sc = mk().fit(Xi, y).predict_proba(Xr)[:, 1]
            bsn = [roc_auc_score(yr[s], sc[s]) for s in (np.r_[rng.choice(ip, len(ip)), rng.choice(ineg, len(ineg))] for _ in range(2000))]
            res["results"][f"{mn}|{fn}"] = {"visible_blocks": int(vb.sum()), "internal_cv_auc": float(roc_auc_score(y, o)),
                                            "exp19_transfer_auc": float(roc_auc_score(yr, sc)),
                                            "exp19_transfer_ci": [float(np.percentile(bsn, 2.5)), float(np.percentile(bsn, 97.5))]}
            r = res["results"][f"{mn}|{fn}"]
            print(f"{mn:12s} {fn:14s} internal CV {r['internal_cv_auc']:.3f} | Exp19 transfer {r['exp19_transfer_auc']:.3f} "
                  f"[{r['exp19_transfer_ci'][0]:.3f}, {r['exp19_transfer_ci'][1]:.3f}]", flush=True)
    json.dump(res, open(os.path.join(V3_DIR, "results", "transfer_check_exp19.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
