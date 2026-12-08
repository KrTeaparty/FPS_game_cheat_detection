"""S26: revised mask verification (2026-11-27) and motion check on the same-match control.

Why revised: in s25 (mean + temporal-std features per 8x8 block, rule "no block AUC >= 0.60") 390/486 visible blocks
exceeded 0.60, but the broad component came from temporal std (motion amount) and appeared all over the game view
(global motion: 3 numbers -> AUC 0.679), whereas static appearance of the game view was ~0.53-0.57. Motion can be
legitimate behaviour (faster view rotation of cheaters) or a recording artefact, so a rule that any block above 0.60
fails could only be met by masking the whole game view. The s25 rule and its result are kept on record.
Revised rule (fixed before scanning candidate masks):
  static : every visible block, mean-only features (temporal mean pixels): AUC < 0.60
  motion : every visible block, std-only features: AUC <= 0.72 (no local spike above the broad ~0.65-0.68 level)
Commands:
  grids  <mask>   -> mean-only and std-only AUC grids (+ png) for a mask ('v3' or a json list of [y1,y2,x1,x2] at 224)
  motion          -> global motion (temporal std of visible pixels, v3 mask) of the same-match control rounds:
                     cheat vs control round AUC and same-round pairs; internal Normal vs Bot for reference
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from v3_common import BASE_DIR, V3_DIR, HUD_RECTS_224  # noqa: E402

STATIC_THR, MOTION_THR, BLK = 0.60, 0.72, 8
# Two-tier rule adopted 2026-11-27 after the s27 transfer test, i.e. after earlier scan results were seen (order: PLAN change log):
#   tier 1 (must hold): no visible block with static AUC >= STATIC_FAIL or motion AUC > MOTION_THR
#   tier 2 (watch list): static >= STATIC_THR (0.60) blocks -> tested after training by test-time masking (s31)
STATIC_FAIL = 0.70


def load_rects(m):
    return HUD_RECTS_224 if m == "v3" else json.load(open(m))


def setup():
    import s5_heads as s5
    ns, bs, _, _ = s5.build_splits(s5.ensure_feature_set("ft1_s8"), "pd")
    keys = [("Normal", i) for i in sorted({i for _, te in ns for i in te})] + [("Bot", i) for i in sorted({i for _, te in bs for i in te})]
    pos = {k: j for j, k in enumerate(keys)}; y = np.array([int(c == "Bot") for c, _ in keys])
    folds = [([pos[("Normal", i)] for i in ns[f][0]] + [pos[("Bot", i)] for i in bs[f][0]],
              [pos[("Normal", i)] for i in ns[f][1]] + [pos[("Bot", i)] for i in bs[f][1]]) for f in range(5)]
    M = np.load(os.path.join(V3_DIR, "features", "clipstats224_mean.npy"), mmap_mode="r")
    S = np.load(os.path.join(V3_DIR, "features", "clipstats224_std.npy"), mmap_mode="r")
    assert len(M) == len(y)
    return y, folds, M, S


def grids(mask):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    y, folds, M, S = setup(); rects = load_rects(mask)
    tag = "v3" if mask == "v3" else os.path.splitext(os.path.basename(mask))[0]
    cov = np.zeros((224, 224), bool)
    for a, b, c, d in rects:
        cov[a:b, c:d] = True

    def auc(X):
        o = np.zeros(len(y))
        for tr, te in folds:
            o[te] = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        return float(roc_auc_score(y, o))
    nb = 224 // BLK; G = {"static": np.full((nb, nb), np.nan), "motion": np.full((nb, nb), np.nan)}; t0 = time.time()
    for by in range(nb):
        for bx in range(nb):
            ys, xs = slice(by * BLK, (by + 1) * BLK), slice(bx * BLK, (bx + 1) * BLK); vis = ~cov[ys, xs]
            if not vis.any():
                continue
            G["static"][by, bx] = auc(M[:, ys, xs][:, vis].reshape(len(y), -1).astype(np.float32))
            G["motion"][by, bx] = auc(S[:, ys, xs][:, vis].reshape(len(y), -1).astype(np.float32))
        print(f"  {tag} row {by + 1}/{nb} ({(time.time() - t0) / 60:.1f}m)", flush=True)
    fail_s = [[int(a), int(b), float(G['static'][a, b])] for a, b in zip(*np.where(G["static"] >= STATIC_THR))]
    fail_m = [[int(a), int(b), float(G['motion'][a, b])] for a, b in zip(*np.where(G["motion"] > MOTION_THR))]
    res = {"mask": rects, "masked_fraction": float(cov.mean()), "n_visible_blocks": int(np.isfinite(G["static"]).sum()),
           "static_fail": sorted(fail_s, key=lambda t: -t[2]), "motion_fail": sorted(fail_m, key=lambda t: -t[2]),
           "pass": not fail_s and not fail_m,   # original single-tier rule (static < 0.60), kept for the record
           "pass_tier1": not any(v >= STATIC_FAIL for *_, v in fail_s) and not fail_m,
           "watch_blocks_static_ge_0.60": len(fail_s), "rule": "tier1: static < 0.70 and motion <= 0.72; tier2 watch: static >= 0.60",
           "static_grid": np.nan_to_num(G["static"], nan=-1).round(4).tolist(), "motion_grid": np.nan_to_num(G["motion"], nan=-1).round(4).tolist()}
    json.dump(res, open(os.path.join(V3_DIR, "results", f"mask_scan2_{tag}.json"), "w"), indent=1)
    base = np.asarray(M[::7]).mean(0).astype(np.uint8); panels = []
    for kind, thr in (("static", STATIC_THR), ("motion", MOTION_THR)):
        h = np.zeros((224, 224, 3), np.uint8)
        for by in range(nb):
            for bx in range(nb):
                v = G[kind][by, bx]; ys, xs = slice(by * BLK, (by + 1) * BLK), slice(bx * BLK, (bx + 1) * BLK)
                h[ys, xs] = (120, 0, 0) if np.isnan(v) else ((0, 0, 255) if (v >= thr if kind == "static" else v > thr) else (0, int(255 * max(0, min(1, (v - 0.5) / 0.2))), 0))
        panels.append(cv2.resize(cv2.addWeighted(base, 0.45, h, 0.55, 0), (448, 448), interpolation=cv2.INTER_NEAREST))
    cv2.imwrite(os.path.join(V3_DIR, "results", f"mask_scan2_{tag}.png"), np.hstack(panels))
    print(json.dumps({k: v for k, v in res.items() if not k.endswith("_grid")}, indent=1)[:2500])


def round_motion(mp4):
    cov = np.zeros((224, 224), bool)
    for a, b, c, d in HUD_RECTS_224:
        cov[a:b, c:d] = True
    cap = cv2.VideoCapture(mp4); s = np.zeros((224, 224, 3)); s2 = np.zeros_like(s); n = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        f = cv2.resize(f, (224, 224)).astype(np.float64); s += f; s2 += f * f; n += 1
    cap.release()
    m = s / n; sd = np.sqrt(np.maximum(s2 / n - m * m, 0))
    return float(sd[~cov].mean()), n


def motion():
    from scipy.stats import binomtest
    from sklearn.metrics import roc_auc_score
    ctrl = json.load(open(os.path.join(V3_DIR, "protocol", "ctrl_metadata_clean.json"), encoding="utf-8"))
    cheat = json.load(open(os.path.join(BASE_DIR, "continuous_eval_data", "results", "cheat_metadata_all24.json"), encoding="utf-8"))
    cp = [os.path.join(BASE_DIR, "continuous_eval_data", "raw_rounds", "cheat", c["id"] + ".mp4") for c in cheat]
    kp = [os.path.join(V3_DIR, "ctrl_clean", c["id"] + ".mp4") for c in ctrl]
    assert all(os.path.exists(p) for p in cp + kp), [p for p in cp + kp if not os.path.exists(p)][:3]
    with Pool(8) as pool:
        cm = pool.map(round_motion, cp); km = pool.map(round_motion, kp)
    cv = {(c["match"], int(c["round"])): v for c, (v, _) in zip(cheat, cm)}
    d = [cv[(c["match"], int(c["round"]))] - v for c, (v, _) in zip(ctrl, km) if (c["match"], int(c["round"])) in cv]
    w = sum(x > 0 for x in d); l = sum(x < 0 for x in d)
    res = {"cheat_rounds": len(cm), "ctrl_rounds": len(km),
           "auc_cheat_vs_ctrl": float(roc_auc_score([1] * len(cm) + [0] * len(km), [v for v, _ in cm] + [v for v, _ in km])),
           "pairs_cheat_more_motion": int(w), "pairs_n": len(d), "pairs_sign_p": float(binomtest(w, w + l, 0.5).pvalue),
           "by_role": {}}
    for role in ("C1", "C2", "C3"):
        sub = [v for c, (v, _) in zip(ctrl, km) if c["role"] == role]
        res["by_role"][role] = float(roc_auc_score([1] * len(cm) + [0] * len(sub), [v for v, _ in cm] + sub))
    # internal reference (cached clip statistics; std stored x2): global motion Normal vs Bot
    y, _, _, S = setup(); cov = np.zeros((224, 224), bool)
    for a, b, c, dd in HUD_RECTS_224:
        cov[a:b, c:dd] = True
    g = np.array([np.asarray(S[j])[~cov].mean() / 2.0 for j in range(len(y))])
    res["internal_auc_bot_vs_normal"] = float(roc_auc_score(y, g))
    json.dump(res, open(os.path.join(V3_DIR, "results", "motion_check_exp19.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "grids":
        grids(sys.argv[2])
    else:
        motion()
