"""S22: does the strip just below the scoreboard mask carry class information? (2026-11-27, fixed before running)

At 224x224 the scoreboard box is rows [0, 34). A visual check of 15+15 clips showed that the bottom of the scoreboard
player cards (armour / equipment icons) is still visible in rows 34-37 for both classes.
Test : pixel strip -> standardised L2 logistic regression (C = 1.0, fixed, no tuning), pd split folds of s5
       (player-cluster GroupKFold, FT-overlap matches excluded), pooled out-of-fold ROC-AUC,
       stratified match bootstrap 95% CI (B = 2000) and paired bootstrap of the AUC difference.
Strips (rows, x = 54..170, the scoreboard box width; mean of frames at 25 / 50 / 75 % of the clip):
  edge     : rows 34-37   (exposed strip under the mask)
  control  : rows 60-63   (same size, plain game view; map / lighting differences alone can give AUC > 0.5)
  positive : rows 0-33    (the masked scoreboard itself; shows the test can detect information when present)
Decision rule: edge adds information if the paired bootstrap CI of AUC(edge) - AUC(control) lies entirely above 0.
Output: results/mask_edge_check_v3.json
"""
import json
import os
import sys
import time

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from v3_common import V3_DIR, HUD_RECTS_224, clip_mp4_path, read_list  # noqa: E402
import s5_heads as s5  # noqa: E402

X1, X2 = HUD_RECTS_224[1][2], HUD_RECTS_224[1][3]
Y2 = HUD_RECTS_224[1][1]
STRIPS = {"edge": (Y2, Y2 + 4), "control": (60, 64), "positive": (0, Y2)}


def frames_224(mp4):
    cap = cv2.VideoCapture(mp4); T = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); out = []
    for q in (0.25, 0.5, 0.75):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(T * q)); ok, f = cap.read()
        if ok:
            out.append(cv2.resize(f, (224, 224)).astype(np.float32))  # same cv2 default resize as the pipeline
    cap.release()
    assert out, mp4
    return np.mean(out, 0)


def main():
    assert Y2 == 34 and (X1, X2) == (54, 170), HUD_RECTS_224[1]
    list_name = s5.ensure_feature_set("ft1_s8")
    ns, bs, _, _ = s5.build_splits(list_name, "pd")
    names = {c: [os.path.basename(p)[:-4] for p in read_list("cs2_feat_8_ft1_hud_masked_v2", c)] for c in ("Normal", "Bot")}
    used = {"Normal": sorted({i for tr, te in ns for i in te}), "Bot": sorted({i for tr, te in bs for i in te})}
    feats = {k: {} for k in STRIPS}; t0 = time.time(); n = 0
    for c in ("Normal", "Bot"):
        for i in used[c]:
            f = frames_224(clip_mp4_path(names[c][i]))
            for k, (a, b) in STRIPS.items():
                feats[k][(c, i)] = f[a:b, X1:X2].reshape(-1) / 255.0
            n += 1
            if n % 500 == 0:
                print(f"  decoded {n} ({(time.time() - t0) / 60:.1f}m)", flush=True)
    res = {"strips": {k: list(v) for k, v in STRIPS.items()}, "x_range": [X1, X2], "n_clips": n, "auc": {}, "ci": {}}
    oof = {k: {} for k in STRIPS}
    for fold in range(5):
        te = [("Normal", i) for i in ns[fold][1]] + [("Bot", i) for i in bs[fold][1]]
        tr = [("Normal", i) for i in ns[fold][0]] + [("Bot", i) for i in bs[fold][0]]
        ytr = np.array([int(c == "Bot") for c, _ in tr])
        for k in STRIPS:
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
            clf.fit(np.stack([feats[k][key] for key in tr]), ytr)
            for key, s in zip(te, clf.predict_proba(np.stack([feats[k][key] for key in te]))[:, 1]):
                oof[k][key] = float(s)
        print(f"  fold {fold} done ({(time.time() - t0) / 60:.1f}m)", flush=True)
    keys = sorted(oof["edge"]); y = np.array([int(c == "Bot") for c, _ in keys])
    mid = np.array([names[c][i].split("-")[0] for c, i in keys])
    S = {k: np.array([oof[k][key] for key in keys]) for k in STRIPS}
    for k in STRIPS:
        res["auc"][k] = float(roc_auc_score(y, S[k]))
    rng = np.random.RandomState(42); um = {g: np.where(mid == g)[0] for g in np.unique(mid)}
    neg_m = [g for g in um if not g.startswith("Bot")]; pos_m = [g for g in um if g.startswith("Bot")]
    bs_auc = {k: [] for k in STRIPS}; bs_diff = []
    for _ in range(2000):
        sel = np.concatenate([um[g] for g in rng.choice(neg_m, len(neg_m))] + [um[g] for g in rng.choice(pos_m, len(pos_m))])
        a = {k: roc_auc_score(y[sel], S[k][sel]) for k in STRIPS}
        for k in STRIPS:
            bs_auc[k].append(a[k])
        bs_diff.append(a["edge"] - a["control"])
    pct = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    res["ci"] = {k: pct(v) for k, v in bs_auc.items()}
    res["diff_edge_minus_control"] = float(res["auc"]["edge"] - res["auc"]["control"]); res["diff_ci"] = pct(bs_diff)
    res["edge_adds_information"] = bool(res["diff_ci"][0] > 0)
    res["minutes"] = round((time.time() - t0) / 60, 1)
    json.dump(res, open(os.path.join(V3_DIR, "results", "mask_edge_check_v3.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
