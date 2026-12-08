"""S23: information just OUTSIDE every HUD mask box (2026-11-27, fixed before running; extends s22).

s22 found that the 4 rows under the scoreboard box separate the classes (AUC 0.997 vs 0.547 for a game-view strip).
This scans every exposed 4-pixel strip that borders a mask box (at 224x224, the model input size) and is not covered
by another box, plus three game-view control strips, with the same test as s22:
  frame = mean of frames at 25/50/75 % (cv2 default resize to 224), strip pixels -> standardised L2 logistic
  regression (C = 1.0, fixed), pd split folds of s5, pooled out-of-fold ROC-AUC, stratified match bootstrap (B = 2000).
Decision rule: a strip "leaks" if the paired bootstrap 95% CI of AUC(strip) - mean AUC(controls) has lower bound > 0.02.
Output: results/mask_edge_scan_v3.json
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

assert HUD_RECTS_224 == [[0, 69, 0, 40], [0, 34, 54, 170], [0, 67, 157, 224], [143, 193, 0, 63], [170, 224, 195, 224], [193, 224, 0, 224]], HUD_RECTS_224
# (y1, y2, x1, x2) of each exposed strip; parts lying inside another box are excluded by construction
STRIPS = {
    "minimap_bottom": (69, 73, 0, 40), "minimap_right": (0, 69, 40, 44),
    "scoreboard_bottom": (34, 38, 54, 157), "scoreboard_left": (0, 34, 50, 54),
    "killfeed_bottom": (67, 71, 157, 224), "killfeed_left": (34, 67, 153, 157),
    "chat_top": (139, 143, 0, 63), "chat_right": (143, 193, 63, 67),
    "weapons_top": (166, 170, 195, 224), "weapons_left": (170, 193, 191, 195),
    "bottombar_top": (189, 193, 63, 195),
}
CONTROLS = {"ctrl_h1": (100, 104, 54, 170), "ctrl_h2": (120, 124, 63, 195), "ctrl_v1": (70, 140, 110, 114)}


def inside_box(y, x):
    return any(a <= y < b and c <= x < d for a, b, c, d in HUD_RECTS_224)


def frames_224(mp4):
    cap = cv2.VideoCapture(mp4); T = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); out = []
    for q in (0.25, 0.5, 0.75):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(T * q)); ok, f = cap.read()
        if ok:
            out.append(cv2.resize(f, (224, 224)).astype(np.float32))
    cap.release()
    assert out, mp4
    return np.mean(out, 0).astype(np.uint8)


def main():
    for k, (a, b, c, d) in {**STRIPS, **CONTROLS}.items():   # no strip pixel may already be masked
        assert not any(inside_box(y, x) for y in range(a, b) for x in range(c, d)), k
    list_name = s5.ensure_feature_set("ft1_s8")
    ns, bs, _, _ = s5.build_splits(list_name, "pd")
    names = {c: [os.path.basename(p)[:-4] for p in read_list("cs2_feat_8_ft1_hud_masked_v2", c)] for c in ("Normal", "Bot")}
    keys = [("Normal", i) for i in sorted({i for _, te in ns for i in te})] + [("Bot", i) for i in sorted({i for _, te in bs for i in te})]
    cache = os.path.join(V3_DIR, "features", "midframes224_v3.npy")
    if os.path.exists(cache):
        F = np.load(cache)
    else:
        t0 = time.time(); F = np.zeros((len(keys), 224, 224, 3), np.uint8)
        for j, (c, i) in enumerate(keys):
            F[j] = frames_224(clip_mp4_path(names[c][i]))
            if (j + 1) % 500 == 0:
                print(f"  decoded {j + 1} ({(time.time() - t0) / 60:.1f}m)", flush=True)
        np.save(cache, F)
    pos = {k: j for j, k in enumerate(keys)}
    y = np.array([int(c == "Bot") for c, _ in keys]); mid = np.array([names[c][i].split("-")[0] for c, i in keys])
    ALL = {**STRIPS, **CONTROLS}; S = {}
    for k, (a, b, c, d) in ALL.items():
        X = F[:, a:b, c:d].reshape(len(keys), -1).astype(np.float32) / 255.0; oof = np.zeros(len(keys))
        for fold in range(5):
            te = [pos[("Normal", i)] for i in ns[fold][1]] + [pos[("Bot", i)] for i in bs[fold][1]]
            tr = [pos[("Normal", i)] for i in ns[fold][0]] + [pos[("Bot", i)] for i in bs[fold][0]]
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(X[tr], y[tr])
            oof[te] = clf.predict_proba(X[te])[:, 1]
        S[k] = oof; print(f"  {k}: AUC {roc_auc_score(y, oof):.4f}", flush=True)
    rng = np.random.RandomState(42); um = {g: np.where(mid == g)[0] for g in np.unique(mid)}
    neg_m = [g for g in um if not g.startswith("Bot")]; pos_m = [g for g in um if g.startswith("Bot")]
    B = {k: [] for k in ALL}; D = {k: [] for k in STRIPS}
    for _ in range(2000):
        sel = np.concatenate([um[g] for g in rng.choice(neg_m, len(neg_m))] + [um[g] for g in rng.choice(pos_m, len(pos_m))])
        a = {k: roc_auc_score(y[sel], S[k][sel]) for k in ALL}; cm = np.mean([a[k] for k in CONTROLS])
        for k in ALL:
            B[k].append(a[k])
        for k in STRIPS:
            D[k].append(a[k] - cm)
    pct = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    cm0 = float(np.mean([roc_auc_score(y, S[k]) for k in CONTROLS]))
    res = {"n_clips": len(keys), "rule": "leak if CI low of AUC(strip) - mean AUC(controls) > 0.02", "control_mean_auc": cm0, "strips": {}}
    for k in ALL:
        res["strips"][k] = {"rect_224": list(ALL[k]), "auc": float(roc_auc_score(y, S[k])), "auc_ci": pct(B[k])}
        if k in STRIPS:
            res["strips"][k].update({"diff_vs_controls": res["strips"][k]["auc"] - cm0, "diff_ci": pct(D[k]), "leak": bool(pct(D[k])[0] > 0.02)})
    res["leaking"] = [k for k in STRIPS if res["strips"][k]["leak"]]
    json.dump(res, open(os.path.join(V3_DIR, "results", "mask_edge_scan_v3.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: (round(v["auc"], 4), v.get("leak")) for k, v in res["strips"].items()}, indent=1)); print("leaking:", res["leaking"])


if __name__ == "__main__":
    main()
