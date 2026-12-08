"""S25: full-frame information scan (2026-11-27, design fixed before running).

Purpose: find EVERY image region that separates Normal from Bot from appearance alone (HUD / recording artefacts),
so that the next mask is verified, not assumed. Unit = 8x8-pixel block of the 224x224 model input.
Per clip (ALL frames, cv2 default resize to 224 as the pipeline):
  mean[y, x, c] = temporal mean   (static overlays: HUD, avatars, icons)
  std[y, x, c]  = temporal std    (transient overlays: banners, kill notices, animated icons)
Per block: features = mean and std pixels of the block (pixels covered by the given mask set to 0), standardised L2
logistic regression (C = 1.0, fixed), pd split folds of s5, pooled out-of-fold ROC-AUC.
Rule: a block "carries class information" if AUC >= 0.60 (game-view control strips in s23: 0.53-0.57).
Also a whole-frame test: the same classifier on the 28x28 block-mean image (all unmasked blocks together).
Usage: python s25_info_scan.py --mask v3          (scan with the current v3 mask -> which regions leak)
       python s25_info_scan.py --mask <json file>  (verify a candidate mask: list of [y1,y2,x1,x2] at 224)
Outputs: features/clipstats224_{mean,std}.npy (cache), results/info_scan_<tag>.json, results/info_scan_<tag>.png
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from v3_common import V3_DIR, HUD_RECTS_224, clip_mp4_path, read_list  # noqa: E402

BLK = 8
THR = 0.60


def clip_stats(mp4):
    cap = cv2.VideoCapture(mp4); s = np.zeros((224, 224, 3), np.float64); s2 = np.zeros_like(s); n = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        f = cv2.resize(f, (224, 224)).astype(np.float64); s += f; s2 += f * f; n += 1
    cap.release()
    assert n > 0, mp4
    m = s / n; sd = np.sqrt(np.maximum(s2 / n - m * m, 0))
    return np.clip(m, 0, 255).astype(np.uint8), np.clip(sd * 2, 0, 255).astype(np.uint8), n  # std x2 into uint8


def load_stats(keys, names):
    fm = os.path.join(V3_DIR, "features", "clipstats224_mean.npy"); fs = os.path.join(V3_DIR, "features", "clipstats224_std.npy")
    if os.path.exists(fm) and os.path.exists(fs):
        return np.load(fm), np.load(fs)
    paths = [clip_mp4_path(names[c][i]) for c, i in keys]; t0 = time.time()
    M = np.zeros((len(keys), 224, 224, 3), np.uint8); S = np.zeros_like(M)
    with Pool(8) as pool:
        for j, (m, sd, n) in enumerate(pool.imap(clip_stats, paths, chunksize=4)):
            M[j], S[j] = m, sd
            if (j + 1) % 500 == 0:
                print(f"  stats {j + 1}/{len(keys)} ({(time.time() - t0) / 60:.1f}m)", flush=True)
    np.save(fm, M); np.save(fs, S)
    return M, S


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import s5_heads as s5
    ap = argparse.ArgumentParser(); ap.add_argument("--mask", default="v3"); a = ap.parse_args()
    rects = HUD_RECTS_224 if a.mask == "v3" else json.load(open(a.mask))
    tag = "v3" if a.mask == "v3" else os.path.splitext(os.path.basename(a.mask))[0]
    covered = np.zeros((224, 224), bool)
    for y1, y2, x1, x2 in rects:
        covered[y1:y2, x1:x2] = True
    list_name = s5.ensure_feature_set("ft1_s8")
    ns, bs, _, _ = s5.build_splits(list_name, "pd")
    names = {c: [os.path.basename(p)[:-4] for p in read_list("cs2_feat_8_ft1_hud_masked_v2", c)] for c in ("Normal", "Bot")}
    keys = [("Normal", i) for i in sorted({i for _, te in ns for i in te})] + [("Bot", i) for i in sorted({i for _, te in bs for i in te})]
    M, S = load_stats(keys, names)
    pos = {k: j for j, k in enumerate(keys)}; y = np.array([int(c == "Bot") for c, _ in keys])
    folds = [([pos[("Normal", i)] for i in ns[f][0]] + [pos[("Bot", i)] for i in bs[f][0]],
              [pos[("Normal", i)] for i in ns[f][1]] + [pos[("Bot", i)] for i in bs[f][1]]) for f in range(5)]

    def oof_auc(X):
        o = np.zeros(len(y))
        for tr, te in folds:
            o[te] = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        return float(roc_auc_score(y, o))

    nb = 224 // BLK; auc = np.full((nb, nb), np.nan); t0 = time.time()
    small_m = np.zeros((len(y), nb, nb, 3), np.float32); small_s = np.zeros_like(small_m)
    for by in range(nb):
        for bx in range(nb):
            ys, xs = slice(by * BLK, (by + 1) * BLK), slice(bx * BLK, (bx + 1) * BLK)
            vis = (~covered[ys, xs])[None, :, :, None]                      # masked pixels -> 0 (as the model input)
            mb = (M[:, ys, xs] * vis).astype(np.float32) / 255.0; sb = (S[:, ys, xs] * vis).astype(np.float32) / 255.0
            small_m[:, by, bx] = mb.mean((1, 2)); small_s[:, by, bx] = sb.mean((1, 2))
            if not vis.any():
                continue
            auc[by, bx] = oof_auc(np.concatenate([mb.reshape(len(y), -1), sb.reshape(len(y), -1)], 1))
        print(f"  row {by + 1}/{nb} ({(time.time() - t0) / 60:.1f}m) max so far {np.nanmax(auc) if np.isfinite(auc).any() else 0:.3f}", flush=True)
    whole = oof_auc(np.concatenate([small_m.reshape(len(y), -1), small_s.reshape(len(y), -1)], 1))
    flagged = [[int(by), int(bx), float(auc[by, bx])] for by, bx in zip(*np.where(auc >= THR))]
    res = {"mask": rects, "block_px": BLK, "threshold": THR, "n_clips": len(y), "whole_frame_auc": whole,
           "n_blocks_scanned": int(np.isfinite(auc).sum()), "n_flagged": len(flagged),
           "flagged_blocks_y_x_auc": sorted(flagged, key=lambda t: -t[2]), "auc_grid": np.where(np.isfinite(auc), auc, -1).round(4).tolist(),
           "auc_quantiles_scanned": {q: float(np.nanquantile(auc, q)) for q in (0.5, 0.9, 0.99)}}
    json.dump(res, open(os.path.join(V3_DIR, "results", f"info_scan_{tag}.json"), "w"), indent=1)
    # heat map: AUC per block (0.5 = black, >= 0.60 = red, masked = blue), on top of the class-mean frame
    base = M.mean(0).astype(np.uint8)
    heat = np.zeros((224, 224, 3), np.uint8)
    for by in range(nb):
        for bx in range(nb):
            v = auc[by, bx]; ys, xs = slice(by * BLK, (by + 1) * BLK), slice(bx * BLK, (bx + 1) * BLK)
            heat[ys, xs] = (120, 0, 0) if np.isnan(v) else ((0, 0, 255) if v >= THR else (0, int(255 * max(0, min(1, (v - 0.5) / 0.1))), 0))
    img = cv2.addWeighted(base, 0.45, heat, 0.55, 0)
    cv2.imwrite(os.path.join(V3_DIR, "results", f"info_scan_{tag}.png"), cv2.resize(img, (672, 672), interpolation=cv2.INTER_NEAREST))
    print(json.dumps({k: v for k, v in res.items() if k not in ("auc_grid",)}, indent=1)[:3000])


if __name__ == "__main__":
    main()
