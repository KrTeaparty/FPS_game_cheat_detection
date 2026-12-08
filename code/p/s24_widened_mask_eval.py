"""S24: how much do the TRAINED v3 models rely on the exposed HUD edges? (2026-11-27, rule fixed before s23 results)

Widening rule: for every strip that s23 flags as leaking, add a band of WIDEN = 10 px (at 224x224) just outside that
box edge (the 4-px strip + 6 px margin), clipped to the image, on top of the v3 mask (fill 0 after Kinetics
normalisation, as the v3 mask).
Control rule: for each band, a band of identical shape inside the plain game view: horizontal bands keep their x-range
and are moved to rows 100.. (stacked if several), vertical bands keep their height and are moved to x 100.. at rows 70..
(asserted not to touch any mask box or widened band).
Features: v3 Stage-1 I3D (best_i3d_v3.pth), stride 8, all pd clips, modes 'widen' and 'widenctrl' (one decode, two passes).
Evaluation: trained ft1_s8 pd UR-DMU seeds 2025-2027, each fold model scores only its own test fold (as s12),
rank-score ROC-AUC and Acc/FPR @0.50 for clean / widen / widenctrl.
Decision rule: "relies on the edges" if the paired match-bootstrap 95% CI (B = 1000) of
  [metric(clean) - metric(widen)] - [metric(clean) - metric(widenctrl)]   (metric = pooled Acc, and ROC-AUC)
lies entirely above 0 for at least 2 of the 3 seeds.
Outputs: features/ft1{widen,widenctrl}_s8/internal/*.npy, results/widened_mask_eval_v3.json
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from v3_common import HUD_RECTS_224, V3_DIR, clip_mp4_path, decode_u8_224, extract_feats, read_list, to_model_tensor  # noqa: E402

WIDEN = 10
EDGE_OF = {  # s23 strip -> (box index, side)
    "minimap_bottom": (0, "bottom"), "minimap_right": (0, "right"), "scoreboard_bottom": (1, "bottom"), "scoreboard_left": (1, "left"),
    "killfeed_bottom": (2, "bottom"), "killfeed_left": (2, "left"), "chat_top": (3, "top"), "chat_right": (3, "right"),
    "weapons_top": (4, "top"), "weapons_left": (4, "left"), "bottombar_top": (5, "top"),
}


def bands_from_scan():
    S = json.load(open(os.path.join(V3_DIR, "results", "mask_edge_scan_v3.json"), encoding="utf-8"))
    bands = []
    for k in S["leaking"]:
        bi, side = EDGE_OF[k]; y1, y2, x1, x2 = HUD_RECTS_224[bi]
        sy1, sy2, sx1, sx2 = S["strips"][k]["rect_224"]          # keep the strip's extent along the edge
        b = {"bottom": (y2, min(224, y2 + WIDEN), sx1, sx2), "top": (max(0, y1 - WIDEN), y1, sx1, sx2),
             "right": (sy1, sy2, x2, min(224, x2 + WIDEN)), "left": (sy1, sy2, max(0, x1 - WIDEN), x1)}[side]
        bands.append((k, b))
    return bands


def control_bands(bands):
    out = []; row = 100; col = 100
    for k, (y1, y2, x1, x2) in bands:
        h, w = y2 - y1, x2 - x1
        if w >= h:   # horizontal band
            c = (row, row + h, x1, x2); row += h + 2
        else:        # vertical band
            c = (70, 70 + h, col, col + w); col += w + 2
        out.append((k + "_ctrl", c))
    occupied = [tuple(r) for r in HUD_RECTS_224] + [b for _, b in bands]
    for k, (a, b, c, d) in out:
        assert 0 <= a < b <= 224 and 0 <= c < d <= 224, k
        assert not any(a < r[1] and r[0] < b and c < r[3] and r[2] < d for r in occupied), f"control {k} overlaps"
    return out


def apply_bands(v, bands):
    v = v.clone()
    for _, (a, b, c, d) in bands:
        v[:, :, a:b, c:d] = 0.0
    return v


def extract(bands, ctrls):
    from rev_step10_debiased_hud_pipeline import load_i3d_pair
    ext, _, _ = load_i3d_pair(os.path.join(V3_DIR, "models", "stage1", "best_i3d_v3.pth")); ext.eval()
    names = [os.path.basename(p)[:-4] for c in ("Normal", "Bot") for p in read_list("cs2_feat_8_ft1_hud_masked_v2", c)]
    ods = {m: os.path.join(V3_DIR, "features", f"ft1{m}_s8", "internal") for m in ("widen", "widenctrl")}
    for d in ods.values():
        os.makedirs(d, exist_ok=True)
    # parity: with no extra band the pipeline reproduces the stored v3 stride-8 features
    u8 = decode_u8_224(clip_mp4_path(names[0])); f0 = extract_feats(ext, to_model_tensor(u8, "v3"), stride=8)
    ref = np.load(os.path.join(V3_DIR, "features", "ft1_s8", "internal", names[0] + ".npy"))
    assert f0.shape == ref.shape and np.allclose(f0, ref, atol=2e-4), "v3 parity failed"
    print("v3 parity OK", flush=True)
    todo = [n for n in names if not all(os.path.exists(os.path.join(d, n + ".npy")) for d in ods.values())]
    t0 = time.time()
    for i, nm in enumerate(todo):
        v = to_model_tensor(decode_u8_224(clip_mp4_path(nm)), "v3")
        for m, bb in (("widen", bands), ("widenctrl", ctrls)):
            f = extract_feats(ext, apply_bands(v, bb), stride=8); assert np.isfinite(f).all()
            p = os.path.join(ods[m], nm); np.save(p + ".tmp.npy", f); os.replace(p + ".tmp.npy", p + ".npy")
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(todo)} {(time.time() - t0) / 60:.1f}m", flush=True)
    print(f"[done] extraction {(time.time() - t0) / 60:.1f}m", flush=True)


def evaluate():
    from s5_heads import HEADS
    from s6_metrics import clip_metrics, mid
    from s10_rescore import last_sigmoid, logits_of, rank_score
    from sklearn.metrics import roc_auc_score
    dev = torch.device("cuda")
    feat = lambda m, nm: np.load(os.path.join(V3_DIR, "features", "ft1_s8" if m == "clean" else f"ft1{m}_s8", "internal", nm + ".npy"))
    out = {"seeds": {}}
    for s in (2025, 2026, 2027):
        rec = json.load(open(os.path.join(V3_DIR, "models", "heads", "runs", f"ft1_s8__pd__UR_DMU_seg16__seed{s}.json")))
        Y, P, R, N = {}, {}, {}, None
        for m in ("clean", "widen", "widenctrl"):
            y, p, r, names = [], [], [], []
            for k, F in enumerate(rec["folds"]):
                n = HEADS["UR_DMU_seg16"][1]().to(dev)
                n.load_state_dict(torch.load(os.path.join(V3_DIR, "models", "heads", "ckpt", f"ft1_s8__pd__UR_DMU_seg16__seed{s}", f"fold{k}.pkl"), map_location=dev, weights_only=True))
                n.eval(); n.flag = "Test"; st = []; last_sigmoid(n).register_forward_hook(lambda mod, i, o, st=st: st.append(i[0].detach()))
                for nm, yy in zip(F["test_names"], F["test_labels"]):
                    z, _ = logits_of(n, st, feat(m, nm).astype(np.float32)); rk = rank_score(z, "max")
                    y.append(yy); r.append(rk); p.append(float(-np.expm1(-rk))); names.append(nm)
            Y[m], P[m], R[m] = np.array(y), np.array(p), np.array(r); N = names
            if m == "clean":
                ref = np.concatenate([F["test_scores"] for F in rec["folds"]])
                assert np.allclose(P[m].astype(np.float32), ref.astype(np.float32), atol=2e-6), "clean != S5"
        mm = {m: clip_metrics(Y[m], P[m], rank=R[m]) for m in P}
        y = Y["clean"]; g = np.array([mid(n) for n in N]); um = {u: np.where(g == u)[0] for u in np.unique(g)}
        negm = [u for u in um if not u.startswith("Bot")]; posm = [u for u in um if u.startswith("Bot")]
        rng = np.random.RandomState(42); dacc, droc = [], []
        for _ in range(1000):
            sel = np.concatenate([um[u] for u in rng.choice(negm, len(negm))] + [um[u] for u in rng.choice(posm, len(posm))])
            acc = {m: (((P[m][sel] > 0.5) == y[sel]).mean()) for m in P}; roc = {m: roc_auc_score(y[sel], R[m][sel]) for m in P}
            dacc.append((acc["clean"] - acc["widen"]) - (acc["clean"] - acc["widenctrl"]))
            droc.append((roc["clean"] - roc["widen"]) - (roc["clean"] - roc["widenctrl"]))
        pct = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        out["seeds"][s] = {m: {"acc": mm[m]["acc"], "fpr": mm[m]["fpr"], "rec": mm[m]["rec"], "roc_auc": mm[m]["roc_auc"]} for m in P}
        out["seeds"][s].update({"excess_drop_acc": float(np.mean(dacc)), "excess_drop_acc_ci": pct(dacc),
                                "excess_drop_roc": float(np.mean(droc)), "excess_drop_roc_ci": pct(droc)})
        print(f"seed{s}: " + " | ".join(f"{m} acc={mm[m]['acc']*100:.2f} roc={mm[m]['roc_auc']*100:.2f}" for m in P)
              + f" | excess acc drop CI {[round(x*100, 2) for x in pct(dacc)]} roc {[round(x*100, 2) for x in pct(droc)]}", flush=True)
    rel = sum(out["seeds"][s]["excess_drop_acc_ci"][0] > 0 or out["seeds"][s]["excess_drop_roc_ci"][0] > 0 for s in out["seeds"])
    out["relies_on_edges"] = bool(rel >= 2); out["n_seeds_with_excess_drop"] = int(rel)
    return out


if __name__ == "__main__":
    bands = bands_from_scan(); ctrls = control_bands(bands)
    print("bands:", bands, "\ncontrols:", ctrls, flush=True)
    if not bands:
        print("s23 found no leaking strip -> nothing to widen"); sys.exit(0)
    extract(bands, ctrls)
    res = evaluate(); res.update({"bands": bands, "controls": ctrls, "widen_px": WIDEN})
    json.dump(res, open(os.path.join(V3_DIR, "results", "widened_mask_eval_v3.json"), "w", encoding="utf-8"), indent=1)
    print("relies_on_edges:", res["relies_on_edges"], res["n_seeds_with_excess_drop"])
