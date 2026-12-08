"""S31: does the trained mask-P model rely on the remaining weak blocks? (2026-11-28, rule fixed before running)

Weak blocks: visible 8x8 blocks (at 224) of mask P whose static block AUC (results/mask_scan2_candP_precise.json,
temporal-mean pixels, pd folds) is >= 0.60 (all are < 0.70 by construction of P).
Control blocks: for each weak block, one visible block in the same block row (nearest row if the row has none left)
with static AUC < 0.56 and not weak, drawn with RandomState(42) without replacement -> same count and same vertical
distribution, disjoint from the weak set.
Test-time masking (zero after Kinetics normalisation, on top of mask P) with the P Stage-1 backbone (best_i3d_p.pth),
stride 8, all pd clips; modes 'weak' and 'weakctrl' (one decode, two passes). Parity: no extra block -> stored ft1p_s8.
Model: trained ft1p_s8 pd UR-DMU seed 2025 (the 3-seed version runs in the full run), each fold model scores its own
test fold, logit rank scores (as s24/s29).
Decision rule: "relies on weak blocks" if the match-bootstrap 95% CI (B = 1000, stratified by class) of
  [metric(clean) - metric(weak)] - [metric(clean) - metric(weakctrl)]   (metric = pooled Acc @0.5, and ROC-AUC)
lies entirely above 0 for either metric.
Pre-set consequence: no reliance -> mask P stands. Reliance -> split the weak blocks into HUD-adjacent (touching a P box
within 8 px) and game-view, and rerun the test for the HUD-adjacent subset only; only a reliance on HUD-adjacent blocks
leads to a mask change (game-view blocks are treated as game content and reported).
Outputs: features/ft1p{weak,weakctrl}_s8/internal/*.npy, results/weak_block_reliance_p.json
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from v3_common import V3_DIR, RESULTS_DIR, VARIANT, clip_mp4_path, decode_u8_224, extract_feats, read_list, to_model_tensor  # noqa: E402

TAG = "ft1p_s8"; SEED = 2025; HEAD = "UR_DMU_seg16"   # SEED is set from argv[2] in __main__ (2025 default; 2026/2027 in the full-run follow-up)


def hud_adjacent(blk):
    """block touches a mask-P box within 8 px"""
    from scipy.ndimage import binary_dilation
    cov = np.zeros((224, 224), bool)
    for a, b, c, d in json.load(open(os.path.join(V3_DIR, "protocol", "MASK_P_FINAL.json"))):
        cov[a:b, c:d] = True
    dil = binary_dilation(cov, iterations=8)
    return bool(dil[blk[0] * 8:blk[0] * 8 + 8, blk[1] * 8:blk[1] * 8 + 8].any())


def block_sets(subset="all"):
    g = json.load(open(os.path.join(V3_DIR, "results", "mask_scan2_candP_precise.json")))
    S = np.array(g["static_grid"])                       # -1 = fully masked
    weak = [(int(a), int(b)) for a, b in zip(*np.where(S >= 0.60))]
    if subset == "hud":   # pre-set follow-up (see docstring): HUD-adjacent weak blocks only
        weak = [w for w in weak if hud_adjacent(w)]
    pool = {(int(a), int(b)) for a, b in zip(*np.where((S >= 0) & (S < 0.56)))}
    rng = np.random.RandomState(42); ctrl = []
    for a, b in weak:
        rows = sorted({r for r, _ in pool}, key=lambda r: (abs(r - a), r))
        cand = sorted(c for c in pool if c[0] == rows[0])
        c = cand[rng.randint(len(cand))]; ctrl.append(c); pool.discard(c)
    assert len(ctrl) == len(weak) and not set(ctrl) & set(weak)
    return weak, ctrl, S


def rects(blocks):
    return [(a * 8, a * 8 + 8, b * 8, b * 8 + 8) for a, b in blocks]


def apply_rects(v, rr):
    v = v.clone()
    for a, b, c, d in rr:
        v[:, :, a:b, c:d] = 0.0
    return v


def extract(weak, ctrl, sfx=""):
    from rev_step10_debiased_hud_pipeline import load_i3d_pair
    ext, _, _ = load_i3d_pair(os.path.join(V3_DIR, "models", "stage1", "best_i3d_p.pth")); ext.eval()
    names = [os.path.basename(p)[:-4] for c in ("Normal", "Bot") for p in read_list("cs2_feat_8_ft1_hud_masked_v2", c)]
    ods = {m: os.path.join(V3_DIR, "features", f"ft1p{m}{sfx}_s8", "internal") for m in ("weak", "weakctrl")}
    for d in ods.values():
        os.makedirs(d, exist_ok=True)
    u8 = decode_u8_224(clip_mp4_path(names[0])); f0 = extract_feats(ext, to_model_tensor(u8, "p"), stride=8)
    ref = np.load(os.path.join(V3_DIR, "features", TAG, "internal", names[0] + ".npy"))
    assert f0.shape == ref.shape and np.allclose(f0, ref, atol=2e-4), "P parity failed"
    print("P parity OK", flush=True)
    rw, rc = rects(weak), rects(ctrl)
    todo = [n for n in names if not all(os.path.exists(os.path.join(d, n + ".npy")) for d in ods.values())]
    t0 = time.time()
    for i, nm in enumerate(todo):
        v = to_model_tensor(decode_u8_224(clip_mp4_path(nm)), "p")
        for m, rr in (("weak", rw), ("weakctrl", rc)):
            f = extract_feats(ext, apply_rects(v, rr), stride=8); assert np.isfinite(f).all()
            p = os.path.join(ods[m], nm); np.save(p + ".tmp.npy", f); os.replace(p + ".tmp.npy", p + ".npy")
        if (i + 1) % 200 == 0:
            el = time.time() - t0
            print(f"  {i + 1}/{len(todo)} {el / 60:.1f}m ETA {(len(todo) - i - 1) * el / (i + 1) / 60:.1f}m", flush=True)
    print(f"[done] extraction {(time.time() - t0) / 60:.1f}m", flush=True)


def evaluate(sfx="", seed=None):
    seed = SEED if seed is None else seed
    from s5_heads import HEADS
    from s6_metrics import clip_metrics, mid
    from s10_rescore import last_sigmoid, logits_of, rank_score
    from sklearn.metrics import roc_auc_score
    dev = torch.device("cuda"); run = f"{TAG}__pd__{HEAD}__seed{seed}"
    rec = json.load(open(os.path.join(V3_DIR, "models", "heads", "runs", run + ".json")))
    feat = lambda m, nm: np.load(os.path.join(V3_DIR, "features", TAG if m == "clean" else f"ft1p{m}{sfx}_s8", "internal", nm + ".npy"))
    nets = []
    for k in range(len(rec["folds"])):
        n = HEADS[HEAD][1]().to(dev)
        n.load_state_dict(torch.load(os.path.join(V3_DIR, "models", "heads", "ckpt", run, f"fold{k}.pkl"), map_location=dev, weights_only=True))
        n.eval(); n.flag = "Test"; st = []; last_sigmoid(n).register_forward_hook(lambda mod, i, o, st=st: st.append(i[0].detach()))
        nets.append((n, st))
    Y, P, R, N = {}, {}, {}, None
    for m in ("clean", "weak", "weakctrl"):
        y, p, r, names = [], [], [], []
        for k, F in enumerate(rec["folds"]):
            n, st = nets[k]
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
        acc = {m: ((P[m][sel] > 0.5) == y[sel]).mean() for m in P}; roc = {m: roc_auc_score(y[sel], R[m][sel]) for m in P}
        dacc.append((acc["clean"] - acc["weak"]) - (acc["clean"] - acc["weakctrl"]))
        droc.append((roc["clean"] - roc["weak"]) - (roc["clean"] - roc["weakctrl"]))
    pct = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    out = {"run": run, "metrics": {m: {k: mm[m][k] for k in ("acc", "fpr", "rec", "roc_auc")} for m in P},
           "excess_drop_acc": float(np.mean(dacc)), "excess_drop_acc_ci": pct(dacc),
           "excess_drop_roc": float(np.mean(droc)), "excess_drop_roc_ci": pct(droc)}
    acc0 = {m: ((P[m] > 0.5) == y).mean() for m in P}; roc0 = {m: roc_auc_score(y, R[m]) for m in P}   # full-sample point estimates (Gate 2)
    out["excess_drop_acc_point"] = float((acc0["clean"] - acc0["weak"]) - (acc0["clean"] - acc0["weakctrl"]))
    out["excess_drop_roc_point"] = float((roc0["clean"] - roc0["weak"]) - (roc0["clean"] - roc0["weakctrl"]))
    out["note"] = "excess_drop_* = mean of the bootstrap distribution; *_point = full-sample estimate (report this with the CI)"
    out["relies_on_weak_blocks"] = bool(out["excess_drop_acc_ci"][0] > 0 or out["excess_drop_roc_ci"][0] > 0)
    print(" | ".join(f"{m} acc={mm[m]['acc'] * 100:.2f} roc={mm[m]['roc_auc'] * 100:.2f}" for m in P), flush=True)
    print("excess drop acc CI", [round(x * 100, 2) for x in out["excess_drop_acc_ci"]],
          "roc CI", [round(x * 100, 2) for x in out["excess_drop_roc_ci"]], "relies:", out["relies_on_weak_blocks"], flush=True)
    return out


if __name__ == "__main__":
    subset = sys.argv[1] if len(sys.argv) > 1 else "all"; assert subset in ("all", "hud")
    assert VARIANT == "p", "run with MASK_VARIANT=p (outputs go to results_p)"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else SEED; assert seed in (2025, 2026, 2027)
    sfx = "" if subset == "all" else "hud"
    weak, ctrl, S = block_sets(subset)
    print(f"weak blocks {len(weak)}, control blocks {len(ctrl)}; mean static AUC weak "
          f"{np.mean([S[a, b] for a, b in weak]):.3f} ctrl {np.mean([S[a, b] for a, b in ctrl]):.3f}", flush=True)
    extract(weak, ctrl, sfx)   # features do not depend on the head seed; existing files are reused
    res = evaluate(sfx, seed); res.update({"subset": subset, "seed": seed, "weak_blocks": weak, "control_blocks": ctrl})
    json.dump(res, open(os.path.join(RESULTS_DIR, f"weak_block_reliance_p{('_' + subset) if subset != 'all' else ''}{'' if seed == 2025 else f'_seed{seed}'}.json"), "w"), indent=1)
