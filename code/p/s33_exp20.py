"""S33: Exp 20 highlight control (protocol/HIGHLIGHT_CONTROL_PROTOCOL.md incl. its amendments), variant p.

Input : features/ft1p_s8/hl/<id>.npy (s2_extract --set hl --mask p), protocol/hl_recording_metadata.csv,
        trained ft1p_s8 pd heads seed 2025 (5 fold models), results_p/unit_eval_p.json (Exp 19 chunks, s19).
Scores per clip and head (float64 from pre-sigmoid logits, as s10/s29):
  eval pooling  : MIL heads -> max over all windows, Direct MLP -> mean (pre-registered primary)
  train pooling : 16 averaged segments, MIL top-2 mean / MLP mean (as s19 chunks; used for the like-for-like rule)
  5-fold ensemble = mean of the fold models' probabilities (primary); mean of single-fold metrics (secondary).
Primary   : clip ROC-AUC, S clips vs control (C1-C3) clips; 95% CI by clip bootstrap WITHIN each player-match
            (each of the 8 player-matches keeps its own clips; B = 5000) = uncertainty conditional on these 8 players.
Secondary : per-role ROC; player-match mean score and the sanctioned player's rank per match; control clip FPR@0.50 vs
            the internal test Normal clip FPR@0.50 of the same model; all heads; sensitivity without "death" clips.
Like-for-like rule (amendment 2026-11-28, before results): Exp 20 clip ROC (train pooling) vs Exp 19 chunk ROC
  (26-window chunks of the h264 re-encoded rounds, train pooling, s19), both with within-unit bootstraps;
  (a) supported if the Exp 20 point estimate is above the Exp 19 chunk-ROC CI upper bound, otherwise not.
Output: results_p/exp20_p.json
"""
import csv
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from v3_common import V3_DIR, VARIANT, RESULTS_DIR, FT1, check_feature_dir  # noqa: E402
import s7_external as s7  # noqa: E402
from s10_rescore import rank_score, seg16  # noqa: E402
from s19_unit_eval import Scorer  # noqa: E402

device = torch.device("cuda")
META = os.path.join(V3_DIR, "protocol", "hl_recording_metadata.csv")
HEADS5 = ["UR_DMU_seg16", "MGFN_seg16", "TransMIL_seg16", "RTFM_seg16", "DirectMLP_mean"]
TAG = f"{FT1}_s8"
B = 5000


def clip_scores(sc, feat, pool):
    z = sc.logits(feat)
    ev = float(-np.expm1(-rank_score(z, "max" if pool == "max" else "mean")))
    zt = sc.logits(seg16(feat))
    tr = float(-np.expm1(-rank_score(zt, "top2" if pool == "max" else "mean")))
    return ev, tr


def boot_within(groups, y, s, rng, n=B):
    """ROC CI resampling items within each group (group = player-match or round)."""
    idx = {}
    for i, g in enumerate(groups):
        idx.setdefault(g, []).append(i)
    bs = []
    for _ in range(n):
        sel = np.concatenate([rng.choice(v, len(v)) for v in idx.values()])
        if len(set(y[sel])) == 2:
            bs.append(roc_auc_score(y[sel], s[sel]))
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def exp19_chunks(head, rng):
    U = json.load(open(os.path.join(RESULTS_DIR, "unit_eval_p.json"), encoding="utf-8"))["heads"][head]["rows"]
    ys, ss, gs = [], [], []
    ctrl = {c["id"]: c for c in json.load(open(os.path.join(V3_DIR, "protocol", "ctrl_metadata_clean.json"), encoding="utf-8"))}
    cheat = {c["id"]: c for c in json.load(open(os.path.join(s7.CONT_RES, "cheat_metadata_all24.json"), encoding="utf-8"))}
    for r in U:
        if r["group"] not in ("cheat", "ctrl"):
            continue
        m = (cheat if r["group"] == "cheat" else ctrl)[r["id"]]
        for c in r["clips"]:
            ys.append(int(r["group"] == "cheat")); ss.append(c); gs.append((m["match"], int(m["round"])))
    y, s = np.array(ys), np.array(ss)
    return {"n_chunks": int(len(y)), "n_cheat_chunks": int(y.sum()), "chunk_roc": float(roc_auc_score(y, s)),
            "chunk_roc_ci95_round_cluster": boot_within(gs, y, s, rng)}


def main():
    assert VARIANT == "p", "run with MASK_VARIANT=p"
    fd = os.path.join(V3_DIR, "features", TAG, "hl"); check_feature_dir(fd)
    meta = list(csv.DictReader(open(META, encoding="utf-8")))
    clips = [m for m in meta if os.path.exists(os.path.join(fd, m["id"] + ".npy"))]
    assert len(clips) == len(meta) == 124, (len(clips), len(meta))
    feats = {m["id"]: np.load(os.path.join(fd, m["id"] + ".npy")).astype(np.float32) for m in clips}
    y = np.array([int(m["role"] == "S") for m in clips]); pm = [f"{m['match']}_{m['role']}" for m in clips]
    death = np.array(["death" in m["notes"].lower() for m in clips])
    res = {"variant": VARIANT, "n_clips": len(clips), "n_S": int(y.sum()), "n_ctrl": int((1 - y).sum()), "B": B, "heads": {}}
    for h in [h for h in HEADS5 + ["Sultani_MIL", "RTFM_official", "MGFN_official"]
              if os.path.isdir(os.path.join(V3_DIR, "models", "heads", "ckpt", f"{TAG}__pd__{h}__seed2025"))]:
        rng = np.random.RandomState(42); pool = s7.HEADS[h][3]
        nets = []
        for k in range(5):
            n = s7.HEADS[h][1]().to(device)
            n.load_state_dict(torch.load(os.path.join(V3_DIR, "models", "heads", "ckpt", f"{TAG}__pd__{h}__seed2025", f"fold{k}.pkl"),
                                         map_location=device, weights_only=True)); n.eval(); n.flag = "Test"; nets.append(Scorer(n))
        S = np.array([[clip_scores(sc, feats[m["id"]], pool) for m in clips] for sc in nets])   # (5, n, 2)
        out = {"pool": pool}
        for j, name in ((0, "eval_pool"), (1, "train_pool")):
            ens = S[:, :, j].mean(0)
            o = {"clip_roc": float(roc_auc_score(y, ens)), "clip_roc_ci95_within_player_match": boot_within(pm, y, ens, rng),
                 "single_fold_mean_clip_roc": float(np.mean([roc_auc_score(y, S[k, :, j]) for k in range(5)])),
                 "ctrl_clip_fpr_at_0.5": float((ens[y == 0] > 0.5).mean()), "S_clip_recall_at_0.5": float((ens[y == 1] > 0.5).mean()),
                 "by_role_roc": {r: float(roc_auc_score(np.r_[np.ones((y == 1).sum()), np.zeros(sum(1 for m in clips if m["role"] == r))],
                                                        np.r_[ens[y == 1], ens[[m["role"] == r for m in clips]]])) for r in ("C1", "C2", "C3")},
                 "no_death_clips_roc": float(roc_auc_score(y[~death], ens[~death])), "n_no_death": int((~death).sum())}
            pmean = {}
            for g in sorted(set(pm)):
                pmean[g] = float(ens[[x == g for x in pm]].mean())
            o["player_match_mean"] = pmean
            o["sanctioned_rank_per_match"] = {mm: 1 + sorted([v for k2, v in pmean.items() if k2.startswith(mm + "_")], reverse=True).index(pmean[f"{mm}_S"])
                                              for mm in ("M1", "M2")}
            out[name] = o
        out["exp19_chunks_train_pool"] = exp19_chunks(h, rng)
        e19 = out["exp19_chunks_train_pool"]
        out["like_for_like_rule"] = {"exp20_clip_roc_train_pool": out["train_pool"]["clip_roc"], "exp19_chunk_roc_ci95_upper": e19["chunk_roc_ci95_round_cluster"][1],
                                     "supports_a": bool(out["train_pool"]["clip_roc"] > e19["chunk_roc_ci95_round_cluster"][1])}
        res["heads"][h] = out
        print(f"{h}: Exp20 clip ROC eval {out['eval_pool']['clip_roc']*100:.2f} {[round(x*100, 2) for x in out['eval_pool']['clip_roc_ci95_within_player_match']]}"
              f" | train {out['train_pool']['clip_roc']*100:.2f} | Exp19 chunk {e19['chunk_roc']*100:.2f} {[round(x*100, 2) for x in e19['chunk_roc_ci95_round_cluster']]}"
              f" | ranks {out['eval_pool']['sanctioned_rank_per_match']}", flush=True)
    json.dump(res, open(os.path.join(RESULTS_DIR, "exp20_p.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
