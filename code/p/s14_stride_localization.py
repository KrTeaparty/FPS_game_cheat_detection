"""S14: direct temporal-localization measurement per stride (R6 #4) with the v3 UR-DMU models.

For each stride k in {1,2,4,8,16}: 5-fold ensemble of ft1_s{k} pd UR-DMU seed2025 checkpoints (the stride runs of S5)
scores every window of the whole round (features = v3 stride-1 external features [::k]); window i covers frames
[i*k, i*k+16) and frame scores are the overlap average (k=8 reproduces rev_step16.expand_stride8_overlap exactly).
GT: annotator_1 / annotator_2 / intersection / union (continuous_eval_data/annotations), 12 annotated cheat rounds,
plus the 15 pro rounds as all-negative frames. Metrics = rev_step18.eval_gt_set (raw scores, threshold 0.50, no
smoothing) incl. trivial all-positive baseline and within-round ROC (Gate 2).
Parity: the same code path run on the v2 UR-DMU checkpoints + v2 stride-8 features must reproduce rev_step18 A1
within-round ROC 42.93 (7/12 < 50%).
CPU only (heads are small; no GPU use while recording).
Output: results/stride_localization_v3.json
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from v3_common import BASE_DIR, V3_DIR, RESULTS_DIR, FT1, VARIANT, check_feature_dir  # noqa: E402
from model import WSAD  # noqa: E402
from rev_step8_continuous_annotation_helper import intervals_to_mask  # noqa: E402
from rev_step18_interrater_kappa_and_eval import eval_gt_set, load_clean_annotations  # noqa: E402
from rev_step16_multihead_and_ppv_eval import expand_stride8_overlap  # noqa: E402

dev = torch.device("cpu")
CONT = os.path.join(BASE_DIR, "continuous_eval_data")
ANN = os.path.join(CONT, "annotations")
RES = os.path.join(CONT, "results")


def expand_overlap(seq, nf, stride, win=16):
    sf = np.zeros(nf, dtype=np.float64); cnt = np.zeros(nf, dtype=np.float64)
    for i, s in enumerate(seq):
        f0, f1 = i * stride, min(nf, i * stride + win)
        if f0 >= nf:
            break
        sf[f0:f1] += s; cnt[f0:f1] += 1
    return (sf / np.maximum(1, cnt)).astype(np.float32)


def load_wsad(paths):
    nets = []
    for p in paths:
        n = WSAD(1024, "Test", 60, 60, 16)
        n.load_state_dict(torch.load(p, map_location=dev, weights_only=True)); n.eval(); n.flag = "Test"
        nets.append(n)
    return nets


@torch.inference_mode()
def seq_scores(nets, feat):
    x = torch.from_numpy(feat.astype(np.float32)).unsqueeze(0)
    return np.mean([n(x)["frame"].reshape(-1).numpy() for n in nets], axis=0)


def gt_sets():
    a1, _, _ = load_clean_annotations(os.path.join(ANN, "annotator_1.csv"))
    a2, _, _ = load_clean_annotations(os.path.join(ANN, "annotator_2.csv"))
    assert set(a1) == set(a2) and len(a1) == 12
    return sorted(a1), a1, a2


def evaluate(score_fn, stride, vids, a1, a2, cheat_meta, pro_meta):
    c_scores, masks = [], {"A1": [], "A2": [], "Intersection": [], "Union": []}
    for v in vids:
        nf = int(cheat_meta[v]["frames_30fps"])
        c_scores.append(expand_overlap(score_fn(v, "cheat"), nf, stride))
        m1 = intervals_to_mask(a1[v], nf, 30); m2 = intervals_to_mask(a2[v], nf, 30)
        masks["A1"].append(m1); masks["A2"].append(m2); masks["Intersection"].append(m1 & m2); masks["Union"].append(m1 | m2)
    p_scores = [expand_overlap(score_fn(p["id"], "pro"), int(p["frames_30fps"]), stride) for p in pro_meta]
    return {g: eval_gt_set(m, c_scores, p_scores, thr=0.50) for g, m in masks.items()}


def main():
    cheat_meta = {r["id"]: r for r in json.load(open(os.path.join(RES, "cheat_metadata_all24.json"), encoding="utf-8"))}
    pro_meta = json.load(open(os.path.join(RES, "pro_metadata.json"), encoding="utf-8"))
    vids, a1, a2 = gt_sets()
    out = {"note": "raw window scores, threshold 0.50, no smoothing; 5-fold ensemble; pro 15R = all-negative frames", "strides": {}}

    # parity on v2 (UR-DMU v2 debiased checkpoints, v2 stride-8 features)
    dd = os.path.join(BASE_DIR, "revision_results", "debiased_models")
    v2 = load_wsad([os.path.join(dd, f"v2_ur_dmu_s16_fold{k}.pkl") for k in range(5)])
    sub = {"pro": "pro_feats_v2", "cheat": "cheat_feats_v2"}
    f2 = lambda rid, g: seq_scores(v2, np.load(os.path.join(RES, sub[g], rid + ".npy")))
    # expansion parity with the original stride-8 helper
    t = f2(vids[0], "cheat"); nf = int(cheat_meta[vids[0]]["frames_30fps"])
    assert np.allclose(expand_overlap(t, nf, 8), expand_stride8_overlap(t, nf), atol=1e-6)
    par = evaluate(f2, 8, vids, a1, a2, cheat_meta, pro_meta)
    print("v2 parity A1 within-round ROC:", par["A1"]["within_round_roc_mean"], par["A1"]["within_round_lt50_count"])
    assert abs(par["A1"]["within_round_roc_mean"] - 42.93) < 0.02 and par["A1"]["within_round_lt50_count"] == 7, par["A1"]
    out["v2_parity_stride8"] = par

    check_feature_dir(os.path.join(V3_DIR, "features", f"{FT1}_s1", "external"))   # p: mask/ckpt of the stride-1 features
    for k in (1, 2, 4, 8, 16):
        ck = os.path.join(V3_DIR, "models", "heads", "ckpt", f"{FT1}_s{k}__pd__UR_DMU_seg16__seed2025")
        nets = load_wsad([os.path.join(ck, f"fold{i}.pkl") for i in range(5)])
        cache = {}

        def f3(rid, g, nets=nets, k=k):
            if rid not in cache:
                feat = np.load(os.path.join(V3_DIR, "features", f"{FT1}_s1", "external", rid + ".npy"))[::k]
                cache[rid] = seq_scores(nets, feat)
            return cache[rid]
        out["strides"][str(k)] = evaluate(f3, k, vids, a1, a2, cheat_meta, pro_meta)
        r = out["strides"][str(k)]["A1"]
        print(f"stride {k:2d}: A1 roc_c12={r['pooled_roc_c12']} pr={r['pooled_pr_c12']} tIoU12={r['tiou_12r_only']} "
              f"withinROC={r['within_round_roc_mean']} ({r['within_round_lt50_count']}/{r['within_round_roc_n']}<50) trivial tIoU={r['all_pos_baseline_tiou']}", flush=True)
    fn = os.path.join(RESULTS_DIR, f"stride_localization_{VARIANT}.json")
    json.dump(out, open(fn, "w", encoding="utf-8"), indent=1)
    print("saved", fn)


if __name__ == "__main__":
    main()
