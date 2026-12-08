"""S35: does the evaluation-round encoding change the P model's scores? (2026-11-28, run after the full run)

Same rounds (cheat 24, pro 15, ctrl 72), same model, two encodings of the same frames:
  h264 : eval_h264/ (s32, re-derived from raw, h264 Main ~10 Mbps = internal clip spec) -> features ft1p_s1/{external,ctrl}[::8]
  mp4v : the previous cleaned files (OpenCV mp4v ~22 Mbps) -> extracted here with the P Stage-1 backbone and mask, stride 8
         -> features/ft1p_mp4v_s8/{external,ctrl}
Scoring = s19 training-unit chunks (26 windows, seg16 + top-2 / mean), 5-fold ensemble of ft1p_s8 pd heads, seed 2025.
Reported per head: chunk-score correlation and mean |diff| between encodings, alarm rate at 0.50 per group, round ROC
(cheat vs ctrl, cheat vs pro, round = mean chunk score) for each encoding. Descriptive (no decision rule): it separates
the encoding's share of the higher P control alarm rate from the model's own calibration.
Output: results_p/codec_compare_p.json
"""
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from v3_common import V3_DIR, VARIANT, RESULTS_DIR, FT1, STAGE1_CKPT, MASK_MODE, check_feature_dir, decode_u8_224, extract_feats, to_model_tensor  # noqa: E402
import s7_external as s7  # noqa: E402
from s19_unit_eval import Scorer, chunk_scores  # noqa: E402
from s32_reencode_eval_rounds import jobs  # noqa: E402

device = torch.device("cuda")
OUT = os.path.join(V3_DIR, "features", f"{FT1}_mp4v_s8")


def extract_mp4v():
    from rev_step10_debiased_hud_pipeline import load_i3d_pair
    J = jobs(); ext = None
    for sub, rid, _, n_keep, old in J:
        d = os.path.join(OUT, "ctrl" if sub == "ctrl" else "external"); os.makedirs(d, exist_ok=True)
        p = os.path.join(d, rid + ".npy")
        if os.path.exists(p):
            continue
        if ext is None:
            ext, _, _ = load_i3d_pair(STAGE1_CKPT); ext.eval()
        u8 = decode_u8_224(old); assert u8 is not None and len(u8) == n_keep, (rid, None if u8 is None else len(u8), n_keep)
        f = extract_feats(ext, to_model_tensor(u8, MASK_MODE), stride=8); assert np.isfinite(f).all()
        np.save(p + ".tmp.npy", f); os.replace(p + ".tmp.npy", p)
    for sub in ("external", "ctrl"):
        json.dump({"set": sub, "source": "mp4v cleaned rounds", "backbone": "ft1", "mask": MASK_MODE, "stride": 8, "ckpt": STAGE1_CKPT},
                  open(os.path.join(OUT, sub, "_extract_summary.json"), "w"), indent=1)


def main():
    assert VARIANT == "p"
    extract_mp4v()
    for sub in ("external", "ctrl"):
        check_feature_dir(os.path.join(OUT, sub)); check_feature_dir(os.path.join(V3_DIR, "features", f"{FT1}_s1", sub))
    J = jobs()
    grp = {rid: ("pro" if sub == "pro_hltv" else sub) for sub, rid, *_ in J}
    feat = {"h264": lambda rid: np.load(os.path.join(V3_DIR, "features", f"{FT1}_s1", "ctrl" if grp[rid] == "ctrl" else "external", rid + ".npy"))[::8],
            "mp4v": lambda rid: np.load(os.path.join(OUT, "ctrl" if grp[rid] == "ctrl" else "external", rid + ".npy"))}
    res = {"n_rounds": len(J), "heads": {}}
    for h in ["UR_DMU_seg16", "MGFN_seg16", "TransMIL_seg16", "RTFM_seg16", "DirectMLP_mean"]:
        ck = os.path.join(V3_DIR, "models", "heads", "ckpt", f"{FT1}_s8__pd__{h}__seed2025")
        nets = []
        for k in range(5):
            n = s7.HEADS[h][1]().to(device)
            n.load_state_dict(torch.load(os.path.join(ck, f"fold{k}.pkl"), map_location=device, weights_only=True)); n.eval(); n.flag = "Test"
            nets.append(Scorer(n))
        pool = s7.HEADS[h][3]; S = {}
        for enc in ("h264", "mp4v"):
            S[enc] = {}
            for rid in grp:
                f = feat[enc](rid)
                S[enc][rid] = np.mean([chunk_scores(sc, f, pool) for sc in nets], axis=0)
        ids = sorted(grp)
        for rid in ids:
            assert len(S["h264"][rid]) == len(S["mp4v"][rid]), (rid, len(S["h264"][rid]), len(S["mp4v"][rid]))
        a = np.concatenate([S["h264"][r] for r in ids]); b = np.concatenate([S["mp4v"][r] for r in ids])
        o = {"chunk_pearson": float(np.corrcoef(a, b)[0, 1]), "chunk_mean_abs_diff": float(np.mean(np.abs(a - b))),
             "chunk_decision_agreement_at_0.5": float(np.mean((a > 0.5) == (b > 0.5))), "by_encoding": {}}
        for enc in ("h264", "mp4v"):
            e = {}
            for g in ("cheat", "pro", "ctrl"):
                c = np.concatenate([S[enc][r] for r in ids if grp[r] == g])
                e[f"{g}_chunk_alarm_at_0.5"] = float((c > 0.5).mean()); e[f"{g}_mean_chunk_score"] = float(c.mean())
            rs = {r: float(S[enc][r].mean()) for r in ids}
            for neg in ("ctrl", "pro"):
                yy = [1] * sum(grp[r] == "cheat" for r in ids) + [0] * sum(grp[r] == neg for r in ids)
                ss = [rs[r] for r in ids if grp[r] == "cheat"] + [rs[r] for r in ids if grp[r] == neg]
                e[f"round_roc_cheat_vs_{neg}"] = float(roc_auc_score(yy, ss))
            o["by_encoding"][enc] = e
        res["heads"][h] = o
        eh, em = o["by_encoding"]["h264"], o["by_encoding"]["mp4v"]
        print(f"{h}: r={o['chunk_pearson']:.3f} |d|={o['chunk_mean_abs_diff']:.3f} agree={o['chunk_decision_agreement_at_0.5']*100:.1f}% | "
              f"ctrl alarm h264 {eh['ctrl_chunk_alarm_at_0.5']*100:.1f} mp4v {em['ctrl_chunk_alarm_at_0.5']*100:.1f} | "
              f"ROC vs ctrl h264 {eh['round_roc_cheat_vs_ctrl']*100:.2f} mp4v {em['round_roc_cheat_vs_ctrl']*100:.2f}", flush=True)
    json.dump(res, open(os.path.join(RESULTS_DIR, "codec_compare_p.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
