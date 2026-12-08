"""S12: HUD/UI confounder and visual-robustness audit for v3 (R1 #3, #10), definitions as in rev_step7 (v2).

  extract (GPU, after recording) : ft1 backbone, stride 8 (v3 window rule), all 3,580 internal clips, modes
      hudonly  : keep ONLY the 6 HUD boxes, everything else = constant fill (0 after Kinetics normalisation)
      sbonly   : keep ONLY the top scoreboard box (HUD_BOXES_NORM[1])
      lowres360: 1080p -> 640x360 (INTER_AREA) -> 224, then the normal v3 HUD masking
      jpeg25   : JPEG quality 25 on the full-resolution frame -> 224, then v3 HUD masking
    -> features/ft1{mode}_s8/internal/<clip>.npy
    trim (no extraction): drop the first and last 24 frames (clips with > 64 frames, as rev_step7) by selecting the
      stride-1 windows that start at >= 24 and end <= n-24: s1[24 : n-24-16+1 : 8]  (identical to re-extraction;
      checked on 2 clips during `extract`).
  evaluate (CPU or GPU): test-time perturbation of the TRAINED masked v3 models (ft1_s8 pd UR-DMU, seeds 2025-2027,
      each fold model scores only its own test fold) -> results/confounders_v3.json
  The complementary "information" test (train a head on hudonly / sbonly features) is a normal S5 run:
      s5_heads.run("ft1hudonly_s8", "pd", "UR_DMU_seg16", 2025, ...) (see --train).
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from v3_common import HUD_RECTS_224, KIN_MEAN, KIN_STD, V3_DIR, clip_mp4_path, decode_u8_224, extract_feats, read_list, to_model_tensor, RESULTS_DIR, FT1, STAGE1_CKPT, MASK_MODE, VARIANT, mask_rects  # noqa: E402

MODES = ("hudonly", "sbonly", "lowres360", "jpeg25")


def decode_variant(mp4, mode):
    """uint8 (T,224,224,3) RGB for lowres360 / jpeg25 exactly as rev_step7; base decode for the region modes."""
    if mode in ("hudonly", "sbonly"):
        return decode_u8_224(mp4)
    cap = cv2.VideoCapture(mp4); out = []
    while True:
        ok, frm = cap.read()
        if not ok:
            break
        if mode == "lowres360":
            f = cv2.resize(cv2.resize(frm, (640, 360), interpolation=cv2.INTER_AREA), (224, 224))
        else:
            _, enc = cv2.imencode(".jpg", frm, [int(cv2.IMWRITE_JPEG_QUALITY), 25])
            f = cv2.resize(cv2.imdecode(enc, cv2.IMREAD_COLOR), (224, 224))
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(out).astype(np.uint8) if out else None


def to_tensor_mode(u8, mode, device):
    if mode in ("lowres360", "jpeg25"):
        return to_model_tensor(u8, MASK_MODE)
    v = ((torch.from_numpy(u8).to(device, dtype=torch.float32) / 255.0 - KIN_MEAN) / KIN_STD).permute(3, 0, 1, 2).contiguous()
    keep = torch.zeros_like(v[:1, :1])  # (1,1,H,W) region mask
    hud = HUD_RECTS_224 if VARIANT == "v3" else mask_rects(MASK_MODE)   # index 1 = scoreboard in both
    rects = hud if mode == "hudonly" else [hud[1]]
    for ry1, ry2, rx1, rx2 in rects:
        keep[..., ry1:ry2, rx1:rx2] = 1.0
    return v * keep  # outside the kept boxes = 0 (= constant Kinetics-mean fill)


def trim_feats(s1):
    n = len(s1) + 15  # frames (v3 stride-1 windows = n-15)
    if n <= 64:
        return s1[::8]
    return s1[24: n - 24 - 16 + 1: 8]


def extract(modes):
    from rev_step10_debiased_hud_pipeline import load_i3d_pair
    dev = torch.device("cuda")
    ext, _, _ = load_i3d_pair(STAGE1_CKPT); ext.eval()
    names = [os.path.basename(p)[:-4] for c in ("Normal", "Bot") for p in read_list("cs2_feat_8_ft1_hud_masked_v2", c)]
    # parity checks: decode_variant region modes == base decode; trim rule == re-extraction on 2 clips
    for nm in names[:2]:
        u8 = decode_u8_224(clip_mp4_path(nm)); s1 = np.load(os.path.join(V3_DIR, "features", f"{FT1}_s1", "internal", nm + ".npy"))
        if len(u8) > 64:
            f = extract_feats(ext, to_model_tensor(u8[24:-24], MASK_MODE), stride=8)
            assert np.allclose(f, trim_feats(s1), atol=2e-4), "trim rule != re-extraction"
    print("trim parity OK", flush=True)
    for mode in modes:
        od = os.path.join(V3_DIR, "features", f"{FT1}{mode}_s8", "internal"); os.makedirs(od, exist_ok=True)
        t0 = time.time(); todo = [n for n in names if not os.path.exists(os.path.join(od, n + ".npy"))]
        for i, nm in enumerate(todo):
            u8 = decode_variant(clip_mp4_path(nm), mode)
            f = extract_feats(ext, to_tensor_mode(u8, mode, dev), stride=8)
            assert np.isfinite(f).all()
            ref = np.load(os.path.join(V3_DIR, "features", f"{FT1}_s8", "internal", nm + ".npy"))
            assert f.shape == ref.shape, (nm, f.shape, ref.shape)
            np.save(os.path.join(od, nm + ".tmp.npy"), f); os.replace(os.path.join(od, nm + ".tmp.npy"), os.path.join(od, nm + ".npy"))
            if (i + 1) % 200 == 0:
                print(f"  {mode} {i+1}/{len(todo)} {(time.time()-t0)/60:.1f}m", flush=True)
        json.dump({"set": "internal", "backbone": "ft1", "mask": MASK_MODE, "perturbation": mode, "stride": 8, "ckpt": STAGE1_CKPT},
                  open(os.path.join(od, "_extract_summary.json"), "w"), indent=1)
        print(f"[done] {mode} {(time.time()-t0)/60:.1f}m", flush=True)


def evaluate(device_name):
    from s5_heads import build_splits, ensure_feature_set, HEADS
    from s6_metrics import clip_metrics, cluster_boot, mid
    from s10_rescore import last_sigmoid, logits_of, rank_score
    from sklearn.metrics import roc_auc_score
    import s10_rescore
    s10_rescore.device = torch.device(device_name)
    dev = torch.device(device_name)
    if device_name == "cpu":
        torch.set_num_threads(2)  # keep CPU load low (recording may be running)
    tol = 2e-6 if device_name == "cuda" else 1e-4  # S5 scores were computed on GPU
    list_name = ensure_feature_set(f"{FT1}_s8")
    runs = {s: json.load(open(os.path.join(V3_DIR, "models", "heads", "runs", f"{FT1}_s8__pd__UR_DMU_seg16__seed{s}.json"))) for s in (2025, 2026, 2027)}
    feat = lambda mode, nm: (trim_feats(np.load(os.path.join(V3_DIR, "features", f"{FT1}_s1", "internal", nm + ".npy"))) if mode == "trim"
                             else np.load(os.path.join(V3_DIR, "features", f"{FT1}_s8" if mode == "clean" else f"{FT1}{mode}_s8", "internal", nm + ".npy")))
    avail = ["clean", "trim"] + [m for m in MODES if os.path.isdir(os.path.join(V3_DIR, "features", f"{FT1}{m}_s8", "internal"))
                                 and len(os.listdir(os.path.join(V3_DIR, "features", f"{FT1}{m}_s8", "internal"))) >= 3580]
    from v3_common import check_feature_dir
    check_feature_dir(os.path.join(V3_DIR, "features", f"{FT1}_s1", "internal"))
    for m in avail[2:]:
        check_feature_dir(os.path.join(V3_DIR, "features", f"{FT1}{m}_s8", "internal"))
    out = {"modes": avail, "model": f"{FT1}_s8 pd UR-DMU (trained on HUD-masked clean input); each fold model scores its own test fold", "seeds": {}}
    for s, rec in runs.items():
        out["seeds"][s] = {}
        nets = []
        for k in range(5):
            n = HEADS["UR_DMU_seg16"][1]().to(dev)
            n.load_state_dict(torch.load(os.path.join(V3_DIR, "models", "heads", "ckpt", f"{FT1}_s8__pd__UR_DMU_seg16__seed{s}", f"fold{k}.pkl"), map_location=dev, weights_only=True))
            n.eval(); n.flag = "Test"; store = []; last_sigmoid(n).register_forward_hook(lambda m, i, o, st=store: st.append(i[0].detach()))
            nets.append((n, store))
        for mode in avail:
            y, p, r, names = [], [], [], []
            for k, F in enumerate(rec["folds"]):
                n, store = nets[k]
                for nm, yy in zip(F["test_names"], F["test_labels"]):
                    z, p32 = logits_of(n, store, feat(mode, nm).astype(np.float32))
                    rk = rank_score(z, "max"); y.append(yy); r.append(rk); p.append(float(-np.expm1(-rk))); names.append(nm)
            y = np.array(y); p = np.array(p); r = np.array(r)
            m = clip_metrics(y, p, rank=r)
            out["seeds"][s][mode] = {"acc": m["acc"], "fpr": m["fpr"], "rec": m["rec"], "roc_auc": m["roc_auc"],
                                     "roc_ci": cluster_boot(y, r, names, lambda a, b: roc_auc_score(a, b), B=1000)}
            if mode == "clean":  # vs S5 (GPU) scores: GPU convs use TF32 by default, so CPU differs slightly
                ref = np.concatenate([F["test_scores"] for F in rec["folds"]])
                flips = int(((p > 0.5) != (ref > 0.5)).sum())
                out["seeds"][s]["clean_vs_s5"] = {"max_abs_diff": float(np.abs(p - ref).max()), "decision_flips": flips, "n": int(len(p))}
                print(f"seed{s} clean vs S5(GPU): max|diff|={np.abs(p - ref).max():.2e} flips={flips}/{len(p)}", flush=True)
                if device_name == "cuda":
                    assert np.allclose(p.astype(np.float32), ref.astype(np.float32), atol=tol)
                assert flips <= 0.005 * len(p), "CPU/GPU decision mismatch too large"
            print(f"seed{s} {mode:9s} acc={m['acc']*100:.2f} fpr={m['fpr']*100:.2f} roc={m['roc_auc']*100:.2f}", flush=True)
    json.dump(out, open(os.path.join(RESULTS_DIR, f"confounders_{VARIANT}.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "evaluate", "train"])
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    if a.cmd == "extract":
        extract(a.modes.split(","))
    elif a.cmd == "evaluate":
        evaluate(a.device)
    else:
        import s5_heads
        for m in ("hudonly", "sbonly"):
            s5_heads.run(f"{FT1}{m}_s8", "pd", "UR_DMU_seg16", 2025, os.path.join(V3_DIR, "models", "heads"))
