"""S2/S3/S4: v3 feature extraction (resume-safe, atomic writes).

  --set internal  : 3,580 CV clips (lists cs2_feat_8_ft1_hud_masked_v2_{Normal,Bot}), raw mp4 from original repo
  --set external  : 15 pro + 24 cheat cleaned rounds (continuous_eval_data/raw_rounds/{pro_hltv,cheat})
  --set ctrl      : same-match control rounds (later; continuous_eval_data/raw_rounds/ctrl)
  --set norm      : normal matchmaking matches N1/N2 (eval_h264/norm, added 2026-12-01)
  --backbone ft1  : v3 Stage-1 checkpoint (models/stage1/best_i3d_v3.pth)
  --backbone ft0  : frozen Kinetics-400 I3D (no fine-tuning), same fc projection
  --mask v3|v4    : v4 = protocol/MASK_V4_FINAL.json and best_i3d_v4.pth (ft1), output features/{bb}v4_s{stride}/
  --stride        : window stride (v3 rule: starts = range(0, n-15, stride), no extra tail window)
Output: features/{backbone}_s{stride}/{set}/<name>.npy  (float32, (n_win, 1024))
"""
import argparse
import glob
import json
import os
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from v3_common import BASE_DIR, V3_DIR, VARIANT, clip_mp4_path, decode_u8_224, extract_feats, read_list, to_model_tensor  # noqa: E402
from rev_step10_debiased_hud_pipeline import load_i3d_pair  # noqa: E402

CONT_RAW = os.path.join(BASE_DIR, "continuous_eval_data", "raw_rounds")


def build_jobs(which):
    jobs = []
    if which == "internal":
        for cls in ("Normal", "Bot"):
            for p in read_list("cs2_feat_8_ft1_hud_masked_v2", cls):
                nm = os.path.basename(p).replace(".npy", "")
                jobs.append((nm, clip_mp4_path(nm)))
    elif which == "external":
        for sub in ("pro_hltv", "cheat"):   # variant p: h264 re-derived from raw (s32), else the v3 cleaned files
            src = os.path.join(V3_DIR, "eval_h264", sub) if VARIANT == "p" else os.path.join(CONT_RAW, sub)
            for p in sorted(glob.glob(os.path.join(src, "*.mp4"))):
                jobs.append((os.path.basename(p)[:-4], p))
    elif which == "ctrl":
        src = os.path.join(V3_DIR, "eval_h264", "ctrl") if VARIANT == "p" else os.path.join(V3_DIR, "ctrl_clean")
        for p in sorted(glob.glob(os.path.join(src, "*.mp4"))):
            jobs.append((os.path.basename(p)[:-4], p))
    elif which == "norm":   # 2026-12-01 normal matchmaking matches N1/N2 (h264, cut by the recording protocol)
        for p in sorted(glob.glob(os.path.join(V3_DIR, "eval_h264", "norm", "*.mp4"))):
            jobs.append((os.path.basename(p)[:-4], p))
    elif which == "hl":   # Exp 20 highlight clips (h264, cut by the recording protocol)
        for p in sorted(glob.glob(os.path.join(CONT_RAW, "hl", "*.mp4"))):
            jobs.append((os.path.basename(p)[:-4], p))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["internal", "external", "ctrl", "hl", "norm"])
    ap.add_argument("--backbone", required=True, choices=["ft1", "ft0", "v2"])  # v2 = old v2 Stage-1 + v2 preprocessing (ctrl only)
    ap.add_argument("--stride", type=int, required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--mask", choices=["v3", "v4", "p"], default="v3")  # v4: MASK_V4_FINAL + best_i3d_v4.pth, dirs {bb}v4_s{k}
    a = ap.parse_args()
    if VARIANT == "p":
        assert a.mask == "p", "MASK_VARIANT=p requires --mask p"

    if a.backbone == "v2":
        assert a.set == "ctrl" and a.stride == 8, "v2 backbone only for ctrl @ stride 8 (to evaluate v2 heads on new controls)"
        out_dir = os.path.join(V3_DIR, "features", "v2_ctrl")
    else:
        assert a.mask == "v3" or a.backbone in ("ft1", "ft0")
        tag = a.backbone + ("" if a.mask == "v3" else a.mask)
        out_dir = os.path.join(V3_DIR, "features", f"{tag}_s{a.stride}", a.set)
    os.makedirs(out_dir, exist_ok=True)
    jobs = build_jobs(a.set)
    missing_src = [j for j in jobs if not os.path.exists(j[1])]
    assert not missing_src, f"missing sources: {missing_src[:5]}"
    todo = [j for j in jobs if not os.path.exists(os.path.join(out_dir, j[0] + ".npy"))]
    print(f"[{a.set}/{a.backbone}/s{a.stride}] total={len(jobs)} todo={len(todo)}", flush=True)
    if not todo:
        return

    ckpt = {"ft1": os.path.join(V3_DIR, "models", "stage1", f"best_i3d_{a.mask}.pth"), "ft0": None,
            "v2": os.path.join(BASE_DIR, "revision_results", "debiased_models_v2", "best_i3d_hud_masked_v2.pth")}[a.backbone]
    if ckpt:
        assert os.path.exists(ckpt), ckpt
    ext, _, _ = load_i3d_pair(ckpt)
    ext.eval()
    torch.backends.cudnn.benchmark = True

    q = queue.Queue(maxsize=6)

    def dec(job):
        nm, p = job
        return nm, decode_u8_224(p)

    def producer():
        try:
            with ThreadPoolExecutor(max_workers=a.workers) as pool:
                for i in range(0, len(todo), 12):
                    for item in pool.map(dec, todo[i:i + 12]):
                        q.put(item)
        finally:
            q.put(None)

    threading.Thread(target=producer, daemon=True).start()
    t0, done, n_win, bad = time.time(), 0, 0, []
    while True:
        item = q.get()
        if item is None:
            break
        nm, u8 = item
        if u8 is None:
            bad.append(nm); continue
        is_v2 = a.backbone == "v2"
        v = to_model_tensor(u8, "v2" if is_v2 else a.mask)
        f = extract_feats(ext, v, stride=a.stride, v2_tail_rule=is_v2, batch_size=16, amp=False)
        if not np.isfinite(f).all():
            bad.append(nm); continue
        dst = os.path.join(out_dir, nm + ".npy")
        np.save(dst + ".tmp.npy", f)
        os.replace(dst + ".tmp.npy", dst)
        done += 1; n_win += len(f)
        del v
        if done % 100 == 0 or done == len(todo):
            el = time.time() - t0
            print(f"  {done}/{len(todo)}  {el/60:.1f}m  {n_win/el:.1f} win/s  ETA {(len(todo)-done)*el/done/60:.1f}m  vram_peak={torch.cuda.max_memory_allocated()/1024**3:.2f}GB", flush=True)
    summ = {"set": a.set, "backbone": a.backbone, "mask": a.mask, "stride": a.stride, "n_jobs": len(jobs), "written_now": done,
            "bad": bad, "minutes": round((time.time() - t0) / 60, 1), "ckpt": ckpt}
    json.dump(summ, open(os.path.join(out_dir, "_extract_summary.json"), "w"), indent=2)
    print("DONE", summ, flush=True)


if __name__ == "__main__":
    main()
