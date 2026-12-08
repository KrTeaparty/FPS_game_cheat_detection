"""S13: END-TO-END inference cost per 10-s clip (R1 #8, R6 #6), v3 pipeline.

Stages timed separately (wall clock, torch.cuda.synchronize on GPU):
  decode   : cv2 read of 300 frames (10 s @ 30 fps, 1920x1080 H.264, from the external cheat rounds)
  resize   : 1080p -> 224x224 + BGR->RGB (cv2, as in the pipeline)
  prep     : uint8 -> float tensor, Kinetics normalisation, 6-HUD masking (on the device)
  i3d      : I3D-R50 + pool + fixed fc over all 16-frame windows at the given stride (batch 16, fp32)
  head     : UR-DMU (and Direct MLP) forward on the window sequence
Strides 1, 2, 4, 8, 16 on GPU (N_GPU segments each); on CPU only strides 8 and 16 (N_CPU segments) — other CPU
strides are NOT measured (reported as null, not extrapolated).
Hardware/software is recorded. Output: results/timing_v3.json
Run ONLY when no other GPU job (incl. recording) is active.
"""
import json
import os
import platform
import subprocess
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from v3_common import BASE_DIR, V3_DIR, extract_feats, to_model_tensor, RESULTS_DIR, FT1, STAGE1_CKPT, MASK_MODE, VARIANT  # noqa: E402
from s5_heads import HEADS  # noqa: E402
from rev_step10_debiased_hud_pipeline import load_i3d_pair  # noqa: E402

N_GPU, N_CPU = 10, 2
SEG = 300


def segments():
    meta = json.load(open(os.path.join(BASE_DIR, "continuous_eval_data", "results", "cheat_metadata_all24.json"), encoding="utf-8"))
    out = []
    for r in meta:
        if r["frames_30fps"] >= SEG + 30:
            src = (os.path.join(V3_DIR, "eval_h264", "cheat", r["id"] + ".mp4") if VARIANT == "p"   # same input as the p evaluation
                   else os.path.join(BASE_DIR, "continuous_eval_data", "raw_rounds", "cheat", r["clean_file"]))
            assert os.path.exists(src), src
            out.append((src, 15))
    return out


def decode(path, start, n):
    cap = cv2.VideoCapture(path); cap.set(cv2.CAP_PROP_POS_FRAMES, start); fr = []
    while len(fr) < n:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f)
    cap.release()
    return fr


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def run(dev, strides, nseg):
    torch.backends.cudnn.benchmark = False
    ext, _, _ = load_i3d_pair(STAGE1_CKPT)
    ext = ext.to(dev).eval()
    import v3_common
    v3_common.device = dev
    heads = {}
    for h in ("UR_DMU_seg16", "DirectMLP_mean"):
        n = HEADS[h][1]().to(dev)
        n.load_state_dict(torch.load(os.path.join(V3_DIR, "models", "heads", "ckpt", f"{FT1}_s8__pd__{h}__seed2025", "fold0.pkl"), map_location=dev, weights_only=True))
        n.eval(); n.flag = "Test"; heads[h] = n
    segs = segments()[:nseg]
    res = {str(s): {k: [] for k in ("decode", "resize", "prep", "i3d", "head_UR_DMU_seg16", "head_DirectMLP_mean", "n_windows")} for s in strides}
    # warm-up
    u = np.zeros((SEG, 224, 224, 3), np.uint8)
    with torch.inference_mode():
        extract_feats(ext, to_model_tensor(u, MASK_MODE), stride=16)
    for path, start in segs:
        t = time.perf_counter(); raw = decode(path, start, SEG); td = time.perf_counter() - t
        assert len(raw) == SEG, path
        t = time.perf_counter(); u8 = np.stack([cv2.cvtColor(cv2.resize(f, (224, 224)), cv2.COLOR_BGR2RGB) for f in raw]); tr = time.perf_counter() - t
        for s in strides:
            sync(dev); t = time.perf_counter(); v = to_model_tensor(u8, MASK_MODE); sync(dev); tp = time.perf_counter() - t
            t = time.perf_counter()
            with torch.inference_mode():
                f = extract_feats(ext, v, stride=s, batch_size=16)
            sync(dev); ti = time.perf_counter() - t
            x = torch.from_numpy(f).to(dev).unsqueeze(0)
            for h, n in heads.items():
                sync(dev); t = time.perf_counter()
                with torch.inference_mode():
                    n(x)
                sync(dev); res[str(s)][f"head_{h}"].append(time.perf_counter() - t)
            res[str(s)]["decode"].append(td); res[str(s)]["resize"].append(tr); res[str(s)]["prep"].append(tp)
            res[str(s)]["i3d"].append(ti); res[str(s)]["n_windows"].append(len(f))
            del v
        print(f"  {dev.type} {os.path.basename(path)} done", flush=True)
    summ = {}
    for s, d in res.items():
        tot = np.array(d["decode"]) + np.array(d["resize"]) + np.array(d["prep"]) + np.array(d["i3d"]) + np.array(d["head_UR_DMU_seg16"])
        summ[s] = {k: {"median_s": float(np.median(v)), "q1": float(np.percentile(v, 25)), "q3": float(np.percentile(v, 75))} for k, v in d.items() if k != "n_windows"}
        summ[s]["n_windows"] = int(np.median(d["n_windows"]))
        summ[s]["end_to_end_UR_DMU"] = {"median_s": float(np.median(tot)), "q1": float(np.percentile(tot, 25)), "q3": float(np.percentile(tot, 75))}
        summ[s]["clips_per_hour"] = float(3600.0 / np.median(tot))
        summ[s]["realtime_factor"] = float(10.0 / np.median(tot))  # seconds of gameplay processed per second
        summ[s]["n_segments"] = len(d["decode"])
    return summ


def hw():
    cpu = platform.processor()
    try:
        cpu = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"], capture_output=True, text=True, timeout=30).stdout.strip() or cpu
    except Exception:
        pass
    return {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "cpu": cpu, "cpu_threads": os.cpu_count(),
            "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "opencv": cv2.__version__,
            "python": sys.version.split()[0], "torch_threads_cpu": torch.get_num_threads()}


if __name__ == "__main__":
    out = {"hardware": hw(), "clip": "10 s = 300 frames 1080p30 H.264 (external cheat rounds)", "precision": "fp32, batch 16",
           "gpu": run(torch.device("cuda"), (1, 2, 4, 8, 16), N_GPU),
           "cpu": run(torch.device("cpu"), (8, 16), N_CPU)}
    for s in ("1", "2", "4"):
        out["cpu"][s] = None  # not measured (too slow on CPU); NOT extrapolated
    json.dump(out, open(os.path.join(RESULTS_DIR, f"timing_{VARIANT}.json"), "w"), indent=1)
    for d in ("gpu", "cpu"):
        for s, v in out[d].items():
            if v:
                print(f"{d} stride {s:>2}: end-to-end {v['end_to_end_UR_DMU']['median_s']:.2f}s per 10-s clip (i3d {v['i3d']['median_s']:.2f}s, decode {v['decode']['median_s']:.2f}s) x{v['realtime_factor']:.1f} realtime")
