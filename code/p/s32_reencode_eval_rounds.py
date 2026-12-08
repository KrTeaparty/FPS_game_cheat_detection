"""S32: re-derive the evaluation rounds (external cheat / pro, same-match controls) from the RAW recordings as h264, to
match the internal clips' encoding (2026-11-28). The existing cleaned files (OpenCV mp4v, ~22 Mbps) are left untouched.

Frame rule (identical to the cleaning that produced the existing files, s8 / rev_step12 / rev_step14): decode the raw
file in order, 60 fps sources -> every 2nd frame, non-1080p -> resize to 1920x1080 (area), keep the first N frames,
N = frames_30fps of the round's metadata. Frames stay in YUV 4:2:0 (no RGB round trip).
Encoding (internal clip spec): libx264, Main profile, yuv420p, 30 fps CFR, ~10 Mbps (b 10M, maxrate 13M, bufsize 20M),
GOP 150, BT.709 limited range tags, no audio.
Verification per round: frame count == N, and the new file matches the old cleaned file frame by frame on every 15th
frame (OpenCV decode, mean PSNR >= 30 dB; a different frame selection gives ~10-20 dB).
Output: eval_h264/{cheat,pro_hltv,ctrl}/<id>.mp4, results/reencode_eval_rounds.json
"""
import json
import os
import sys
from multiprocessing import Pool

import av
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from v3_common import BASE_DIR, V3_DIR  # noqa: E402

RAW = os.path.join(BASE_DIR, "continuous_eval_data", "raw_rounds")
OUT = os.path.join(V3_DIR, "eval_h264")


def jobs():
    o = lambda p: json.load(open(p, encoding="utf-8"))
    J = []
    for r in o(os.path.join(BASE_DIR, "continuous_eval_data", "results", "cheat_metadata_all24.json")):
        J.append(("cheat", r["id"], os.path.join(RAW, "_raw_backup_cheat", r["orig"]), int(r["frames_30fps"]), os.path.join(RAW, "cheat", r["id"] + ".mp4")))
    for r in o(os.path.join(BASE_DIR, "continuous_eval_data", "results", "pro_metadata.json")):
        J.append(("pro_hltv", r["id"], os.path.join(RAW, "_raw_backup_pro", r["orig"]), int(r["frames_30fps"]), os.path.join(RAW, "pro_hltv", r["id"] + ".mp4")))
    for r in o(os.path.join(V3_DIR, "protocol", "ctrl_metadata_clean.json")):
        J.append(("ctrl", r["id"], os.path.join(RAW, "_raw_backup_ctrl", r["orig_file"]), int(r["frames_30fps"]), os.path.join(V3_DIR, "ctrl_clean", r["id"] + ".mp4")))
    return J


def encode(job):
    sub, rid, src, n_keep, old = job
    dst = os.path.join(OUT, sub, rid + ".mp4"); os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(src):
        return {"id": rid, "set": sub, "error": f"missing raw {src}"}
    ic = av.open(src); vs = ic.streams.video[0]
    fps = float(vs.average_rate); step = 2 if fps > 45 else 1
    oc = av.open(dst + ".tmp.mp4", "w")
    st = oc.add_stream("libx264", rate=30)
    st.width, st.height, st.pix_fmt = 1920, 1080, "yuv420p"
    st.bit_rate = 10_000_000
    st.options = {"profile": "main", "maxrate": "13M", "bufsize": "20M", "g": "150", "keyint_min": "150", "sc_threshold": "0",
                  "x264-params": "colorprim=bt709:transfer=bt709:colormatrix=bt709:range=tv"}
    k = 0; i = 0
    for fr in ic.decode(video=0):
        if i % step == 0:
            if fr.width != 1920 or fr.height != 1080 or fr.format.name != "yuv420p":
                fr = fr.reformat(width=1920, height=1080, format="yuv420p", interpolation="AREA")
            nf = av.VideoFrame.from_ndarray(fr.to_ndarray(format="yuv420p"), format="yuv420p"); nf.pts = k
            for pk in st.encode(nf):
                oc.mux(pk)
            k += 1
            if k >= n_keep:
                break
        i += 1
    for pk in st.encode(None):
        oc.mux(pk)
    oc.close(); ic.close()
    os.replace(dst + ".tmp.mp4", dst)
    # verification
    a, b = cv2.VideoCapture(dst), cv2.VideoCapture(old); ps = []; n_new = 0
    while True:
        oka, fa = a.read(); okb, fb = b.read()
        if not oka:
            break
        if okb and n_new % 15 == 0:
            ps.append(cv2.PSNR(fa, fb))
        n_new += 1
    a.release(); b.release()
    return {"id": rid, "set": sub, "src_fps": round(fps, 3), "step": step, "n_keep": n_keep, "n_written": k, "n_decoded_new": n_new,
            "psnr_vs_old_mean": float(np.mean(ps)) if ps else None, "psnr_vs_old_min": float(np.min(ps)) if ps else None,
            "size_mb": round(os.path.getsize(dst) / 1e6, 2)}


if __name__ == "__main__":
    J = jobs()
    with Pool(2) as pool:
        res = []
        for r in pool.imap_unordered(encode, J):
            res.append(r); print(r, flush=True)
    bad = [r for r in res if r.get("error") or r["n_written"] != r["n_keep"] or r["n_decoded_new"] != r["n_keep"]
           or r["psnr_vs_old_mean"] is None or r["psnr_vs_old_mean"] < 30]
    out = {"n": len(res), "n_bad": len(bad), "bad": bad, "rounds": sorted(res, key=lambda r: (r["set"], r["id"]))}
    json.dump(out, open(os.path.join(V3_DIR, "results", "reencode_eval_rounds.json"), "w"), indent=1)
    print("DONE n", len(res), "bad", len(bad))
