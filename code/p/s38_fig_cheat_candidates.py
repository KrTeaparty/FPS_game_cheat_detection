"""S38: candidate frames for the new Fig. 1(a) (wallhack example) — 2026-11-29.
Source: external cheat rounds (continuous_eval_data/raw_rounds/cheat/*.mp4, read-only) inside intervals that BOTH
localization annotators marked as wallhack (annotations/annotator_1.csv, annotator_2.csv). HUD is covered with mask P
(scaled from 224x224 to the frame size) so no player names are visible. Output: figures_p/candidates/cand_<id>.png
(3 frames across the overlapping interval, timestamps in the panel titles).
"""
import csv
import json
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from v3_common import V3_DIR, BASE_DIR, mask_rects  # noqa: E402

CE = os.path.join(BASE_DIR, "continuous_eval_data")
OUT = os.path.join(V3_DIR, "figures_p", "candidates"); os.makedirs(OUT, exist_ok=True)


def load(f):
    out = {}
    for r in csv.DictReader(open(os.path.join(CE, "annotations", f), encoding="utf-8-sig")):
        v = r["video_file"].replace(".mp4", "")
        if r["start_sec"].strip() and "EXAMPLE" not in v:
            out.setdefault(v, []).append((float(r["start_sec"]), float(r["end_sec"])))
    return out


def main(top=4):
    a1, a2 = load("annotator_1.csv"), load("annotator_2.csv")
    meta = {m["id"]: m for m in json.load(open(os.path.join(CE, "results", "cheat_metadata_all24.json"), encoding="utf-8"))}
    cands = []
    for v in set(a1) & set(a2):
        if "WH" not in meta[v]["style"]:
            continue
        for s1, e1 in a1[v]:
            for s2, e2 in a2[v]:
                s, e = max(s1, s2), min(e1, e2)
                if e > s:
                    cands.append((e - s, v, s, e))
    for _, v, s, e in sorted(cands, reverse=True)[:top]:
        cap = cv2.VideoCapture(os.path.join(CE, "raw_rounds", "cheat", v + ".mp4")); fps = cap.get(cv2.CAP_PROP_FPS) or 30
        ts = [s + (e - s) * f for f in (0.2, 0.5, 0.8)]
        fig, ax = plt.subplots(1, 3, figsize=(10, 2.0))
        for a, t in zip(ax, ts):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps))); ok, fr = cap.read(); assert ok, (v, t)
            h, w = fr.shape[:2]
            for y1, y2, x1, x2 in mask_rects("p"):
                fr[int(y1 * h / 224):int(y2 * h / 224), int(x1 * w / 224):int(x2 * w / 224)] = 60
            a.imshow(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)); a.set_title(f"{v}  t = {t:.1f} s", fontsize=8); a.axis("off")
        cap.release()
        fig.suptitle(f"{v}: both annotators marked {s:.0f}–{e:.0f} s as wallhack (HUD covered)", fontsize=9, y=1.05)
        fig.savefig(os.path.join(OUT, f"cand_{v}.png"), dpi=150, bbox_inches="tight"); plt.close(fig)
        print("saved", v, s, e)


if __name__ == "__main__":
    main()
