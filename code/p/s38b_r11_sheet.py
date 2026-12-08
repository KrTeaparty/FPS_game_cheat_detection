# -*- coding: utf-8 -*-
"""S38b: dense contact sheet for cheat_r11 (39-54 s, both annotators: wallhack) — 2026-11-29.
Only name-bearing HUD boxes are covered (scoreboard, killfeed, chat_money, bottom_bar, event_banner); xray
silhouettes are detected by colour and the strip above each one (nickname tag) is blurred.
Output: figures_p/candidates/r11_sheet.png (0.5 s steps, 40-52 s)."""
import json, os, sys
import cv2, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from v3_common import V3_DIR, BASE_DIR
NAMED = json.load(open(os.path.join(V3_DIR, "protocol", "MASK_P_FINAL_named.json"), encoding="utf-8"))
NAME_BOXES = ["scoreboard", "killfeed", "chat_money", "bottom_bar", "event_banner"]

def anonymise(fr):
    h, w = fr.shape[:2]
    for k in NAME_BOXES:
        y1, y2, x1, x2 = NAMED[k]
        fr[int(y1*h/224):int(y2*h/224), int(x1*w/224):int(x2*w/224)] = 45
    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    sil = cv2.inRange(hsv, (10, 120, 150), (35, 255, 255)) | cv2.inRange(hsv, (95, 120, 150), (125, 255, 255))  # yellow/orange, blue outlines
    sil = cv2.dilate(sil, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(sil)
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        if area < 150 or bh < 25:
            continue
        ty1, ty2 = max(0, y - int(0.9 * bh) - 30), max(0, y + 5)
        tx1, tx2 = max(0, x - bw), min(w, x + 2 * bw)
        if ty2 > ty1:
            fr[ty1:ty2, tx1:tx2] = cv2.GaussianBlur(fr[ty1:ty2, tx1:tx2], (0, 0), 12)
    return fr

def main(t0=40.0, t1=52.0, step=0.5, name="r11_sheet.png"):
    cap = cv2.VideoCapture(os.path.join(BASE_DIR, "continuous_eval_data", "raw_rounds", "cheat", "cheat_r11.mp4")); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    ts = np.arange(t0, t1 + 1e-6, step)
    fig, ax = plt.subplots(int(np.ceil(len(ts) / 5)), 5, figsize=(15, 1.85 * np.ceil(len(ts) / 5)))
    for a in ax.flat[len(ts):]:
        a.axis("off")
    for a, t in zip(ax.flat, ts):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps))); ok, fr = cap.read(); assert ok
        a.imshow(cv2.cvtColor(anonymise(fr), cv2.COLOR_BGR2RGB)); a.set_title(f"t = {t:.2f} s", fontsize=9); a.axis("off")
    cap.release()
    out = os.path.join(V3_DIR, "figures_p", "candidates", name)
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig); print("saved", out, len(ts))

if __name__ == "__main__":
    if len(sys.argv) == 5:   # e.g. 41.8 43.1 0.1 r11_fine.png
        main(float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[4])
    else:
        main()
