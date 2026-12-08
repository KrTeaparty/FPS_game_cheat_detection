# -*- coding: utf-8 -*-
"""S38c: new Fig. 1(a), wallhack example — 2026-11-30.
Source: label-audit clip A040 (internal dataset, sanctioned-player clip). Both annotators independently marked it
evidence = Y, behaviour = wallhack, confidence 3 (label_audit/sheet_annotator_{1,2}.csv; the audit key is NOT used).
Anonymisation: every panel is cropped to the wall region (full-res x 540-1410, y 387-930), which removes the minimap,
scoreboard, kill feed, weapon panel and off-screen player tags; the in-crop player tags (name + HP above each
silhouette) are covered by hand-placed boxes (crop coordinates, checked frame by frame at full resolution).
No other edits (no brightness/contrast change).
Output: figures_p/Fig1a_wallhack.{png,tif,pdf,eps}."""
import os, sys
import cv2, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from v3_common import V3_DIR

CROP = (387, 930, 540, 1410)   # y1, y2, x1, x2 in the 1920x1080 frame
# t (s): (panel text, [tag boxes (x1, y1, x2, y2) in crop coordinates])
PANELS = [(3.9, "Scoped: crosshair on a player\nbehind the wall", [(372, 68, 438, 124)]),   # last scoped frame before (ii)
          (4.2, "Unscoped view: solid wall, players\nvisible only as silhouettes", [(100, 84, 195, 138), (390, 92, 450, 140)]),
          (5.4, "Shot fired through the wall", [(80, 90, 165, 142)]),
          (6.0, "Target eliminated; kill feed: through\nsmoke + wall penetration + headshot", [(205, 60, 290, 112)])]
# kill-feed entry of the recorded player's kill (red border) at t = 6.0 s, full-res (y1, y2, x1, x2); both player
# names inside it are painted over with the entry's background colour (x ranges relative to the entry crop)
KILLFEED = (108, 142, 1638, 1912)
KF_NAMES = [(0, 60), (205, 274)]


def frame(cap, fps, t):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps))); ok, fr = cap.read(); assert ok, t
    y1, y2, x1, x2 = CROP
    return fr[y1:y2, x1:x2].copy()


XHAIR_X = 960 - CROP[2]   # scope crosshair column (frame centre) in crop coordinates


def cover(c, boxes):
    for x1, y1, x2, y2 in boxes:
        roi = c[y1:y2, x1:x2].copy()
        c[y1:y2, x1:x2] = cv2.GaussianBlur(cv2.resize(cv2.resize(roi, (4, 3)), (x2 - x1, y2 - y1)), (0, 0), 6)  # pixelate + blur: unreadable
        if x1 < XHAIR_X < x2:   # keep the 3-px crosshair line so the box leaves no gap in it (a 3-px sliver of text is not legible)
            c[y1:y2, XHAIR_X - 1:XHAIR_X + 2] = roi[:, XHAIR_X - 1 - x1:XHAIR_X + 2 - x1]
    return c


def main():
    cap = cv2.VideoCapture(os.path.join(V3_DIR, "label_audit", "videos", "A040.mp4")); fps = cap.get(cv2.CAP_PROP_FPS)
    fig, ax = plt.subplots(1, len(PANELS), figsize=(7.2, 1.55))
    for i, (a, (t, txt, boxes)) in enumerate(zip(ax, PANELS)):
        img = cover(frame(cap, fps, t), boxes)
        a.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
        a.set_title(f"({'i ii iii iv'.split()[i]}) t = {t:.1f} s", fontsize=7, loc="left", pad=2)
        a.text(0.02, -0.04, txt, transform=a.transAxes, fontsize=6, va="top", color="#191919")
        if i == len(PANELS) - 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps))); ok, fr = cap.read(); assert ok
            y1, y2, x1, x2 = KILLFEED; kf = fr[y1:y2, x1:x2].copy()
            bg = np.median(kf[10:24, 62:70].reshape(-1, 3), axis=0).astype(np.uint8)   # entry background, between name and weapon
            for n1, n2 in KF_NAMES:
                kf[5:-5, n1 + 6:n2 - 4] = bg
            ins = a.inset_axes([0.02, 0.72, 0.62, 0.62 * kf.shape[0] / kf.shape[1] * img.shape[1] / img.shape[0]])
            ins.imshow(cv2.cvtColor(kf, cv2.COLOR_BGR2RGB)); ins.set_xticks([]); ins.set_yticks([])
            for s in ins.spines.values():
                s.set_edgecolor("white"); s.set_linewidth(0.6)
    cap.release()
    out = os.path.join(V3_DIR, "figures_p", "Fig1a_wallhack")
    fig.subplots_adjust(wspace=0.04, left=0, right=1, top=0.88, bottom=0.2)
    for ext in ("png", "tif", "pdf", "eps"):
        fig.savefig(f"{out}.{ext}", dpi=600 if ext == "tif" else 300, bbox_inches="tight",
                    **({"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tif" else {}))
    plt.close(fig); print("saved", out)


if __name__ == "__main__":
    main()
