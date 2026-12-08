"""S37: manuscript figures from on-disk results (2026-11-29). Every plotted value is read from results files.

Fig1_mask      : model-input frame (224x224) with the v3 mask vs mask P, and the mask-P block scan (static AUC grid)
Fig2_exp19     : same-match control (Exp 19), training-unit round scores per player role, M1 and M2 (UR-DMU, P)
Fig3_alarm     : chunk alarm rates at the validation-FPR-5% threshold, control / cheat / pro, all heads (P) + v3 UR-DMU
Fig4_twolevel  : clip-level pooled ROC-AUC vs match-level AUC per head (3-seed means, pd split, P)
Output: rev3_clean_rerun_and_control/figures_p/FigN_*.{png,pdf,eps}  (png 300 dpi; pdf/eps vector, fonts embedded)
Palette: reference categorical slots 1-3 (#257de0, #f47230, #00b894), validated all-pairs (CVD dE >= 12.6); contrast
relief by legends + direct labels. No player names: roles only (S = sanctioned, C1-C3 = controls).
"""
import json
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from v3_common import V3_DIR, BASE_DIR, HUD_RECTS_224, mask_rects, clip_mp4_path  # noqa: E402

OUT = os.path.join(V3_DIR, "figures_p"); os.makedirs(OUT, exist_ok=True)
J = lambda *p: json.load(open(os.path.join(V3_DIR, *p), encoding="utf-8"))
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False})
HEADS = [("UR_DMU_seg16", "UR-DMU"), ("TransMIL_seg16", "Transformer-MIL"), ("MGFN_seg16", "MGFN-style"),
         ("DirectMLP_mean", "Direct MLP"), ("RTFM_seg16", "RTFM-style"), ("MGFN_official", "MGFN (official)"),
         ("RTFM_official", "RTFM (official)"), ("Sultani_MIL", "Sultani MIL (official)")]


def save(fig, name):
    for ext in ("png", "pdf", "eps"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def fig1(clip="Normal_017-1"):
    cap = cv2.VideoCapture(clip_mp4_path(clip)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, n // 2); ok, fr = cap.read(); cap.release(); assert ok
    img = cv2.cvtColor(cv2.resize(fr, (224, 224)), cv2.COLOR_BGR2RGB)   # model input geometry (cv2 default resize)

    def masked(rects):
        a = img.copy()
        for y1, y2, x1, x2 in rects:
            a[y1:y2, x1:x2] = 128
        return a
    scan = J("results", "mask_scan2_candP_precise.json"); g = np.array(scan["static_grid"], float)
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for a, rects, t in ((ax[0], HUD_RECTS_224, f"(a) Narrower mask ({100 * J('results', 'mask_scan2_v3.json')['masked_fraction']:.1f}%)"),
                        (ax[1], mask_rects("p"), f"(b) Mask P ({100 * scan['masked_fraction']:.1f}%)")):
        a.imshow(masked(rects)); a.set_title(t, fontsize=8, loc="left"); a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for s in a.spines.values():
            s.set_visible(False)
    gm = np.ma.masked_less(g, 0)
    cmap = matplotlib.colormaps["Blues"].copy(); cmap.set_bad("#bdbdbd")
    im = ax[2].imshow(gm, cmap=cmap, vmin=0.5, vmax=0.7, extent=(0, 224, 224, 0))
    ax[2].set_title("(c) Block scan, static AUC (mask P)", fontsize=8, loc="left"); ax[2].set_xticks([]); ax[2].set_yticks([]); ax[2].grid(False)
    cb = fig.colorbar(im, ax=ax[2], fraction=0.046, pad=0.03); cb.set_label("Per-block AUC (gray = masked)", fontsize=7); cb.ax.tick_params(labelsize=7)
    save(fig, "Fig1_mask")


def fig2():
    meta = json.load(open(os.path.join(BASE_DIR, "continuous_eval_data", "results", "cheat_metadata_all24.json"), encoding="utf-8"))
    match_of = {m["id"]: m["match"].split("_")[0] for m in meta}            # role/match prefix only, no names
    rows = J("results_p", "unit_eval_p.json")["heads"]["UR_DMU_seg16"]["rows"]
    pts = {}
    for r in rows:
        if r["group"] == "cheat":
            key = (match_of[r["id"]], "S")
        elif r["group"] == "ctrl":
            _, mm, role, _ = r["id"].split("_"); key = (mm, role)
        else:
            continue
        pts.setdefault(key, []).append(r["round_score"])
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    rng = np.random.RandomState(0)
    for a, mm in zip(ax, ("M1", "M2")):
        for i, role in enumerate(("S", "C1", "C2", "C3")):
            v = np.array(pts[(mm, role)]); col = C2 if role == "S" else C1
            a.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=14, color=col, edgecolor="white", linewidth=0.5, zorder=3)
            a.plot([i - 0.25, i + 0.25], [v.mean()] * 2, color=INK, lw=1.5, zorder=4)
            a.text(i + 0.28, v.mean(), f"{v.mean():.2f}", va="center", fontsize=7, color=INK)
        a.set_xticks(range(4)); a.set_xticklabels(["S (sanctioned)", "C1", "C2", "C3"])
        a.set_title(f"{mm} ({len(pts[(mm, 'S')])} rounds)", fontsize=8, loc="left"); a.set_ylim(0, 1.02)
    ax[0].set_ylabel("Round score (UR-DMU, training-unit chunks)")
    fig.text(0.01, -0.04, "Bar = player mean. Same match, same rounds, same recording setup.", fontsize=7, color=INK2)
    save(fig, "Fig2_exp19")


def fig3():
    U = J("results_p", "unit_eval_p.json")["heads"]; U3 = J("results", "unit_eval_v3.json")["heads"]
    labels = [lab for _, lab in HEADS] + ["UR-DMU (v3, leak)"]
    vals = [U[h]["alarms_single_fold_mean"]["fpr5"] for h, _ in HEADS] + [U3["UR_DMU_seg16"]["alarms_single_fold_mean"]["fpr5"]]
    keys = (("ctrl_chunk_alarm_rate", "Same-match control players", C1), ("cheat_chunk_alarm_rate", "Sanctioned players (cheat rounds)", C2),
            ("pro_chunk_alarm_rate", "Professional matches", C3))
    x = np.arange(len(labels)); w = 0.26
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    for k, (key, lab, col) in enumerate(keys):
        y = [100 * v[key] for v in vals]
        b = ax.bar(x + (k - 1) * w, y, w - 0.03, color=col, label=lab, zorder=3)
        if key == "ctrl_chunk_alarm_rate":
            for xi, yi in zip(x + (k - 1) * w, y):
                ax.text(xi, yi + 1, f"{yi:.0f}", ha="center", fontsize=6, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.axvline(len(HEADS) - 0.5, color=INK2, lw=0.6, ls=":")
    ax.set_ylabel("Chunk alarm rate (%) at the\nvalidation-FPR-5% threshold"); ax.set_ylim(0, 100)
    ax.legend(loc="upper left", ncol=3, fontsize=7, bbox_to_anchor=(0, 1.13))
    save(fig, "Fig3_alarm")


def fig4():
    S = J("results_p", "internal_p_summary_rescored.json")["runs"]
    rows = []
    for h, lab in HEADS:
        ks = [f"ft1p_s8__pd__{h}__seed{s}" for s in (2025, 2026, 2027)]
        assert all(k in S for k in ks), h
        rows.append((lab, 100 * np.mean([S[k]["pooled"]["roc_auc"] for k in ks]), 100 * np.mean([S[k]["match_fixed05"]["roc_auc"] for k in ks]),
                     100 * np.mean([S[k]["pooled"]["acc"] for k in ks])))
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, clip_roc, match_auc, acc) in zip(y, rows):
        ax.plot([clip_roc, match_auc], [yi, yi], color=GRID, lw=2, zorder=2)
    ax.scatter([r[1] for r in rows], y, s=30, marker="o", color=C1, label="Clip level (pooled ROC-AUC)", zorder=3)
    ax.scatter([r[2] for r in rows], y, s=34, marker="D", color=C2, label="Match level (AUC, mean of clip scores)", zorder=3)
    for yi, r in zip(y, rows):
        ax.text(r[2] + 0.4, yi, f"{r[2]:.1f}", va="center", fontsize=7)
        ax.text(r[1] - 0.4, yi, f"{r[1]:.1f}", va="center", ha="right", fontsize=7)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlim(78, 100)
    ax.set_xlabel("AUC (%), 3-seed mean, player-cluster split (internal data)")
    ax.legend(loc="lower left", fontsize=7, bbox_to_anchor=(0, 1.0), ncol=1)
    save(fig, "Fig4_twolevel")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4()
