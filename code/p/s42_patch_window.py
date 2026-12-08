# -*- coding: utf-8 -*-
"""S42: CS2 patch-window check (2026-11-30, post hoc, prompted by a session-confound question).

Clip render/encode date = mp4 creation_time tag (reviews/audit_out/a1_header_raw.json). Demo replays are rendered by the
client current at recording time, so the encode date fixes which client version drew the frames.
Public CS2 updates inside the collection window (news coverage, verify against official notes):
  2025-04-01 "Spring Forward" (Inferno visual rework, armory/case content)  -> splits Bot (03-12..04-10)
  2025-04-20 Animgraph 2 (player animation overhaul)                         -> splits Normal (04-12..05-16)
  2025-04-25 Dust2 back in pool, buy-menu UI, viewmodel handedness option     -> splits Normal
Test: OOF test predictions (P model, ft1p_s8 pd, rescored, 3 seeds, all 8 heads) compared between the era subsets
within one class (plus an era-matched subset, Bot 04-01..04-10 + Normal 04-12..04-13 (the only Normal dates before 04-20), vs the full set): Bot recall pre vs post 04-01; Normal FPR pre vs post 04-20 (and 04-25). If the model keyed on the
render era, Bot clips rendered after 04-01 (closer to the Normal era) should be detected less, and Normal clips rendered
before 04-20 (same animation system as all Bot clips) should be flagged more. Match-cluster bootstrap CI of the difference.
Output: results_p/patch_window_p.json
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from v3_common import V3_DIR  # noqa: E402
from s6_metrics import load_runs  # noqa: E402

H = json.load(open(os.path.join(V3_DIR, "reviews", "audit_out", "a1_header_raw.json"), encoding="utf-8"))
DATE = {h["name"]: h["ctags"]["creation_time"][:10] for h in H if "ctags" in h and "creation_time" in h.get("ctags", {})}
SPLITS = [("Bot", 1, "2025-04-01", "rec"), ("Normal", 0, "2025-04-20", "fpr"), ("Normal", 0, "2025-04-25", "fpr")]


def boot_diff(flag, pre, mids, B=5000, seed=42):
    rng = np.random.RandomState(seed); u = np.unique(mids); idx = {m: np.where(mids == m)[0] for m in u}
    out = []
    for _ in range(B):
        ii = np.concatenate([idx[m] for m in rng.choice(u, len(u))])
        a = flag[ii][pre[ii]]; b = flag[ii][~pre[ii]]
        if len(a) and len(b):
            out.append(b.mean() - a.mean())
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def main():
    runs = load_runs("rescored"); res = {"design": __doc__.strip(), "n_dated": len(DATE), "runs": {}}
    for tag, r in sorted(runs.items()):
        if not tag.startswith("ft1p_s8__pd__"):
            continue
        names = sum([f["test_names"] for f in r["folds"]], [])
        y = np.concatenate([f["test_labels"] for f in r["folds"]]).astype(int)
        s = np.concatenate([f["test_scores"] for f in r["folds"]])
        d = np.array([DATE.get(n, "") for n in names]); assert (d != "").all(), "undated clip"
        mids = np.array([n.split("-")[0] for n in names]); pos = s > 0.5
        out = {}
        for cname, lab, cut, met in SPLITS:
            m = y == lab; pre = d[m] < cut; f = pos[m]
            out[f"{cname}_{cut}"] = {"metric": met, "n_pre": int(pre.sum()), "n_post": int((~pre).sum()),
                                     "n_match_pre": len(set(mids[m][pre])), "n_match_post": len(set(mids[m][~pre])),
                                     "pre": float(f[pre].mean()), "post": float(f[~pre].mean()),
                                     "post_minus_pre_ci95": boot_diff(f, pre, mids[m])}
        # era-matched subset: Bot rendered 04-01..04-10 and Normal rendered 04-12..04-13 lie between the two major updates
        # (after Spring Forward, before Animgraph 2; minor patches in between not checked); compare with the full OOF set
        em = ((y == 1) & (d >= "2025-04-01")) | ((y == 0) & (d < "2025-04-20"))
        from sklearn.metrics import roc_auc_score
        R = np.concatenate([f.get("test_rank", f["test_scores"]) for f in r["folds"]])
        out["era_matched"] = {"n": int(em.sum()), "n_pos": int((y[em] == 1).sum()),
                              "acc": float(((s[em] > 0.5) == y[em]).mean()), "roc": float(roc_auc_score(y[em], R[em])),
                              "full_acc": float(((s > 0.5) == y).mean()), "full_roc": float(roc_auc_score(y, R))}
        res["runs"][tag] = out
    json.dump(res, open(os.path.join(V3_DIR, "results_p", "patch_window_p.json"), "w"), indent=1)
    for tag, o in res["runs"].items():
        print(tag.replace("ft1p_s8__pd__", ""), {k: (v["n_pre"], v["n_post"], round(v["pre"], 3), round(v["post"], 3), [round(x, 3) for x in v["post_minus_pre_ci95"]]) for k, v in o.items() if k != "era_matched"}, {k: round(v, 4) if isinstance(v, float) else v for k, v in o["era_matched"].items()})


if __name__ == "__main__":
    main()
