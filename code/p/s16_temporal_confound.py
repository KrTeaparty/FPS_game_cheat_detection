"""S16 (CPU): collection-period confound (R2 'temporally disjoint').

A true temporally-disjoint split is impossible: by file month the classes barely overlap (Bot = 2025-03/04,
Normal = 2025-04/05), so training on one period would contain one class only. Instead (audit report recommendation):
  (1) month-only AUC: how well the file month alone separates the classes (size of the confound),
  (2) v3 performance restricted to the months that contain BOTH classes (existing OOF predictions, no retraining),
      compared with the full test set, for every ft1_s8 pd run (S10 rescored scores).
Month = mtime of the original clip mp4 (read-only os.stat). Caveat: mtime may be the processing date, not the
recording date.
Output: results/temporal_confound_v3.json
"""
import json
import os
import sys
from collections import Counter
from datetime import datetime

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from v3_common import V3_DIR, clip_mp4_path, RESULTS_DIR, FT1, VARIANT  # noqa: E402
from s6_metrics import clip_metrics, cluster_boot, load_runs  # noqa: E402


def month(nm):
    return datetime.fromtimestamp(os.stat(clip_mp4_path(nm)).st_mtime).strftime("%Y-%m")


def main():
    runs = load_runs("rescored")
    ref = runs[f"{FT1}_s8__pd__UR_DMU_seg16__seed2025"]
    names = sum([f["test_names"] for f in ref["folds"]], []); y = np.concatenate([f["test_labels"] for f in ref["folds"]]).astype(int)
    mon = {n: month(n) for n in names}
    tab = Counter((mon[n], int(t)) for n, t in zip(names, y))
    months = sorted({m for m, _ in tab})
    both = [m for m in months if tab[(m, 0)] > 0 and tab[(m, 1)] > 0]
    # month-only AUC: score = fraction of Bot clips in that month (ordinal-free, optimistic upper bound)
    frac = {m: tab[(m, 1)] / (tab[(m, 0)] + tab[(m, 1)]) for m in months}
    month_auc = float(roc_auc_score(y, [frac[mon[n]] for n in names]))
    out = {"month_table": {f"{m}|{'Bot' if c else 'Normal'}": v for (m, c), v in sorted(tab.items())}, "months_with_both_classes": both,
           "month_only_auc": month_auc, "runs": {}}
    for tag, r in sorted(runs.items()):
        if not tag.startswith(f"{FT1}_s8__pd__"):
            continue
        n_ = sum([f["test_names"] for f in r["folds"]], []); yy = np.concatenate([f["test_labels"] for f in r["folds"]]).astype(int)
        p = np.concatenate([f["test_scores"] for f in r["folds"]]); rk = np.concatenate([f["test_rank"] for f in r["folds"]])
        sel = np.array([mon[n] in both for n in n_])
        full = clip_metrics(yy, p, rank=rk); sub = clip_metrics(yy[sel], p[sel], rank=rk[sel])
        nsub = [n for n, s in zip(n_, sel) if s]
        out["runs"][tag] = {"full": {k: full[k] for k in ("acc", "fpr", "rec", "roc_auc")},
                            "both_class_months": {k: sub[k] for k in ("acc", "fpr", "rec", "roc_auc")} | {
                                "n": int(sel.sum()), "n_pos": int(yy[sel].sum()),
                                "acc_ci": cluster_boot(yy[sel], p[sel], nsub, lambda a, b: ((b > 0.5) == a).mean(), B=2000),
                                "roc_ci": cluster_boot(yy[sel], rk[sel], nsub, lambda a, b: roc_auc_score(a, b), B=2000)}}
    json.dump(out, open(os.path.join(RESULTS_DIR, f"temporal_confound_{VARIANT}.json"), "w"), indent=1)
    print("months:", out["month_table"], "both:", both, "month-only AUC:", round(month_auc * 100, 2))
    for t in [t for t in out["runs"] if "seed2025" in t]:
        a, b = out["runs"][t]["full"], out["runs"][t]["both_class_months"]
        print(f"{t:42s} full acc={a['acc']*100:.2f} roc={a['roc_auc']*100:.2f} | both-class months n={b['n']} acc={b['acc']*100:.2f} roc={b['roc_auc']*100:.2f}")


if __name__ == "__main__":
    main()
