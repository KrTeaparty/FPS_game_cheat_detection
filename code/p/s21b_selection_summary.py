"""S21b: summary of the checkpoint-selection sensitivity (s21) with the s6 metrics -> results/selection_sensitivity_v3.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from v3_common import V3_DIR, FT1, RESULTS_DIR, VARIANT  # noqa: E402
import s6_metrics as s6  # noqa: E402

R = os.path.join(V3_DIR, "models", "heads", "runs_rescored")
out = {}
for head in ("UR_DMU_seg16", "UR_DMU_selAcc", "UR_DMU_selROC", "UR_DMU_selLast"):
    for sd in (2025, 2026, 2027):
        t = f"{FT1}_s8__pd__{head}__seed{sd}"
        rec = json.load(open(os.path.join(R, t + ".json")))
        for f in rec["folds"]:
            f["test_rank"] = f["test_scores_rank"]
        S = s6.summarize_run(rec)
        out[t] = {"best_steps": [f["best_step"] for f in rec["folds"]], "pooled": S["pooled"], "pooled_acc_ci": S["pooled_acc_ci"],
                  "pooled_roc_ci": S["pooled_roc_ci"], "fm_rec_at_5fpr": float(np.mean(S["fm_rec_at_5fpr"])), "val_acc": S["val"]["acc_mean"],
                  "match_acc05": S["match_fixed05"]["acc"], "match_auc": S["match_fixed05"]["roc_auc"]}
        o = out[t]
        print(f"{head:14s} {sd} steps={o['best_steps']} Acc={o['pooled']['acc']*100:.2f} {[round(x*100,2) for x in o['pooled_acc_ci']]} "
              f"FPR={o['pooled']['fpr']*100:.2f} ROC={o['pooled']['roc_auc']*100:.2f} Rec@5={o['fm_rec_at_5fpr']*100:.2f} mAcc={o['match_acc05']*100:.2f}", flush=True)
json.dump(out, open(os.path.join(RESULTS_DIR, f"selection_sensitivity_{VARIANT}.json"), "w", encoding="utf-8"), indent=1)
