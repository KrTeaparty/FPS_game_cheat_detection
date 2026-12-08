"""Gate 1 for the P-model reports (2026-11-29): render a template whose numbers are ALL placeholders resolved from
on-disk results, then refuse any bare decimal left in the text.

Sources (read-only):
  results_p/report_p_numbers.json   (s9p, every table number of the P report; run tags use canonical names ft1_/ft0_)
  results/widened_mask_eval_v3.json, results/mask_edge_check_v3.json   (v3 HUD-mask leak tests)  -> keys leak.*
  results/mask_scan2_candP_precise.json                                (mask P information scan) -> keys maskP.*
  models/stage1/stage1_p_log.json, stage1_v3_log.json                  (Stage-1 curves)           -> keys s1.*
  logs/stage1_p_lr1e-5.log                                             (Stage-1 lr 1e-5 test, stopped by decision) -> keys s1lr.*

Usage: python verify_report_p.py TEMPLATE OUT
Placeholder: {{key|fmt}} or {{op:args|fmt}}
  key       : a number key (see sources)
  mean:PAT  : mean over keys matching PAT ('*' wildcard, e.g. match.ft1_s8__pd__UR_DMU_seg16__seed*.auc); count printed
  min:PAT / max:PAT
  sub:A,B   : A - B (keys or mean:/min:/max: expressions)
fmt: pc (x100, 2 dp, default), pc1, pp (+/- 2 dp, raw), ppc (x100, +/- 2 dp), f2, f1, f3, f4, int, p (Phipson-Smyth
floor for B=5000), p4 (floor for B=10000), e (exact p), ci (x100 interval), cipp (x100 signed interval), yn (bool).
Whitelist = protocol constants (thresholds fixed before results), not results.
"""
import fnmatch
import json
import os
import re
import sys

V3 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = lambda *p: json.load(open(os.path.join(V3, *p), encoding="utf-8"))
NUM = dict(J("results_p", "report_p_numbers.json"))

# extra sources -------------------------------------------------------------------------------------------------
W = J("results", "widened_mask_eval_v3.json")
for sd, d in W["seeds"].items():
    for part in ("clean", "widen", "widenctrl"):
        NUM[f"leak.{sd}.{part}.acc"] = d[part]["acc"]; NUM[f"leak.{sd}.{part}.roc"] = d[part]["roc_auc"]
    NUM[f"leak.{sd}.excess_acc"] = d["excess_drop_acc"]; NUM[f"leak.{sd}.excess_acc_ci"] = d["excess_drop_acc_ci"]
    NUM[f"leak.{sd}.excess_roc"] = d["excess_drop_roc"]; NUM[f"leak.{sd}.excess_roc_ci"] = d["excess_drop_roc_ci"]
NUM["leak.widen_px"] = W["widen_px"]
E = J("results", "mask_edge_check_v3.json")
NUM["leak.edge_auc"] = E["auc"]["edge"]; NUM["leak.edge_auc_ci"] = E["ci"]["edge"]
NUM["leak.ctrl_auc"] = E["auc"]["control"]; NUM["leak.ctrl_auc_ci"] = E["ci"]["control"]
M = J("results", "mask_scan2_candP_precise.json")
NUM["maskP.frac"] = M["masked_fraction"]; NUM["maskP.n_boxes"] = len(M["mask"]); NUM["maskP.n_visible"] = M["n_visible_blocks"]
NUM["maskP.static_max"] = max(b[2] for b in M["static_fail"]); NUM["maskP.n_weak"] = M["watch_blocks_static_ge_0.60"]
NUM["maskP.motion_fail"] = len(M["motion_fail"])
_named = J("protocol", "MASK_P_FINAL_named.json")
assert [list(v) for v in _named.values()] == [list(v) for v in M["mask"]]   # scan used exactly the final mask
NUM["maskP.n_border"] = sum(k.startswith("border") for k in _named); NUM["maskP.n_hud"] = len(_named) - NUM["maskP.n_border"]
NUM["maskP.motion_max"] = max(v for row in M["motion_grid"] for v in row)
for v in ("p", "v3"):
    L = J("models", "stage1", f"stage1_{v}_log.json")["epochs"]
    b = max(L, key=lambda e: e["val_acc"])
    NUM[f"s1.{v}.n_ep"] = len(L); NUM[f"s1.{v}.best_ep"] = b["ep"]; NUM[f"s1.{v}.best_acc"] = b["val_acc"] / 100
    rest = [e["val_acc"] for e in L if e["ep"] != b["ep"]]
    NUM[f"s1.{v}.other_min"] = min(rest) / 100; NUM[f"s1.{v}.other_max"] = max(rest) / 100
    NUM[f"s1.{v}.last_train_loss"] = L[-1]["train_loss"]
_sp = J("models", "stage1", "stage1_p_log.json")["split"]
NUM["s1.p.n_val"] = _sp["n_val"]; NUM["s1.p.val_pos"] = _sp["val_label_counts"]["1"]
NUM["s1.p.val_bot_groups"] = sum(g.startswith("FT_Bot") for g in _sp["val_groups"])
_ia = J("results", "info_scan_v3.json")                       # original rule (no block AUC >= 0.60) on the v3 mask
NUM["rule0.v3_flagged"] = _ia["n_flagged"]; NUM["rule0.v3_scanned"] = _ia["n_blocks_scanned"]; NUM["rule0.thr"] = _ia["threshold"]
NUM["maskP.pass_rule0"] = bool(M["pass"]); NUM["maskP.pass_final_rule"] = bool(M["pass_tier1"])
NUM["mask.n_candidates_before_P"] = len([f for f in os.listdir(os.path.join(V3, "results"))
                                         if f.startswith("mask_scan2_cand") and f.endswith(".json") and "candP" not in f])
NUM["mask.v3_frac"] = J("results", "mask_scan2_v3.json")["masked_fraction"]
_ad = J("reviews", "audit_out", "a1b_dates.json")              # container creation_time per class (audit M1)
for c in ("Bot", "Normal"):
    NUM[f"audit.{c}_min"] = _ad[f"{c}_min"][:10]; NUM[f"audit.{c}_max"] = _ad[f"{c}_max"][:10]
NUM["audit.gap_days"] = _ad["gap_days_between_last_Bot_and_first_Normal"]
for k, v in J("results", "report_v3_numbers.json").items():   # v3 (leak-model) report numbers, prefixed
    NUM[f"v3num.{k}"] = v
X20 = J("results_p", "exp20_p.json")
NUM["exp20.n_clips"] = X20["n_clips"]; NUM["exp20.n_S"] = X20["n_S"]; NUM["exp20.n_ctrl"] = X20["n_ctrl"]
_u = J("results_p", "unit_eval_p.json")["heads"]["UR_DMU_seg16"]
NUM["ext.n.pro"] = _u["summary_vs_pro"]["n_neg_rounds"]; NUM["ext.n.cheat"] = _u["summary_vs_pro"]["n_pos_rounds"]
NUM["ext.n.ctrl"] = _u["summary_vs_ctrl"]["n_neg_rounds"]
_la = os.path.join(V3, "results_p", "label_audit_p.json")       # label audit: Fisher exact + Clopper-Pearson on the hit counts
if os.path.exists(_la):
    from scipy.stats import beta, fisher_exact
    _a = json.load(open(_la, encoding="utf-8"))
    _cnt = {}
    for nm in ("evidence_both_Y", "no_evidence_both_N"):
        n_ = _a[f"cheat_{nm}_n"]; k_ = int(round(_a[f"cheat_{nm}_P_model_hit_rate"] * n_)); _cnt[nm] = (k_, n_)
        NUM[f"audit.hits.{nm}"] = k_
        NUM[f"audit.cp.{nm}"] = [float(beta.ppf(0.025, k_, n_ - k_ + 1)) if k_ > 0 else 0.0, float(beta.ppf(0.975, k_ + 1, n_ - k_)) if k_ < n_ else 1.0]
    (k1, n1), (k2, n2) = _cnt["evidence_both_Y"], _cnt["no_evidence_both_N"]
    NUM["audit.fisher_p"] = float(fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1])
LR = [json.loads(m.replace("'", '"')) for m in re.findall(r"^(\{'ep'.*?\})", open(os.path.join(V3, "logs", "stage1_p_lr1e-5.log"), encoding="utf-8").read(), re.M)]
blr = max(LR, key=lambda e: e["val_acc"])
NUM["s1lr.n_ep"] = len(LR); NUM["s1lr.best_ep"] = blr["ep"]; NUM["s1lr.best_acc"] = blr["val_acc"] / 100

# rendering -----------------------------------------------------------------------------------------------------
WHITELIST = {"0.50", "0.5", "0.60", "0.70", "0.72",   # threshold 0.50; mask-scan rule constants fixed before results
             "99.53", "99.5", "99.86"}                # QUOTED from the submitted manuscript (abstract / Tables 3, 6, 8), not results


def fmt(v, f):
    if f == "yn":
        return "예" if v else "아니오"
    if f == "pf":
        return "통과" if v else "실패"
    if f == "s":
        return str(v)
    if f == "ci":
        return f"[{100 * v[0]:.2f}, {100 * v[1]:.2f}]"
    if f == "ci3":                                             # raw interval, 3 dp (e.g. kappa)
        return f"[{v[0]:.3f}, {v[1]:.3f}]"
    if f == "cipp":
        return f"[{100 * v[0]:+.2f}, {100 * v[1]:+.2f}]"
    return {"pc": lambda: f"{100 * v:.2f}", "pc1": lambda: f"{100 * v:.1f}", "pp": lambda: f"{v:+.2f}",
            "ppc": lambda: f"{100 * v:+.2f}", "f2": lambda: f"{v:.2f}", "f1": lambda: f"{v:.1f}", "f3": lambda: f"{v:.3f}",
            "f4": lambda: f"{v:.4f}", "int": lambda: f"{int(round(v))}",
            "p": lambda: f"< {1 / 5001:.4f}" if v <= 1 / 5001 + 1e-12 else f"{v:.4f}",
            "p4": lambda: "< 0.0001" if v <= 1 / 10001 + 1e-12 else f"{v:.4f}",
            "e": lambda: f"{v:.4f}" if v >= 1e-4 else f"{v:.1e}"}[f]()


missing, used = [], set()


def val(expr):
    if expr.startswith(("mean:", "min:", "max:")):
        op, pat = expr.split(":", 1)
        ks = sorted(k for k in NUM if fnmatch.fnmatchcase(k, pat))
        if not ks:
            raise KeyError(expr)
        used.update(ks); xs = [NUM[k] for k in ks]
        return {"mean": sum(xs) / len(xs), "min": min(xs), "max": max(xs)}[op]
    if expr.startswith("sub:"):
        a, b = expr[4:].split(",")
        return val(a) - val(b)
    if expr not in NUM:
        raise KeyError(expr)
    used.add(expr)
    return NUM[expr]


def sub(m):
    expr, f = m.group(1), m.group(2) or "pc"
    try:
        return fmt(val(expr), f)
    except KeyError:
        missing.append(expr)
        return "??"


if __name__ == "__main__":
    tmpl, outp = sys.argv[1], sys.argv[2]
    body = open(tmpl, encoding="utf-8").read()
    PH = re.compile(r"\{\{([^|}]+)(?:\|([a-z0-9]+))?\}\}")
    rendered = PH.sub(sub, body)
    bare, in_code = [], False
    for line in PH.sub("", body).splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code; continue
        if in_code or line.startswith("#"):
            continue
        for tok in re.findall(r"(?<![\w.])\d+\.\d+(?![\w])", line):
            if tok not in WHITELIST:
                bare.append(tok)
    open(outp, "w", encoding="utf-8").write(rendered)
    print("placeholders:", len(PH.findall(body)), "keys used:", len(used), "missing:", missing, "bare decimals:", bare, "->", outp)
    sys.exit(1 if (missing or bare) else 0)
